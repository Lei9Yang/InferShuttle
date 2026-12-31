"""Single-GPU staging round trip. Measures no network or model inference."""

import json
import os
import statistics
import time

from ..config import parse_gpus
from ..engine import ensure_idle, gpu_table
from .staging import KVStage


def run_kv(cfg, args):
    gpus = parse_gpus(args.gpus)
    if len(gpus) != 1 or not 1 <= args.trials <= 100:
        raise ValueError("Specify one physical GPU and 1..100 trials")
    ensure_idle(gpus, gpu_table())
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpus)
    import torch

    torch.manual_seed(164)
    block = cfg["model"]["block_size"]
    src = [3, 8, 1, 9]
    host = [4, 2, 6, 0]
    dst = [2, 4, 5, 7]
    untouched = [0, 1, 3, 6, 8, 9]
    rows = []
    for mode in ("fused", "pipeline", "int8"):
        caches = {
            str(i): torch.randn((10, 8, block, 256), device="cuda", dtype=torch.bfloat16)
            for i in range(4)
        }
        for c in caches.values():
            c[3].zero_()
        stage = KVStage(caches, quantized=mode == "int8")
        before = torch.stack(list(caches.values()))
        reference = before[:, src]
        expected = reference
        if mode == "int8":
            grouped = reference.float().view(-1, 256)
            peak = grouped.abs().amax(1, keepdim=True)
            scale = torch.where(peak == 0, 1.0, peak / 127)
            expected = (
                (torch.round(grouped / scale).clamp(-127, 127) * scale)
                .bfloat16()
                .view_as(reference)
            )
        samples = []
        for _ in range(args.trials + 2):
            stage.arena.zero_()
            for c in caches.values():
                c.index_fill_(0, torch.tensor(dst, device="cuda"), 0)
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            stage.move(src, host, read_host=False)
            if mode == "pipeline":
                events = [
                    stage.move([p], [h], read_host=True, asynchronous=True)
                    for p, h in zip(dst, host, strict=True)
                ]
                for event in events:
                    event.synchronize()
            else:
                stage.move(dst, host, read_host=True)
            samples.append((time.perf_counter_ns() - start) / 1000)
            after = torch.stack(list(caches.values()))
            if not torch.equal(after[:, untouched], before[:, untouched]):
                raise RuntimeError(f"{mode}: touched unrelated KV pages")
            if not torch.equal(after[:, dst], expected):
                raise RuntimeError(f"{mode}: output differs from reference")
        rows.append(
            {
                "mode": mode,
                "raw_bytes": len(src) * stage.raw * stage.layers,
                "payload_bytes": len(src) * stage.wire * stage.layers,
                "local_round_trip_us": round(statistics.median(samples[2:]), 2),
                "max_abs_error": (reference.float() - expected.float()).abs().max().item(),
            }
        )
        stage.module.close()
        del stage
    print(json.dumps({"verified": True, "staging_only": True, "results": rows}, indent=2))
