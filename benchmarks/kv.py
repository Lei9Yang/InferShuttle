"""Synthetic KV. Stage timing includes D2H+H2D. READ timing ends at GPU-ready."""

import argparse
import contextlib
import io
import json
import os
import random
import time
from pathlib import Path

from infer.engine import ensure_idle, gpu_table
from infer.operators.pipeline import WindowedReads
from infer.operators.staging import KVStage

SRC = [3, 8, 1, 9]
DST = [2, 4, 5, 7]
OTHER = [0, 1, 3, 6, 8, 9]
SHAPE = (10, 2, 64, 8, 128)


def workloads(modes, trials, seed):
    rng = random.Random(seed)
    modes = list(modes)
    for trial in range(-5, trials):
        rng.shuffle(modes)
        for order, name in enumerate(modes):
            yield trial, order, name


def quant_ref(x):
    import torch

    groups = x.float().reshape(-1, 256)
    peak = groups.abs().amax(1, keepdim=True)
    scale = torch.where(peak == 0, 1.0, peak / 127)
    return (torch.round(groups / scale).clamp(-127, 127) * scale).bfloat16().reshape_as(x)


def stage_benchmark(args, layers, output):
    import torch
    from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks

    caches = {
        str(i): torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16) for i in range(layers)
    }
    for v in caches.values():
        v[SRC[0]].zero_()
    native = {k: torch.empty_like(x, device="cpu", pin_memory=True) for k, x in caches.items()}
    stage = KVStage(caches)
    quant = KVStage(caches, quantized=True)
    before = torch.stack(list(caches.values()))
    expected = before[:, SRC]
    reference = quant_ref(expected)
    max_error = (expected.float() - reference.float()).abs().max().item()
    idx = torch.tensor(DST, device="cuda")
    modes = ("native", "fused", "local_chunks", "int8")
    for trial, order, mode in workloads(modes, args.trials, args.seed + layers):
        s = quant if mode == "int8" else stage
        for x in caches.values():
            x.index_fill_(0, idx, 0)
        if mode == "native":
            for x in native.values():
                x.zero_()
        else:
            s.arena.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        if mode == "native":
            copy_kv_blocks(caches, native, SRC, SRC, "d2h")
        else:
            s.move(SRC, SRC, read_host=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter_ns()
        if mode == "native":
            copy_kv_blocks(native, caches, SRC, DST, "h2d")
        elif mode == "local_chunks":
            events = [
                s.move([d], [p], read_host=True, asynchronous=True)
                for d, p in zip(DST, SRC, strict=True)
            ]
            for e in events:
                e.synchronize()
        else:
            s.move(DST, SRC, read_host=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter_ns()
        after = torch.stack(list(caches.values()))
        if not torch.equal(
            after[:, DST], reference if mode == "int8" else expected
        ) or not torch.equal(after[:, OTHER], before[:, OTHER]):
            raise RuntimeError(f"KV stage mismatch: {mode}")
        if trial >= 0:
            output.write(
                json.dumps(
                    dict(
                        phase="stage",
                        layers=layers,
                        pages=len(SRC),
                        mode=mode,
                        trial=trial,
                        order=order,
                        d2h_us=(t1 - t0) / 1000,
                        h2d_us=(t2 - t1) / 1000,
                        total_us=(t2 - t0) / 1000,
                        raw_bytes=layers * len(SRC) * s.raw,
                        payload_bytes=layers * len(SRC) * s.wire,
                        max_abs_error=max_error if mode == "int8" else 0,
                        verified=True,
                    )
                )
                + "\n"
            )
    for s in (stage, quant):
        s.module.close()


class Deferred:
    """Negative control. Same NIXL window, H2D launches only after the last READ."""

    def __init__(self, stage):
        self.stage = stage
        self.blocks = stage.blocks
        self.layers = stage.layers
        self.todo = []

    def move(self, *args, **kwargs):
        self.todo.append((args, kwargs))
        return self

    def synchronize(self):
        events = [self.stage.move(*a, **k) for a, k in self.todo]
        self.todo.clear()
        for e in events:
            e.synchronize()


def agent(label):
    from nixl._api import nixl_agent, nixl_agent_config

    return nixl_agent(
        label + str(os.getpid()),
        nixl_agent_config(enable_prog_thread=True, capture_telemetry=True, backends=["UCX"]),
    )


def register(a, t):
    return a.register_memory(
        [(t.data_ptr(), t.numel() * t.element_size(), 0, "")], mem_type="DRAM"
    )


def regions(t):
    raw = t[0, 0].numel() * t.element_size()
    return [
        (t[b, layer].data_ptr(), raw, 0) for layer in range(t.shape[1]) for b in range(t.shape[0])
    ]


def host_sample(layers, seed):
    import torch

    # Same reference on both hosts. Each element is exactly representable in BF16.
    g = torch.Generator().manual_seed(seed)
    t = torch.empty((SHAPE[0], layers, 131072), dtype=torch.bfloat16, pin_memory=True)
    t.random_(-123, 124, generator=g)
    return t


def receive(args, layers, output, source, metadata, remote_desc, producer=None):
    import numpy as np
    import torch

    caches = {
        str(i): torch.randn(SHAPE, dtype=torch.bfloat16, device="cuda") for i in range(layers)
    }
    stage = KVStage(caches)
    before = torch.stack(list(caches.values()))
    expected = source[SRC].permute(1, 0, 2).contiguous().cuda()
    idx = torch.tensor(DST, device="cuda")
    consumer = agent("di_d_")
    reg = register(consumer, stage.arena)
    peer = consumer.add_remote_agent(metadata)
    local = consumer.prep_xfer_dlist("NIXL_INIT_AGENT", regions(stage.arena), mem_type="DRAM")
    remote = consumer.prep_xfer_dlist(peer, remote_desc, mem_type="DRAM")

    def req(indices):
        return np.array(
            [layer * stage.blocks + b for layer in range(layers) for b in indices], dtype=np.int32
        )

    left, right = req(DST), req(SRC)
    modes = {"fused": 0, "deferred": 1, "pipeline": 1, "pipeline2": 2}
    for trial, order, mode in workloads(modes, args.trials, args.seed + layers):
        for x in caches.values():
            x.index_fill_(0, idx, 0)
        stage.arena.zero_()
        torch.cuda.synchronize()
        w = WindowedReads(consumer, Deferred(stage) if mode == "deferred" else stage, modes[mode])
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter_ns()
            handle = w.make_prepped_xfer("READ", local, left, remote, right, notif_msg=b"done")
            w.transfer(handle)
            while True:
                state = w.check_xfer_state(handle)
                if state == "DONE":
                    break
                if state != "PROC" or time.perf_counter_ns() - start > 10_000_000_000:
                    raise RuntimeError(f"NIXL {state} or timeout")
            stats = w.get_xfer_telemetry(handle)
            w.release_xfer_handle(handle)
            w.finish_copy(DST, DST)
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
        size = layers * len(SRC) * stage.raw
        if producer is not None:
            producer.get_new_notifs()
        after = torch.stack(list(caches.values()))
        if (
            stats.totalBytes != size
            or not torch.equal(after[:, DST].reshape_as(expected), expected)
            or not torch.equal(after[:, OTHER], before[:, OTHER])
        ):
            raise RuntimeError(f"READ validation failed: {mode}")
        if trial >= 0:
            output.write(
                json.dumps(
                    dict(
                        phase="loopback" if producer is not None else "peer",
                        layers=layers,
                        pages=len(SRC),
                        trial=trial,
                        order=order,
                        mode=mode,
                        payload_bytes=size,
                        total_us=(end - start) / 1000,
                        verified=True,
                    )
                )
                + "\n"
            )
    consumer.release_dlist_handle(local)
    consumer.release_dlist_handle(remote)
    consumer.remove_remote_agent(peer)
    consumer.deregister_memory(reg)
    stage.module.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--seed", type=int, default=2612)
    cli.add_argument("--trials", type=int, default=31)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    ensure_idle([args.gpu], gpu_table())
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        UCX_TLS="tcp,cuda_copy",
        UCX_NET_DEVICES="lo",
        UCX_RCACHE_MAX_UNRELEASED="1024",
    )
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)
    args.out.mkdir(parents=True)
    (args.out / "meta.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                shape=SHAPE,
                gpu=args.gpu,
                trials=args.trials,
                warmups=5,
                threads=1,
            )
        )
        + "\n"
    )
    with (args.out / "samples.jsonl").open("x") as out:
        for layers in (4, 28):
            stage_benchmark(args, layers, out)
            source = host_sample(layers, args.seed)
            producer = agent("di_p_")
            reg = register(producer, source)
            receive(
                args,
                layers,
                out,
                source,
                producer.get_agent_metadata(),
                regions(source),
                producer,
            )
            producer.deregister_memory(reg)
            print("verified KV staging and NIXL", layers, "layers", flush=True)


if __name__ == "__main__":
    main()
