"""Seeded BF16 transport checks with quantization, page permutations and guards."""

import argparse
import json
import math
import os
import random
from pathlib import Path

from benchmarks.kv import quant_ref
from infer.engine import ensure_idle, gpu_table
from infer.operators.staging import KVStage

SEED = 271261


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=128)
    args = p.parse_args()
    if args.out.exists() or args.trials < 1:
        p.error("Please use a new file and positive trials")
    ensure_idle([0], gpu_table())
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    import torch

    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pages = 13
    with args.out.open("x") as f:
        for layers in (4, 28):
            # Two guard pages and eight unused BF16 values at the end of every row.
            row = 2 * 64 * 8 * 128
            backing = torch.full(
                (layers, pages + 2, row + 8), -43.0, dtype=torch.bfloat16, device="cuda"
            )
            padded = backing[:, 1:-1, :row].view(layers, pages, 2, 64, 8, 128)
            gpu = {str(i): v for i, v in enumerate(padded.unbind())}
            full = KVStage(gpu)
            quant = KVStage(gpu, True)
            try:
                for trial in range(args.trials):
                    n = (1, 2, 3, 4, 7, 11, 13)[trial % 7]
                    src, host, dst = [rng.sample(range(pages), n) for _ in range(3)]
                    other = sorted(set(range(pages)) - set(dst))
                    distribution = ("gaussian", "log-scale", "integers", "zeros+outlier")[
                        trial % 4
                    ]
                    padded.normal_()
                    if distribution == "log-scale":
                        padded.mul_(
                            torch.logspace(-4, 3, pages, device="cuda", dtype=torch.bfloat16)[
                                None, :, None, None, None, None
                            ]
                        )
                    if distribution == "integers":
                        padded.random_(-256, 256)
                    if distribution == "zeros+outlier":
                        padded[:, src[0]] = 0
                        padded[:, :, 0, 0, 0, 0] = 256
                        padded[:, :, 1, 0, 0, 0] = -512
                    before = backing.clone()
                    ref = padded[:, src].contiguous()
                    qref = quant_ref(ref)
                    delta = qref.float() - ref.float()
                    qmax = delta.abs().amax().item()
                    qrms = delta.square().mean().sqrt().item()
                    for mode in ["fused", "pipeline", "int8-bulk", "int8-pipeline"]:
                        stage = quant if mode.startswith("int8") else full
                        backing.copy_(before)
                        stage.arena.zero_()
                        stage.move(src, host, read_host=False)
                        # Poison destinations so that even identity maps require a real write.
                        padded[:, dst] = math.nan
                        order = rng.sample(range(n), n)
                        if "pipeline" in mode:
                            events = [
                                stage.move([dst[i]], [host[i]], read_host=True, asynchronous=True)
                                for i in order
                            ]
                            for ev in events[::-1]:
                                ev.synchronize()
                        else:
                            stage.move(dst, host, read_host=True)
                        actual = padded[:, dst]
                        expected = qref if stage is quant else ref
                        guard = (
                            torch.equal(backing[:, :1], before[:, :1])
                            and torch.equal(backing[:, -1:], before[:, -1:])
                            and torch.equal(backing[:, :, row:], before[:, :, row:])
                            and torch.equal(
                                padded[:, other].flatten(2), before[:, 1:-1, :row][:, other]
                            )
                        )
                        errors = int(torch.count_nonzero(actual != expected))
                        r = dict(
                            layers=layers,
                            trial=trial,
                            distribution=distribution,
                            mode=mode,
                            pages=n,
                            src=src,
                            host=host,
                            dst=dst,
                            order=order if "pipeline" in mode else list(range(n)),
                            elements=ref.numel(),
                            mismatches=errors,
                            untouched=guard,
                            max_abs_bf16=qmax if stage is quant else 0.0,
                            rmse_bf16=qrms if stage is quant else 0.0,
                        )
                        print(json.dumps(r, allow_nan=False), file=f)
                        if errors or not guard:
                            raise ArithmeticError(r)
                    if (trial + 1) % 32 == 0:
                        f.flush()
                        print("Checked KV", layers, trial + 1, flush=True)
            finally:
                torch.cuda.synchronize()
                for s in [full, quant]:
                    s.module.close()


if __name__ == "__main__":
    main()
