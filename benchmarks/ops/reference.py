"""Replay the numeric probe's CUDA input generator on one GPU with explicit rounding."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.p1.check_tp import TYPES, random_case
from benchmarks.p1.stats import read, records, require

from .numerics import BATCHES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output path")
    import torch

    cfg = read(args.input / "meta.json")
    records0 = records(args.input / "rank0.jsonl")
    expected = {(r["kib"], r["pattern"], r["mode"]): r["digest"] for r in records0}
    args.out.mkdir(parents=True)
    with (args.out / "reference.jsonl").open("x") as f:
        for b in BATCHES:
            g = torch.Generator(device="cuda").manual_seed(cfg["seed"] + b)
            for pat in TYPES:
                src = torch.stack([random_case(2048 * b, pat, g) for _ in range(cfg["repeats"])])
                a, bb, c, d = src.unbind(1)
                results = {
                    "paired_f32": ((a.float() + bb.float()) + (c.float() + d.float())).bfloat16(),
                    "serial_bf16": ((a + bb) + c) + d,
                    "paired_bf16": (a + bb) + (c + d),
                }
                row = {
                    k: hashlib.sha256(x.view(torch.int16).cpu().numpy().tobytes()).hexdigest()
                    for k, x in results.items()
                }
                require(row["paired_f32"] == expected[b * 2, pat, "push-auto"], "generator drift")
                print(json.dumps(dict(kib=2 * b, pattern=pat, **row)), file=f)
    print("VERIFIED numeric input reconstruction", flush=True)


if __name__ == "__main__":
    main()
