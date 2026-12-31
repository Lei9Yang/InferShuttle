"""Build the public operator tables from fresh runs, without historical snapshots."""

import argparse
from pathlib import Path

from . import metrics
from .report import csv_bytes
from .serving import LONG_ROUNDS, POOL_ROUNDS, matched_blocks, service


def tables(study, raw):
    if study == "holdout":
        micro = metrics.micro(raw)
        return {"tp-holdout": micro, "tp-micro": metrics.summarize_micro(micro)}
    if study == "long":
        return service(raw, "long", LONG_ROUNDS)
    if study == "pool":
        data = service(raw, "pool", POOL_ROUNDS)
        data.update(service(raw, "mixed", POOL_ROUNDS))
        data["pool-matched-blocks"] = list(matched_blocks(data["pool-paired-rounds"]))
        return data
    raise ValueError(study)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("holdout", "long", "pool"))
    p.add_argument("raw", type=Path, help="Run directory, or services/ for the PD study")
    p.add_argument("out", type=Path, help="New directory for CSV results")
    args = p.parse_args()
    if not args.raw.is_dir() or args.out.exists():
        p.error("Supply an existing input directory and a new output directory.")
    data = {name: csv_bytes(rows) for name, rows in tables(args.study, args.raw).items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, blob in data.items():
        (args.out / (name + ".csv")).write_bytes(blob)
    print(f"{args.study}: wrote {len(data)} CSV tables to {args.out}")


if __name__ == "__main__":
    main()
