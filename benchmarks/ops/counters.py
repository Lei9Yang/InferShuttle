"""Decode only the specified Nsight Compute metrics. Never publish process columns."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from benchmarks.p1.extract import METRICS
from benchmarks.p1.range_tp import READY_MODES, READY_SIZES
from benchmarks.p1.stats import read, require
from infer.operators.push import dispatch

STALLS = ("barrier", "long_scoreboard", "short_scoreboard", "wait", "membar")


def decode(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        units = next(reader)
        for i, r in enumerate(reader):
            require(
                i < len(READY_MODES) * len(READY_SIZES)
                and r["Kernel Name"] == "range"
                and int(r["ID"]) == i
                and int(r["Device"]) == 0,
                "unexpected NCU range",
            )
            values = {
                k: float(r[k].replace(",", ""))
                for k in METRICS
                if r.get(k) not in (None, "", "n/a", "N/A")
            }
            yield dict(
                index=i,
                backend=READY_MODES[i % len(READY_MODES)],
                size=READY_SIZES[i // len(READY_MODES)],
                gpu=0,
                cc=r["CC"],
                values=values,
                units={k: units[k] for k in values},
            )


def summarize(data):
    rows = []
    require(
        bool(data["version"]) and re.fullmatch(r"[0-9a-f]{64}", data["capture_sha256"]),
        "NCU provenance",
    )
    require(len(data["series"]) == len(READY_MODES) * len(READY_SIZES), "NCU ranges missing")
    for i, x in enumerate(data["series"]):
        name = x["backend"]
        size = x["size"]
        require(
            (x["index"], x["gpu"], name, size)
            == (i, 0, READY_MODES[i % len(READY_MODES)], READY_SIZES[i // len(READY_MODES)]),
            "NCU range order",
        )
        v = x["values"]
        launch = dispatch(name, size)
        require(
            all(map(math.isfinite, v.values()))
            and len(v) == len(METRICS)
            and set(v) == set(x["units"]) == set(METRICS)
            and all(
                x["units"]["pcie__" + op + "_bytes.sum"] == "byte" for op in ("read", "write")
            )
            and all(
                x["units"]["smsp__warp_issue_stalled_" + k + "_per_warp_active.pct"] == "%"
                for k in STALLS
            ),
            "unexpected metrics or units",
        )
        for key, desired in [
            ("launch__grid_size", launch.blocks),
            ("launch__block_size", launch.threads),
        ]:
            require(v[key] == desired, "different launch")
        row = dict(
            kib=size // 1024,
            mode=name,
            blocks=launch.blocks,
            threads=launch.threads,
            calls=128,
            registers=v["launch__registers_per_thread"],
            active_pct=v["sm__warps_active.avg.pct_of_peak_sustained_active"],
            read_bytes=v["pcie__read_bytes.sum"] / 128,
            write_bytes=v["pcie__write_bytes.sum"] / 128,
        )
        for k in STALLS:
            pct = v["smsp__warp_issue_stalled_" + k + "_per_warp_active.pct"]
            require(0 <= pct <= 100, "stall range")
            row[k + "_pct"] = pct
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    report = dict(
        version=args.version,
        series=list(decode(args.csv)),
        capture_sha256=hashlib.sha256(args.capture.read_bytes()).hexdigest(),
    )
    table = summarize(report)
    if args.check:
        require(report == read(args.out), "NCU export mismatch")
    else:
        with args.out.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print("VERIFIED", len(table), "ranges", args.version, flush=True)


if __name__ == "__main__":
    main()
