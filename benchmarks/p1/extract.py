"""Export typed, de-identified Nsight activity intervals and metric values.

Only instrumented regions are exported. The portable results do not include
the profiler's process metadata, command lines, host addresses or local paths.
"""

import argparse
import csv
import json
import sqlite3
from bisect import bisect_left, bisect_right
from pathlib import Path

METRICS = [
    "gpu__time_duration.sum",
    "launch__registers_per_thread",
    "launch__grid_size",
    "launch__block_size",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_bytes.sum",
    "lts__t_sector_hit_rate.pct",
    "dram__bytes.sum",
    "pcie__read_bytes.sum",
    "pcie__write_bytes.sum",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_membar_per_warp_active.pct",
]


def read_ncu(src, kind):
    with src.open() as f:
        reader = csv.DictReader(f)
        units = next(reader)
        seen = {}
        for row in reader:
            name = row["Kernel Name"]
            if kind == "stage":
                backend = {"quant_copy": "int8", "fused_copy": "fused"}[name]
            else:
                j = sum(seen.values())
                if name != "range" or int(row["ID"]) != j or int(row["Device"]) != 0:
                    raise ValueError("Expected the GPU0 cuProfilerStart range series")
                backend = ("push", "hierarchical")[j % 2] if kind == "range" else "push-grid8"
            idx = seen.get(backend, 0)
            seen[backend] = idx + 1
            values = {
                k: float(row[k].replace(",", ""))
                for k in METRICS
                if k in row and row[k] not in ("", "n/a", "N/A")
            }
            if "gpu__time_duration.sum" not in values:
                raise RuntimeError(name + " missing counters")
            yield {
                "name": name,
                **({"calls": 128} if kind != "stage" else {}),
                "backend": backend,
                "device": int(row["Device"]),
                "arch": row["CC"],
                "direction": ("d2h", "h2d")[idx] if kind == "stage" else "reduce",
                "bytes": 29360128 if kind == "stage" else [2048, 8192, 32768][idx],
                "values": values,
                "units": {k: units[k] for k in values},
            }


def read_sql(path):
    c = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    labels = list(
        c.execute(
            "SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text like 'p1/%' AND end IS NOT NULL ORDER BY start"
        )
    )
    if not labels:
        raise ValueError("No marked intervals")
    reads = [
        (a, b, name.split("/")[-1]) for a, b, name, t in labels if name.startswith("p1/read/")
    ]
    ids = {i: n for i, n in c.execute("select id,value from StringIds")}
    tables = {x[0] for x in c.execute("SELECT name from sqlite_master WHERE type='table'")}
    events = []
    for a, b, dev, stream, n, grid, block, reg, xyz, wh in c.execute(
        "SELECT start,end,deviceId,streamId,shortName,gridX,blockX,registersPerThread,gridY*gridZ,blockY*blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        events.append((a, b, dev, stream, "kernel", ids[n], grid * xyz, block * wh, reg))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for a, b, dev, stream, kind, n in c.execute(
            "SELECT start,end,deviceId,streamId,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ):
            events.append((a, b, dev, stream, "memcpy", kind, n))
    events.sort()
    times = [r[0] for r in events]
    first = min(a for a, b, name, t in labels)
    for a, b, label, _t in labels:
        if label.startswith("p1/read/"):
            continue
        _, kind, rank, backend, label_size, trial = label.split("/")
        if int(trial) < 0:
            continue
        rank = int(rank)
        regions = [[x - a, y - a, int(i)] for x, y, i in reads if a <= x <= y <= b]
        act = []
        for x, y, dev, stream, typ, *vals in events[
            bisect_left(times, a) : bisect_right(times, b)
        ]:
            if dev == rank and y <= b:
                act.append([x - a, y - a, stream, typ, *vals])
        if not act:
            raise RuntimeError("No activity " + label)
        if (
            kind == "peer"
            and len(regions)
            != {"fused": 1, "pipeline": 4, "deferred": 4, "pipeline2": 2}[backend]
        ):
            raise RuntimeError((label, len(regions)))
        yield {
            "phase": kind,
            "rank": rank,
            "backend": backend,
            "trial": int(trial),
            "bytes": 29360128
            if kind == "stage"
            else int(label_size) * (1048576 if kind == "peer" else 1),
            "direction": label_size if kind == "stage" else kind,
            "start_ns": a - first,
            "span_ns": b - a,
            "read_ns": regions,
            "activity_ns": act,
        }
    c.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kind", choices=["stage", "range", "grid8"], default="stage")
    args = p.parse_args()
    rows = list(
        read_sql(args.input)
        if args.input.suffix == ".sqlite"
        else read_ncu(args.input, args.kind)
    )
    if (
        args.input.suffix == ".csv"
        and len(rows) != {"stage": 4, "range": 6, "grid8": 3}[args.kind]
    ):
        raise ValueError("Incomplete NCU export")
    if not rows:
        raise ValueError("empty profile")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
    print(args.out.name, len(rows))


if __name__ == "__main__":
    main()
