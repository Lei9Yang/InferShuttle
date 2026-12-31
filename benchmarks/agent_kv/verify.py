"""Check the complete published Agent KV experiment and count each workload separately."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from benchmarks.pressure.report import table

from . import chain_report, explore, headroom, parallel_report, recheck, recovery_report
from .audit import require, restore
from .parallel import RETURNS
from .report import BACKENDS, MODES
from .trials import CASES


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def check_matrix(rows, variants, cases, rounds):
    arms = [
        (backend, mode)
        for backend in variants
        for mode in (("plain",) if backend == "gpu" else MODES)
    ]
    expected = Counter(
        {
            (backend, mode, case, i): 1
            for backend, mode in arms
            for case in cases
            for i in range(1, rounds + 1)
        }
    )
    actual = Counter(
        (r["backend"], r["mode"], r.get("case", "chain"), int(r["repeat"])) for r in rows
    )
    require(actual == expected, "missing or duplicate measurement")


def totals(rows, group):
    parallel = group == "parallel"

    def count(key):
        return sum(int(r[key]) for r in rows)

    return dict(
        workload=group,
        units=len(rows),
        requests=16 * len(rows) if parallel else count("attempted"),
        calls=12 * len(rows) if parallel else count("calls"),
        calls_ok=count("calls_ok" if parallel else "valid_calls"),
        tasks=len(rows) * (4 if parallel else 1),
        task_ok=count("task_ok"),
    )


def verify(root):
    results = json.loads((root / "roundtrip.json").read_text())
    require(sorted(r["backend"] for r in results) == ["fused", "int8"], "kernel coverage")
    for r in results:
        require(
            r["pages"] == 19 and r["layers"] == 36 and r["values"] == 89653248, "kernel geometry"
        )
        require(r["reference_mismatches"] == r["guard_mismatches"] == 0, "CUDA reference check")
        if r["backend"] == "fused":
            require(r["max_abs"] == r["rmse"] == 0, "BF16 discrepancy")
    explore.generate(root, verify=True)
    chain_report.build(root / "chain", verify=True)
    parallel_report.build(root / "parallel", verify=True)
    recheck.recheck(root, verify=True)
    replay = [dict(backend="int8", **row) for row in recovery_report.build(root, verify=True)]
    check_matrix(replay, ["int8"], ["chain"], 24)
    trials = read(root / "trials.csv")
    direct = [r for r in trials if r["case"] != "http"]
    http = [r for r in trials if r["case"] == "http"]
    wide = headroom.build(root, verify=True)
    chain = read(root / "chain/trials.csv")
    multi = read(root / "parallel/batches.csv")
    check_matrix(direct, BACKENDS, CASES, 24)
    check_matrix(http, BACKENDS, ["http"], 24)
    check_matrix(wide, ["gpu", "native"], ["pressure"], 24)
    check_matrix(chain, BACKENDS, ["chain"], 24)
    check_matrix(multi, ["gpu", "native", "int8"], RETURNS, 6)
    for path in (root / "parallel").glob("*.json.gz"):
        cfg = restore(path)["config"]
        require(
            cfg["gpu_blocks"] == 544 and cfg["reserve_fraction"] == 0.6 and cfg["seed"] == 7123,
            "parallel profile",
        )
    result = [
        totals(rows, name)
        for rows, name in [
            (direct, "direct"),
            (wide, "headroom"),
            (http, "http"),
            (chain, "chain"),
            (replay, "cold_retry"),
            (multi, "parallel"),
        ]
    ]
    for row in result:
        require(
            0 <= row["task_ok"] <= row["tasks"] and 0 <= row["calls_ok"] <= row["calls"], "counts"
        )
    result.append(
        dict(
            workload="all", **{k: sum(r[k] for r in result) for k in result[0] if k != "workload"}
        )
    )
    return table(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    parser.add_argument("--write-totals", action="store_true")
    args = parser.parse_args()
    text = verify(args.root)
    path = args.root / "totals.csv"
    if args.write_totals:
        path.write_text(text)
    else:
        require(path.read_text() == text, "stale totals")
    print(text, end="")
