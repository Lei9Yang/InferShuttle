"""Replay the same interference with ample GPU KV capacity and quantify CPU costs."""

import argparse
from pathlib import Path

from benchmarks.pressure.report import table

from .audit import audit, require, restore
from .report import MODES, aggregate, paired, summarise_trial

PROFILES = (("gpu", ("plain",)), ("native", MODES))


def check_profile(cfg, baseline):
    for field, value in baseline.items():
        if field not in {"gpu_blocks", "first", "repeats", "cases"}:
            require(cfg[field] == value, "high-capacity profile mismatch")
    require(
        cfg["gpu_blocks"] == 4096
        and baseline["gpu_blocks"] == 136
        and cfg["first"] == 1
        and cfg["repeats"] == 24
        and cfg["cases"] == "pressure",
        "unexpected capacity or schedule",
    )


def build(root, verify=False):
    subset = root / "headroom"
    large = {}
    small = {}
    for backend, modes in PROFILES:
        run = restore(subset / "raw" / f"{backend}-01.json.gz")
        require(run["config"]["backend"] == backend, "backend")
        reference = []
        for first in [1] if backend == "gpu" else [1, 13]:
            original = restore(root / "raw" / f"{backend}-{first:02d}.json.gz")
            check_profile(run["config"], original["config"])
            reference.extend(r for r in audit(original) if r["case"] == "pressure")
        expanded = audit(run)
        for mode in modes:
            for source, target in [(reference, small), (expanded, large)]:
                rows = sorted((r for r in source if r["mode"] == mode), key=lambda r: r["repeat"])
                require([r["repeat"] for r in rows] == list(range(1, 25)), "trial coverage")
                target[backend, mode] = rows
    groups = []
    comparisons = []
    trials = []
    for key, rows in large.items():
        trials.extend(summarise_trial(r) for r in rows)
        groups.append(aggregate(rows))
        for comparator, ref in [
            ("136_blocks", small[key]),
            ("4096_blocks_gpu_only", large["gpu", "plain"]),
        ]:
            if ref is not rows:
                comparisons.append(dict(profile=comparator, **paired(rows, ref)))
    for name, data in (("summary", groups), ("trials", trials), ("paired", comparisons)):
        path = subset / f"{name}.csv"
        body = table(data)
        if verify:
            require(path.read_text() == body, "stale capacity comparison")
        else:
            path.write_text(body)
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    records = build(args.root, args.verify)
    print(len(records), "large GPU cache trials,", sum(r["task_ok"] for r in records), "OK")
