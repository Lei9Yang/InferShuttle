"""Render a standalone comparison of actual Dynamo decisions and observed tool-return latency."""

import argparse
import csv
import json
from pathlib import Path

from benchmarks.agent_kv.audit import require, restore
from benchmarks.pressure.report import table

from .natural_report import build


def read_table(folder, name):
    def typed(v):
        if v == "":
            return None
        try:
            return float(v)
        except ValueError:
            return v

    with (folder / (name + ".csv")).open() as f:
        return [{k: typed(v) for k, v in r.items() if k != "ref"} for r in csv.DictReader(f)]


def overview(studies):
    """One row per workload and deployment. Always compare paired successful returns."""
    for name, study in studies.items():
        capacity = {r["kv_tokens"] for r in study["capacity"]}
        for case in study["cases"]:
            pairs = {
                r["baseline"]: r
                for r in study["pairs"]
                if r["case"] == case and r["treatment"] == "agent"
            }
            stats = {r["arm"]: r for r in study["summary"] if r["case"] == case}
            direct, reserve = pairs["native"], pairs["reserve"]
            agent = stats["agent"]
            yield dict(
                profile=name,
                gateway=study["proxy"],
                extra_probe=study["opportunistic"],
                gpu_tokens_per_rank=next(iter(capacity)) if len(capacity) == 1 else None,
                case=case,
                pairs=int(direct["pairs"]),
                native_ms=direct["off_ms"],
                reserve_ms=reserve["off_ms"],
                agent_ms=direct["on_ms"],
                ttft_saved_pct=direct["mean_reduction_pct"],
                ttft_saved_ms=direct["mean_saved_ms"],
                ttft_low_ms=direct["low_ms"],
                ttft_high_ms=direct["high_ms"],
                ttft_wins=int(direct["faster"]),
                supplemental_saved_ms=reserve["mean_saved_ms"],
                native_task_ms=direct["off_task_ms"],
                agent_task_ms=direct["on_task_ms"],
                task_saved_pct=direct["task_reduction_pct"],
                task_saved_ms=direct["task_saved_ms"],
                task_low_ms=direct["task_low_ms"],
                task_high_ms=direct["task_high_ms"],
                task_wins=int(direct["task_faster"]),
                agent_control_ms=agent["control_ms"],
                outside_control_cost_ms=direct["outside_control_cost_ms"],
                other_cost_ms=direct["other_cost_ms"],
                native_cross=int(stats["native"]["cross"]),
                reserve_cross=int(stats["reserve"]["cross"]),
                agent_cross=int(agent["cross"]),
                agent_aligned=int(agent["aligned_lease"]),
                agent_strict=int(agent["verified_lease"]),
                native_computed=stats["native"]["computed"],
                agent_computed=agent["computed"],
            )


def render(root, verify=False):
    studies = {}
    for path in sorted(root.glob("*/replay.json.gz")):
        folder = path.parent
        build(folder)
        evidence = restore(path)
        cfg = evidence["config"]
        studies[folder.name] = dict(
            proxy=cfg["proxy"],
            capacity=evidence.get("capacity", []),
            opportunistic=cfg["opportunistic_query"],
            blocks=cfg["gpu_blocks"],
            rounds=cfg["rounds"],
            cases=cfg["cases"],
            summary=read_table(folder, "summary"),
            pairs=read_table(folder, "pairs"),
            pathways=read_table(folder, "pathways"),
            stages=read_table(folder, "stages"),
            rows=read_table(folder, "episodes"),
        )
    require(studies, "no verified autonomous replay")
    raw = json.dumps(studies, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("natural_view.html").read_text()
    require(template.count("__DATA__") == 1, "data slot")
    html = template.replace("__DATA__", raw)
    index = root / "index.html"
    combined = table(list(overview(studies)))
    output = root / "overview.csv"
    if verify:
        require(index.read_text() == html, "out-of-date unpinned comparison")
        require(output.read_text() == combined, "out-of-date unpinned summary")
    else:
        index.write_text(html)
        output.write_text(combined)
    print("Verified", sum(len(s["rows"]) for s in studies.values()), "unpinned trial rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("docs/cluster-kv/natural"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    render(args.folder, args.verify)
