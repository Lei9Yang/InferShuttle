"""Bundle only the derived metrics and per-rank time series into a portable HTML report."""

import argparse
import gzip
import json
import math
from pathlib import Path

from infer.gateway import STRATEGIES

from .report import build, measures, observed_page_grid, paired, validate


def compact(run):
    ranks = {"a0": [], "a1": [], "b0": []}
    for sample in run["samples"]:
        for r in sample.get("ranks", []):
            ranks[sample["node"] + str(r["engine"])].append(
                [round(sample["at"], 3), round(r["kv"] * 100, 2), r["waiting"], r["running"]]
            )
    return {
        "samples": ranks,
        "pos": run["position"],
        "duration": round(run["duration_s"], 3),
        "metrics": measures([run]),
    }


def payload(root, study):
    with gzip.open(root / study / "runs.jsonl.gz", "rt") as fh:
        records = [json.loads(line) for line in fh]
    rounds = validate(records)
    first = records[0]
    return {
        "rate": first["rate"],
        "grid": math.lcm(*observed_page_grid(records).values()),
        "long": first["sizes"]["long"],
        "n": len(first["records"]),
        "rounds": len(rounds),
        "arms": {
            key: {
                "all": measures([group[key] for group in rounds.values()]),
                "runs": [compact(group[key]) for group in rounds.values()],
            }
            for key in STRATEGIES
        },
        "pairs": [r for r in paired(rounds) if r["strategy"] == "token-aware"],
    }


def generate(root, studies, verify=False):
    for study in studies:
        build(root, study, verify=True)
    data = json.dumps(
        {study: payload(root, study) for study in studies}, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    page = Path(__file__).with_name("explore.html").read_text()
    if page.count("@@EXPERIMENTS@@") != 1:
        raise ValueError("Unexpected dashboard template")
    page = page.replace("@@EXPERIMENTS@@", data)
    output = root / "index.html"
    if verify:
        if not output.read_text() == page:
            raise ValueError("Stale dashboard")
    else:
        output.write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/pressure"))
    parser.add_argument(
        "--studies", nargs="+", default=["main", "rate", "context", "wide", "stress"]
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    generate(args.root, args.studies, args.verify)
