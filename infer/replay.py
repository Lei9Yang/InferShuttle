"""Compare ordinary pressure to Token-Aware on the same observed decision state."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .config import ROOT


def classify(choice, scores, after_slots, after_work, full, replicas, cost, unit):
    """Invert the V2 adjustment, holding all past decisions and engine samples fixed."""
    if choice not in scores or not scores:
        raise ValueError("Expected a valid token-aware selection")
    w = cost / unit
    pressure = {}
    for key, score in scores.items():
        # Scores are before dispatch. Both counters already contain this reservation.
        slots = after_slots[key] - int(key == choice)
        work = (after_work[key] - cost * int(key == choice)) / unit
        if slots < 0 or work < 0 or replicas[key] < 1 or not math.isfinite(score):
            raise ValueError("Inconsistent projected work or slot count")
        marginal = (slots + 0.5 + w * (work + w / 2)) / (1 + w)
        pressure[key] = score - (marginal - slots) / replicas[key]
        if pressure[key] + 1e-6 < slots / replicas[key]:
            raise ValueError("Reconstructed pressure below the local slot floor")
    if max(pressure.values()) - min(pressure.values()) <= 1e-6:
        return "tie"
    if pressure[choice] <= min(pressure.values()) + 1e-6:
        return "same"
    if 0 < len(full) < len(scores):
        return "capacity"
    return "work"


def summarize(report, events):
    cfg = report["token_aware"]
    groups = defaultdict(Counter)
    ranks = {}
    for run in report["runs"]:
        if run["strategy"] == "token-aware":
            ranks[run["clients"], run["repeat"]] = {
                k: info["ranks"] for k, info in run["stats"]["workers"].items()
            }
    sizes = {size: kind for kind, size in report["input_tokens"].items()}
    if len(sizes) != 2:
        raise ValueError("Expected two distinct input sizes")
    for c, rep, e in events:
        prompt = e["prompt_estimate"]
        cost = max(
            cfg["minimum_work"], math.ceil(prompt / cfg["prefill_ratio"]) + e["output_estimate"]
        )
        result = classify(
            e["chosen"],
            e["scores"],
            e["in_flight"],
            e["remaining_work"],
            e["full"],
            ranks[c, rep],
            cost,
            cfg["request_unit"],
        )
        groups[c, sizes[prompt]][result] += 1
    for level, arms in report["summary"].items():
        for kind in ("short", "long"):
            if groups[int(level), kind].total() != arms["token-aware"][kind]["n"]:
                raise ValueError("Decision counts do not match the completed requests")
    return groups


def public_events(rows):
    for row in rows:

        def values(field, parse=int, row=row):
            return {"cluster-" + k: parse(row[f"{field}_{k}"]) for k in ("a", "b")}

        yield (
            int(row["clients"]),
            int(row["repeat"]),
            {
                "prompt_estimate": int(row["prompt_estimate"]),
                "output_estimate": int(row["output_estimate"]),
                "chosen": row["chosen"],
                "scores": values("score", float),
                "in_flight": values("in_flight"),
                "remaining_work": values("remaining"),
                "full": [k for k, value in values("full").items() if value],
            },
        )


def live_events(folder, report):
    with (folder / "token-decisions.jsonl").open() as stream:
        events = iter(json.loads(line) for line in stream)
        current = next(events, None)
        for run in report["runs"]:
            if run["strategy"] != "token-aware":
                continue
            while current and current["at"] < run["end"]:
                if current["at"] >= run["start"]:
                    if current["reason"] != "load" or len(current["scores"]) != 2:
                        raise ValueError("Requires fresh metrics and independent sessions")
                    for key in current["scores"]:
                        current["in_flight"].setdefault(key, 0)
                        current["remaining_work"].setdefault(key, 0)
                    yield run["clients"], run["repeat"], current
                current = next(events, None)


def published(docs):
    reports = json.loads((docs / "token-aware-results.json").read_text())
    buckets = defaultdict(list)
    with (docs / "token-aware-decisions.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["strategy"] == "token-aware":
                buckets[row["experiment"]].append(row)
    return {
        name: summarize(report, public_events(buckets[name])) for name, report in reports.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", help="Completed compare-mixed run directory"
    )
    folder = parser.parse_args().folder
    if folder is None and not (ROOT / "docs/token-aware-decisions.csv").is_file():
        parser.error(
            "Pass the .run/comparison-* directory from ./di compare-mixed. "
            "For public summaries use python3 -m benchmarks.results."
        )
    if folder:
        report = json.loads((folder / "mixed.json").read_text())
        results = {"current": summarize(report, live_events(folder, report))}
    else:
        results = published(ROOT / "docs")
    print("experiment concurrency kind decisions same tie capacity work")
    for name, groups in results.items():
        for (clients, kind), n in sorted(groups.items()):
            print(name, clients, kind, n.total(), n["same"], n["tie"], n["capacity"], n["work"])


if __name__ == "__main__":
    main()
