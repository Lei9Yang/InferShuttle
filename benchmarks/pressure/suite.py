"""Offline validation of the published Qwen3-8B comparison matrix."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from .report import build, observed_page_grid, paired, table, validate

# repeats, requests per arm, target req/s, long prompt tokens, usable GPU blocks
CONDITIONS = {
    "main": (6, 160, 7, 8096, 135),
    "context": (3, 160, 7, 1526, 135),
    "rate": (3, 160, 3, 8096, 135),
    "wide": (3, 160, 7, 8096, 543),
    "stress": (6, 160, 18, 8096, 543),
}


def audit(root, conditions=CONDITIONS):
    salts = set()
    trials = {}
    results = []
    for name, (repeats, count, rate, length, grid) in conditions.items():
        stats = build(root, name, verify=True)
        with gzip.open(root / name / "runs.jsonl.gz", "rt") as stream:
            runs = [json.loads(row) for row in stream]
        groups = validate(runs)
        pages = observed_page_grid(runs)
        if len(groups) != repeats or set(pages.values()) != {grid}:
            raise ValueError(f"{name}: unexpected round count or page grid")
        for row in runs:
            if row["nonce"] in salts:
                raise ValueError(f"{name}: reused cold prefix")
            salts.add(row["nonce"])
            if (
                row["model"] != "Qwen/Qwen3-8B"
                or row["seed"] != 72870 + row["repeat"]
                or row["rate"] != rate
                or row["sizes"] != {"short": 56, "long": length}
                or len(row["records"]) != count
            ):
                raise ValueError(f"{name}: unexpected load profile")
            for r in row["records"]:
                key = row["repeat"], r["index"]
                when = rate * r["scheduled_s"]
                kind, original = trials.setdefault(key, (r["kind"], when))
                if r["kind"] != kind or not math.isclose(when, original, abs_tol=1e-9):
                    raise ValueError(f"{name}: arrival pattern differs")
                if "error" not in r and len(r.get("digest", "")) != 20:
                    raise ValueError(f"{name}: missing response digest")
        comparisons = paired(groups)
        for method, base in (
            ("token-aware", "baseline"),
            ("token-aware", "load-aware"),
            ("load-aware", "baseline"),
        ):
            pair = [p for p in comparisons if p["strategy"] == method and p["reference"] == base]
            column = "all_ttft_ms_p95_pct"
            result = dict(
                condition=name,
                strategy=method,
                reference=base,
                repeats=repeats,
                faster_ttft_p95=sum(p[column] < 0 for p in pair),
                matched=sum(p["matched"] for p in pair),
                changed_digests=sum(p["changed_digests"] for p in pair),
                changed_lengths=sum(p["changed_lengths"] for p in pair),
                failures=stats[method]["failures"],
                fallback=stats[method]["fallback"],
                scrape_errors=stats[method]["scrape_errors"],
            )
            result.update(
                {
                    "median_" + key: median(p[key] for p in pair)
                    for key in pair[0]
                    if key.endswith("_pct")
                }
            )
            results.append(result)
    return table(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/pressure"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    from benchmarks.results import DOCS, scheduling

    if (
        args.verify
        and args.root.resolve() == DOCS / "pressure"
        and not any(args.root.glob("*/runs.jsonl.gz"))
    ):
        ttft, rate = scheduling()
        print(f"Public CSV only: 15 comparisons, main TTFT P95 {ttft:+.2f}%, req/s {rate:+.2f}%")
        raise SystemExit(0)
    data = audit(args.root)
    path = args.root / "comparisons.csv"
    if args.verify:
        if data != path.read_text():
            raise ValueError("Cross-condition report differs from raw runs")
    else:
        path.write_text(data)
    print("Verified", len(CONDITIONS), "workloads and", len(data.splitlines()) - 1, "comparisons")
