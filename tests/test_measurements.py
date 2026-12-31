"""Recompute the published comparison from the two anonymized CSVs."""

import csv
import json
import unittest
from collections import defaultdict
from statistics import mean

from infer.bench import percentiles, summarize
from infer.compare import aggregate, transitions
from infer.config import ROOT

DOCS = ROOT / "docs"


def load_rows(name):
    by_run = defaultdict(list)
    with (DOCS / f"load-aware-{name}.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = row["experiment"], row["scenario"], int(row["pair"]), row["strategy"]
            by_run[key].append(row)
    return by_run


@unittest.skipUnless(
    any(DOCS.glob("load-aware-*.csv")) or (DOCS / "load-aware-results.json").exists(),
    "Needs optional load-aware request, metric and result exports",
)
class Measurements(unittest.TestCase):
    def setUp(self):
        self.results = json.loads((DOCS / "load-aware-results.json").read_text())

    def test_recompute_each_run_and_aggregate(self):
        rows = load_rows("requests")
        for experiment, report in self.results.items():
            previous = {}
            params = report["params"]
            for run in report["runs"]:
                key = experiment, run["scenario"], run["pair"], run["strategy"]
                model = run["summary"]["model"]
                groups = [[] for _ in range(params["sessions"])]
                for row in rows.pop(key):
                    index = int(row["session_index"]) - 1
                    self.assertEqual(int(row["turn"]), len(groups[index]) + 1)
                    groups[index].append(
                        dict(
                            deployment=row["deployment"],
                            elapsed_ms=float(row["elapsed_ms"]),
                            ttft_ms=float(row["ttft_ms"]),
                        )
                    )
                self.assertTrue(all(len(g) == params["turns"] for g in groups))
                run["groups"] = groups
                self.assertEqual(
                    summarize(groups, run["duration"], model, params["concurrency"]),
                    run["summary"],
                )
                if params.get("follow_sessions") and key[2:] in previous:
                    self.assertEqual(transitions(previous[key[2:]], groups), run["transitions"])
                previous[key[2:]] = groups
                if run["strategy"] == "load-aware":
                    self.assertEqual(
                        run["summary"]["requests_by_deployment"], run["stats"]["choices"]
                    )
            self.assertEqual(
                report["summary"], aggregate(report["runs"], model, params["concurrency"])
            )
        self.assertFalse(rows)

    def test_recompute_worker_statistics(self):
        rows = load_rows("metrics")
        for experiment, report in self.results.items():
            for run in report["runs"]:
                key = experiment, run["scenario"], run["pair"], run["strategy"]
                samples = rows.pop(key)
                for deployment, stats in run["stats"]["workers"].items():
                    points = [p for p in samples if p["deployment"] == deployment]
                    self.assertEqual(len(points), stats["samples"] * stats["ranks"])
                    self.assertEqual(len({p["engine"] for p in points}), stats["ranks"])
                    for field in ("running", "waiting"):
                        self.assertEqual(
                            round(mean(int(p[field]) for p in points), 3),
                            stats["mean_" + field + "_per_rank"],
                        )
                    self.assertEqual(max(int(p["waiting"]) for p in points), stats["max_waiting"])
                    self.assertEqual(
                        round(max(float(p["kv_fraction"]) for p in points), 6),
                        stats["peak_kv_fraction"],
                    )
                    self.assertEqual(
                        percentiles([float(p["scrape_ms"]) for p in points]), stats["scrape_ms"]
                    )
        self.assertFalse(rows)
