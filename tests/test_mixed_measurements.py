"""Independently reconstruct all published three-way trials from anonymized rows."""

import csv
import json
import unittest
from collections import Counter, defaultdict
from statistics import mean

from infer.config import ROOT
from infer.mixed import aggregate, mix, quantiles, summarize, trial_order, validate
from infer.replay import classify, published

DOCS = ROOT / "docs"


def rows(name):
    grouped = defaultdict(list)
    with (DOCS / f"token-aware-{name}.csv").open(newline="") as f:
        for rec in csv.DictReader(f):
            key = rec["experiment"], int(rec["clients"]), int(rec["repeat"]), rec["strategy"]
            grouped[key].append(rec)
    return grouped


@unittest.skipUnless(
    any(DOCS.glob("token-aware-*.csv")) or (DOCS / "token-aware-results.json").exists(),
    "Needs optional token-aware request, metric and result exports",
)
class PublishedMixedTrials(unittest.TestCase):
    def setUp(self):
        self.reports = json.loads((DOCS / "token-aware-results.json").read_text())

    def test_replay_workloads_and_per_class_latency(self):
        data = rows("requests")
        for experiment, report in self.reports.items():
            params = report["params"]
            runs = report["runs"]
            self.assertEqual(
                len(runs), 3 * len(params["concurrency"].split(",")) * params["repeats"]
            )
            for step, run in enumerate(runs):
                c, k, n = run["clients"], run["strategy"], run["repeat"]
                self.assertEqual(k, trial_order(n - 1)[step % 3])
                raw = data.pop((experiment, c, n, k))
                records = []
                for i, r in enumerate(raw):
                    rec = {
                        field: int(r[field])
                        for field in ("index", "limit", "prompt_tokens", "completion_tokens")
                    }
                    rec.update({field: float(r[field]) for field in ("ttft_ms", "elapsed_ms")})
                    rec.update(kind=r["kind"], deployment=r["deployment"])
                    self.assertEqual(rec["index"], i)
                    self.assertEqual(rec["limit"], report["max_tokens"][r["kind"]])
                    self.assertEqual(rec["prompt_tokens"], report["input_tokens"][r["kind"]])
                    self.assertTrue(0 < rec["completion_tokens"] <= rec["limit"])
                    self.assertTrue(0 < rec["ttft_ms"] <= rec["elapsed_ms"])
                    records.append(rec)
                self.assertEqual(
                    [r["kind"] for r in records],
                    mix(params["requests"], params["long_percent"], params["seed"] + n - 1),
                )
                totals = Counter()
                for r in records:
                    totals[r["deployment"]] += r["completion_tokens"]
                self.assertEqual(dict(totals), run["output_by_deployment"])
                self.assertEqual(summarize(records, run["duration"]), run["summary"])
                run["records"] = records
                validate(run)
            self.assertEqual(aggregate(runs), report["summary"])
        self.assertFalse(data)

    def test_actual_deployment_matches_eligible_scores_and_prompt_sizes(self):
        decisions, requests = rows("decisions"), rows("requests")
        for experiment, report in self.reports.items():
            for run in report["runs"]:
                strategy = run["strategy"]
                if strategy == "baseline":
                    continue
                key = experiment, run["clients"], run["repeat"], strategy
                trace, replies = decisions.pop(key), requests[key]
                self.assertEqual(len(trace), len(replies))
                self.assertEqual(Counter(d["chosen"] for d in trace), run["stats"]["choices"])
                for seq, d in enumerate(trace):
                    self.assertEqual(int(d["sequence"]), seq)
                    active = int(d["in_flight_a"]) + int(d["in_flight_b"])
                    self.assertTrue(1 <= active <= run["clients"])
                    scores = {k: float(d[f"score_{k}"]) for k in ("a", "b")}
                    allowed = {k: v for k, v in scores.items() if d[f"full_{k}"] != "1"}
                    chosen = d["chosen"].removeprefix("cluster-")
                    eligible = allowed or scores
                    self.assertIn(chosen, eligible)
                    self.assertEqual(scores[chosen], min(eligible.values()))
                if strategy == "token-aware":
                    # The proxy can receive concurrent requests out of submission order.
                    self.assertEqual(
                        Counter(
                            (d["chosen"], d["prompt_estimate"], d["output_budget"]) for d in trace
                        ),
                        Counter(
                            (r["deployment"], r["prompt_tokens"], r["limit"]) for r in replies
                        ),
                    )
        self.assertFalse(decisions)

    def test_replay_distinguishes_rank_pressure_from_estimated_work(self):
        study = published(DOCS)
        self.assertEqual(study.keys(), self.reports.keys())
        self.assertEqual(study["local_fast"][24, "long"]["work"], 38)
        case = dict(
            choice="b",
            scores={"a": 3.6675347222222223, "b": 2.9166666666666665},
            after_slots={"a": 7, "b": 5},
            after_work={"a": 389, "b": 220},
            full=[],
            replicas={"a": 2, "b": 1},
            cost=152,
            unit=64,
        )
        self.assertEqual(classify(**case), "work")
        case["full"] = ["a"]
        self.assertEqual(classify(**case), "capacity")
        case["after_work"]["b"] = 151
        with self.assertRaises(ValueError):
            classify(**case)

    def test_recompute_observed_queue_and_cache_values(self):
        data = rows("metrics")
        for experiment, report in self.reports.items():
            for run in report["runs"]:
                key = experiment, run["clients"], run["repeat"], run["strategy"]
                raw = data.pop(key)
                for dep, info in run["stats"]["workers"].items():
                    pts = [r for r in raw if r["deployment"] == dep]
                    self.assertEqual(len(pts), info["ranks"] * info["samples"])
                    self.assertEqual(len({p["engine"] for p in pts}), info["ranks"])
                    for metric in ("running", "waiting"):
                        self.assertEqual(
                            round(mean(int(p[metric]) for p in pts), 3),
                            info[f"mean_{metric}_per_rank"],
                        )
                    self.assertEqual(max(int(p["waiting"]) for p in pts), info["max_waiting"])
                    self.assertEqual(
                        round(max(float(p["kv_fraction"]) for p in pts), 6),
                        info["peak_kv_fraction"],
                    )
                    times = quantiles(float(p["scrape_ms"]) for p in pts)
                    self.assertEqual({k: times[k] for k in ("p50", "p95")}, info["scrape_ms"])
        self.assertFalse(data)
