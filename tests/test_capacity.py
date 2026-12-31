import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchmarks.capacity import compare, summarize
from benchmarks.capacity.cli import main
from benchmarks.capacity.probe import prefix_id_for_seed


def samples(window="trial", *, count=40, rate=10, **changes):
    rows = []
    for seq in range(count):
        planned = seq * 1000 / rate
        long = seq % 4 == 0
        row = dict(
            schema_version=1,
            pool="blue",
            model="demo",
            hardware="sim",
            config_id="a",
            phase="healthy",
            profile="mixed",
            window=window,
            seed=3,
            timeout_s=30,
            max_inflight=8,
            seq=seq,
            planned_ms=planned,
            rate=rate,
            planned_count=count,
            sent_ms=planned + 1,
            end_ms=planned + 61,
            outcome="ok",
            ttft_ms=30,
            tpot_ms=5,
            completion_tokens=4,
            prompt_tokens=90 if long else 20,
            workload="long" if long else "short",
            input_size=64 if long else 8,
            max_tokens=8,
        )
        row.update(changes)
        rows.append(row)
    return rows


class CapacityReport(unittest.TestCase):
    def test_inclusive_duration_and_denominator(self):
        rows = samples(count=8)
        for row, outcome in zip(
            rows[:5], ("rejected", "error", "timeout", "interrupted", "dropped"), strict=True
        ):
            row["outcome"] = outcome
            if outcome == "dropped":
                row["sent_ms"] = None
        rows[5]["tpot_ms"] = None
        rows[6].update(ttft_ms=600, end_ms=1400)
        report = summarize(rows, min_requests=8)
        w = report["windows"][0]
        self.assertEqual(w["attempts"], sum(w["counts"].values()))
        self.assertEqual(w["counts"]["ok"], 3)
        self.assertEqual((w["met"], w["unknown"]), (1, 1))
        self.assertEqual(w["duration_ms"], 1400)
        self.assertEqual(w["drain_ms"], 600)
        self.assertEqual(w["attainment"], 1 / 8)
        self.assertEqual(w["miss_rate"], 7 / 8)
        self.assertEqual(w["rejection_rate"], 1 / 8)
        self.assertEqual(w["interruption_rate"], 1 / 8)
        self.assertAlmostEqual(w["goodput_rps"], 1 / 1.4)
        self.assertAlmostEqual(w["throughput_rps"], 3 / 1.4)
        self.assertAlmostEqual(w["sent_rps"], 7 / 1.4)
        self.assertAlmostEqual(
            sum(c["goodput_rps"] for c in w["by_workload"].values()), w["goodput_rps"]
        )
        self.assertEqual(w["ttft_ms_p95"], 600)
        self.assertEqual(w["lag_ms_p95"], 1)
        self.assertIn("dropped", w["reasons"])
        self.assertIsNone(report["capacity"][0]["verified_goodput_rps"])

    def test_unknown_strict_and_no_latency_fabrication(self):
        for key in ("prompt_tokens", "completion_tokens", "ttft_ms", "tpot_ms"):
            rows = samples()
            rows[1][key] = None
            w = summarize(rows)["windows"][0]
            self.assertEqual(w["unknown"], 1)
            self.assertEqual(w["met"], 39)
            self.assertEqual(w["reasons"], ["unknown"])
        w = summarize(samples(outcome="timeout"))["windows"][0]
        self.assertIsNone(w["ttft_ms_p95"])
        self.assertIsNone(w["tpot_ms_p95"])
        self.assertEqual(w["goodput_rps"], 0)

    def test_group_on_deployment_phase_and_input_distribution(self):
        groups = [samples()]
        for key in ("pool", "model", "hardware", "config_id", "phase", "profile"):
            groups.append(samples(key, **{key: "other"}))
        groups.append(samples("larger", input_size=512))
        report = summarize(row for group in groups for row in group)
        self.assertEqual(len(report["capacity"]), len(groups))
        self.assertTrue(all(c["verified_goodput_rps"] == 10 for c in report["capacity"]))

    def test_no_cherry_picking_or_hidden_starvation(self):
        rows = samples("low", rate=5) + samples("mid") + samples("high", rate=15)
        rows += samples("failed-repeat", seed=7)
        rows[-4]["outcome"] = "rejected"  # 97.5% overall, only 90% in the long class
        report = summarize(rows)
        self.assertEqual(report["windows"][-1]["reasons"], ["workload_attainment"])
        self.assertEqual(report["capacity"][0]["windows"], ["low"])
        self.assertEqual(
            report["capacity"][0]["blockers"], {"failed-repeat": ["workload_attainment"]}
        )
        self.assertEqual(report["capacity"][0]["verified_goodput_rps"], 5)
        self.assertIsNone(summarize(samples(count=4))["capacity"][0]["verified_goodput_rps"])

    def test_lag_and_incomplete_plans_are_not_evidence(self):
        rows = samples()
        for row in rows:
            row.update(sent_ms=row["sent_ms"] + 55, end_ms=row["end_ms"] + 55)
        self.assertEqual(summarize(rows)["windows"][0]["reasons"], ["send_lag"])
        for key in ("max_tokens", "input_size", "planned_count"):
            w = summarize(samples(**{key: None}))["windows"][0]
            self.assertIn("incomplete_plan", w["reasons"])
        rows = samples()
        rows[0].update(sent_ms=56, end_ms=116)
        w = summarize(rows)["windows"][0]
        self.assertEqual(w["lag_ms_p95"], 1)
        self.assertIn("send_lag", w["reasons"])

    def test_request_errors_invalidate_even_a_high_attainment_window(self):
        rows = samples()
        rows[1].update(outcome="error", status=401)
        w = summarize(rows)["windows"][0]
        self.assertGreater(w["attainment"], 0.95)
        self.assertEqual(w["reasons"], ["invalid_request"])
        self.assertEqual(w["http_status"], {"401": 1})

    def test_invalid_data_rejected_without_copying_arbitrary_fields(self):
        rows = samples()
        for bad in ([], rows[1:], rows[:-1], rows + rows[-1:], [None]):
            with self.assertRaises(ValueError):
                summarize(bad)
        for key, value in (
            ("rate", float("nan")),
            ("sent_ms", -1),
            ("schema_version", 2),
            ("completion_tokens", 30),
            ("ttft_ms", 50),
            ("max_tokens", True),
            ("model", "https://sensitive"),
            ("outcome", "bad"),
            ("phase", "different"),
        ):
            changed = samples()
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(changed)
        rows[0].update(prompt="private", url="private", error="private")
        self.assertNotIn("private", json.dumps(summarize(rows)))


class CapacityGate(unittest.TestCase):
    def test_window_identity_and_legacy_compatibility(self):
        a = samples("a", prefix_mode="unique", prefix_id="111111111111111111")
        b = samples("b", prefix_mode="unique", prefix_id="222222222222222222")
        r = samples("r", prefix_mode="replay", prefix_id=prefix_id_for_seed(3))
        old = summarize(samples("old"))
        self.assertEqual(old["windows"][0]["prefix_mode"], "legacy")
        self.assertIsNone(old["windows"][0]["prefix_id"])
        self.assertEqual(compare(summarize(a), summarize(b))["status"], "pass")
        self.assertEqual(len(summarize(a + b + r)["capacity"]), 2)
        for other in (summarize(r), old):
            with self.assertRaises(ValueError):
                compare(summarize(a), other)
        reused = [dict(row, prefix_id=a[0]["prefix_id"]) for row in b]
        with self.assertRaises(ValueError):
            compare(summarize(a), summarize(reused))
        with self.assertRaises(ValueError):
            summarize(a + reused)
        for invalid in ("not-a-prefix", "111111111111111111", None):
            with self.assertRaises(ValueError):
                summarize(dict(row, prefix_id=invalid) for row in r)

    def test_partial_cache_coverage(self):
        rows = samples()
        rows[0]["cached_tokens"], rows[1]["cached_tokens"] = 5, 0
        w = summarize(rows)["windows"][0]
        self.assertEqual(w["cached_tokens_observed"], 2)
        self.assertEqual(w["cached_tokens_total"], 5)
        self.assertEqual(w["cache_hit_requests"], 1)
        self.assertEqual(w["by_workload"]["short"]["cache_hit_requests"], 0)

    def test_two_equally_bad_reports_cannot_pass(self):
        bad = summarize(samples(), ttft_ms=10)
        result = compare(bad, bad)
        self.assertEqual(result["status"], "regression")
        self.assertTrue(result["windows"][0]["candidate_slo_failed"])
        self.assertFalse(result["windows"][0]["qualification_lost"])
        bad["windows"][0].update(qualified=True, reasons=[])
        with self.assertRaises(ValueError):
            compare(bad, bad)

    def test_no_mixing_simulation_and_inference(self):
        sim = samples("sim", source="simulation")
        real = samples("real", source="inference")
        combined = summarize(sim + real)
        self.assertEqual({c["source"] for c in combined["capacity"]}, {"simulation", "inference"})
        with self.assertRaises(ValueError):
            compare(summarize(sim), summarize(real))

    def test_distinct_seeds_can_be_paired_out_of_order(self):
        a = samples("a", seed=1) + samples("b", seed=2)
        b = samples("c", seed=2) + samples("d", seed=1)
        self.assertEqual(compare(summarize(a), summarize(b))["status"], "pass")

    def test_gate_per_class_and_complete_outage(self):
        baseline = summarize(samples())
        candidate = samples("new", config_id="b")
        self.assertEqual(compare(baseline, summarize(candidate))["status"], "pass")
        for r in candidate[:8:4]:
            r["ttft_ms"] = 40
        result = compare(baseline, summarize(candidate))
        metrics = result["windows"][0]["metrics"]
        self.assertFalse(metrics["overall"]["ttft_ms_p95"]["regression"])
        self.assertTrue(metrics["workload/long"]["ttft_ms_p95"]["regression"])
        self.assertEqual(result["status"], "regression")
        down = summarize(samples(outcome="timeout"))
        self.assertEqual(compare(baseline, down)["status"], "regression")
        with self.assertRaises(ValueError):
            compare(down, baseline)

    def test_reject_incomparable_and_ambiguous_reports(self):
        baseline = summarize(samples())
        cases = [
            {},
            summarize(samples(), ttft_ms=501),
            summarize(samples("a") + samples("b")),
            summarize(samples(max_tokens=20)),
            summarize(samples(rate=12)),
            summarize(samples(phase="outage")),
            summarize(samples(timeout_s=1)),
            summarize(samples(template_id="other")),
            summarize(samples(seed=4)),
            summarize(samples(prompt_tokens=None)),
        ]
        for report in cases:
            with self.assertRaises(ValueError):
                compare(baseline, report)

    def test_exit_codes_and_non_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as path,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            rows = Path(path) / "rows.jsonl"
            a, b = str(Path(path) / "a"), str(Path(path) / "b")
            rows.write_text("".join(json.dumps(r) + "\n" for r in samples()))
            self.assertEqual(main(["report", str(rows), "--out", a]), 0)
            self.assertEqual(main(["report", str(rows), "--out", a]), 2)
            self.assertEqual(main(["compare", a, a]), 0)
            Path(b).write_text(json.dumps(summarize(samples(tpot_ms=6))))
            self.assertEqual(main(["compare", a, b]), 1)
            Path(b).write_text(json.dumps(summarize(samples(seed=4))))
            self.assertEqual(main(["compare", a, b]), 2)
