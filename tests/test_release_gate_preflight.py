"""Synthetic validator fixtures in temporary directories only. Never use as release evidence."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.capacity.probe import TEMPLATE_ID, workload_order
from benchmarks.capacity.report import prefix_id_for_seed
from benchmarks.release_gate.gate import REFERENCE
from benchmarks.release_gate.preflight import preflight
from benchmarks.resilience.report import DEFAULTS, SCHEMA

ROOT = REFERENCE.parents[2]
PLAN = """schema = 1
baseline = "test-before"
candidate = "test-after"
model = "test-chat"
hardware = "unit-test"
pools = ["a", "b"]
changes = ["gateway"]
rates = [2, 2]
withdrawal_rate = 1
"""


def fixture_rows(config, window, seed=1, phase="healthy", rate=2, requests=40):
    # Exercise the accepted wire format. These rows have no backing model or deployment.
    rows = []
    serial = {"healthy": 10, "without-a": 11, "without-b": 12}.get(window)
    if serial is None:
        serial = seed + (0 if config == "test-before" else 2)
    for seq, kind in enumerate(workload_order("mixed", requests, seed)):
        at = seq * 1000 / rate
        rows.append(
            dict(
                schema_version=1,
                source="inference",
                prefix_mode="unique",
                prefix_id=str(10**17 + serial),
                template_id=TEMPLATE_ID,
                planned_count=requests,
                seed=seed,
                phase=phase,
                window=window,
                rate=rate,
                model="test-chat",
                pool="all",
                hardware="unit-test",
                config_id=config,
                profile="mixed",
                workload=kind,
                seq=seq,
                status=200,
                outcome="ok",
                input_size=16 if kind == "short" else 512,
                max_tokens=64,
                timeout_s=30,
                max_inflight=32,
                planned_ms=at,
                sent_ms=at + 1,
                prompt_tokens=22 if kind == "short" else 523,
                completion_tokens=4,
                ttft_ms=81 if config == "test-before" else 80,
                tpot_ms=4,
                end_ms=at + 125,
            )
        )
    return rows


class ReleaseFixture:
    requests = 40

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "release.toml"
        self.plan = PLAN
        self.sides = {}
        for folder, config in (("baseline", "test-before"), ("candidate", "test-after")):
            (self.root / folder).mkdir()
            run_id = "a" * 12 if folder == "baseline" else "b" * 12
            self.sides[folder] = [
                r
                for seed in (1, 2)
                for r in fixture_rows(
                    config, f"{run_id}-{seed - 1}", seed, requests=self.requests
                )
            ]
        phases = ("healthy", "without-a", "without-b")
        self.bundle = dict(
            schema=SCHEMA,
            source="inference",
            shared_pools=False,
            pools=["a", "b"],
            policy=dict(DEFAULTS),
            rows=[
                r
                for p in phases
                for r in fixture_rows("test-after", p, phase=p, rate=1, requests=self.requests)
            ],
            stages=[dict(phase="healthy", complete=True, serving_slots={"a": 2, "b": 3})]
            + [
                dict(
                    phase=p,
                    complete=True,
                    restored=True,
                    drain_ms=2,
                    restore_ms=3,
                    serving_slots={"b": 3} if p == "without-a" else {"a": 2},
                )
                for p in phases[1:]
            ],
        )

    def save(self):
        self.path.write_text(self.plan)
        for folder, rows in self.sides.items():
            (self.root / folder / "samples.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
        (self.root / "resilience.json").write_text(json.dumps(self.bundle))

    def check(self, expected):
        self.save()
        report = preflight(self.path, "test-after")
        self.assertEqual(
            report["status"], expected, [(r["blockers"], r["missing"]) for r in report["checks"]]
        )
        return report

    def cli(self, expected):
        result = subprocess.run(
            [
                "./di",
                "release-gate",
                "preflight",
                "--candidate",
                "test-after",
                "--plan",
                self.path,
                "--json",
            ],
            cwd=ROOT,
            env={**os.environ, "DI_PYTHON": sys.executable},
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return json.loads(result.stdout)


class Preflight(ReleaseFixture, unittest.TestCase):
    def test_offline_replay_runs_without_site_packages(self):
        self.save()
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-E",
                "-S",
                "-m",
                "benchmarks.release_gate.cli",
                "preflight",
                "--candidate",
                "test-after",
                "--plan",
                self.path,
                "--json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "pass")

    def test_complete_contract_via_di_is_read_only(self):
        self.save()
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        report = self.cli(0)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(len(report["checks"][0]["metrics"]["windows"]), 2)
        self.assertEqual(len(report["checks"][1]["metrics"]["windows"]), 3)
        self.assertEqual(report["checks"][1]["metrics"]["n_minus_one"]["goodput_rps"], 1)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_cli_rejects_simulations_missing_files_and_summary_only(self):
        self.bundle["source"] = "simulation"
        self.save()
        self.assertEqual(self.cli(2)["checks"][1]["status"], "inconclusive")
        (self.root / "candidate/samples.jsonl").write_text('{"status":"pass"}\n')
        (self.root / "resilience.json").unlink()
        self.assertEqual([r["status"] for r in self.cli(2)["checks"]], ["inconclusive"] * 2)

    def test_both_arms_missing_slo_still_blocks(self):
        for rows in self.sides.values():
            for row in rows:
                row["ttft_ms"] = 600
                row["end_ms"] += 600
        self.save()
        report = self.cli(1)
        pair = report["checks"][0]["metrics"]["comparison"]["windows"][0]
        self.assertTrue(pair["candidate_slo_failed"])
        self.assertFalse(pair["qualification_lost"])

    def test_only_long_requests_slow_down(self):
        for row in self.sides["candidate"]:
            if row["workload"] == "long":
                row["ttft_ms"] = 95
        check = self.check("block")["checks"][0]
        self.assertIn("workload/long", " ".join(check["blockers"]))

    def test_good_aggregate_does_not_offset_one_bad_withdrawal(self):
        row = next(
            r
            for r in self.bundle["rows"]
            if r["phase"] == "without-b" and r["workload"] == "long"
        )
        row.update(status=503, outcome="rejected")
        check = self.check("block")["checks"][1]
        self.assertEqual(check["metrics"]["windows"][-1]["attainment"], 39 / 40)
        self.assertIn("without-b", " ".join(check["blockers"]))

    def test_drain_time_counts_against_goodput(self):
        self.bundle["rows"][-1]["end_ms"] = 50000
        check = self.check("block")["checks"][1]
        self.assertTrue(check["metrics"]["windows"][-1]["qualified"])
        self.assertIn("insufficient goodput", " ".join(check["blockers"]))

    def test_rejection_and_interruption_budgets_separate_from_attainment(self):
        row = next(r for r in self.sides["candidate"] if r["workload"] == "short")
        for outcome, status in (("rejected", 429), ("interrupted", 200)):
            with self.subTest(outcome=outcome):
                row.update(outcome=outcome, status=status)
                check = self.check("block")["checks"][0]
                self.assertTrue(check["metrics"]["windows"][0]["qualified"])
                self.assertIn("_rate exceeded", " ".join(check["blockers"]))

    def test_capacity_must_match_original_workload_and_specific_build(self):
        rows = self.sides["candidate"]
        first = dict(rows[0])
        for override in (
            dict(model="other"),
            dict(config_id="test-before"),
            dict(hardware="other"),
            dict(source="unspecified"),
            dict(template_id="other"),
            dict(tpot_ms=None),
            dict(input_size=20),
        ):
            with self.subTest(override=override):
                rows[0] = {**first, **override}
                self.check("inconclusive")
        rows[0] = first
        for r in rows:
            r["window"] = r["window"].replace("b" * 12, "a" * 12)
        self.check("inconclusive")

    def test_mixing_two_capacity_runs_for_one_side_is_inconclusive(self):
        for row in self.sides["candidate"][40:]:
            row["window"] = "c" * 12 + "-1"
        self.check("inconclusive")

    def test_unique_cannot_reuse_prefix_in_capacity_or_withdrawal(self):
        for side in (self.sides["candidate"], self.bundle["rows"]):
            for row in side[:40]:
                row["prefix_id"] = self.sides["baseline"][0]["prefix_id"]
        for check in self.check("inconclusive")["checks"]:
            self.assertIn("reused prefix", " ".join(check["missing"]))

    def test_replay_requires_explicit_plan_and_deterministic_prefixes(self):
        for source in (*self.sides.values(), self.bundle["rows"]):
            for row in source:
                row["prefix_mode"] = "replay"
                row["prefix_id"] = prefix_id_for_seed(row["seed"])
        self.check("inconclusive")
        self.plan += '[workload]\nprefix_mode = "replay"\n'
        self.check("pass")
        for row in self.bundle["rows"][:40]:
            row["prefix_id"] = prefix_id_for_seed(2)
        self.check("inconclusive")

    def test_unique_legacy_and_partial_cache_observations(self):
        self.sides["candidate"][0]["cached_tokens"] = 3
        report = self.check("pass")
        self.assertIsNone(report["prefixes"]["baseline"][0]["cached_tokens_total"])
        observed = report["prefixes"]["candidate"][0]
        self.assertEqual(observed["cached_tokens_observed"], 1)
        self.assertEqual(observed["cached_tokens_total"], 3)
        for row in self.sides["candidate"]:
            row.pop("prefix_id")
            row.pop("prefix_mode")
        self.check("inconclusive")

    def test_missing_scope_shared_pools_or_missing_slots_cannot_qualify(self):
        self.bundle.pop("shared_pools")
        self.check("inconclusive")
        self.bundle["shared_pools"] = True
        self.check("inconclusive")
        self.bundle["shared_pools"] = False
        for stage in self.bundle["stages"]:
            stage.pop("serving_slots")
        self.check("inconclusive")

    def test_omitting_same_trial_from_both_runs_is_not_a_comparison(self):
        for key in self.sides:
            self.sides[key] = self.sides[key][:40]
        self.check("inconclusive")

    def test_shorter_successful_outputs_cannot_look_like_higher_capacity(self):
        self.sides["candidate"][3]["completion_tokens"] = 3
        self.bundle["rows"][-1]["prompt_tokens"] += 3
        report = self.check("inconclusive")
        for check in report["checks"]:
            self.assertIn("token counts", " ".join(check["missing"]))

    def test_cross_report_cannot_shorten_all_long_requests_or_both_token_counts(self):
        for row in self.bundle["rows"]:
            if row["workload"] == "long":
                row["prompt_tokens"] = 22
        check = self.check("inconclusive")["checks"][1]
        self.assertIn("token counts", check["missing"][0])
        self.assertEqual(check["metrics"]["token_comparison"]["out_of_tolerance"], 30)
        self.assertEqual(check["metrics"]["token_comparison"]["matched"], 120)
        for row in self.bundle["rows"]:
            row.update(prompt_tokens=2, completion_tokens=2)
        self.assertIn("token counts", self.check("inconclusive")["checks"][1]["missing"][0])

    def test_unique_jitter_is_bounded_by_candidate_not_previous_phase(self):
        self.sides["baseline"][0]["prompt_tokens"] += 2
        for row in self.bundle["rows"]:
            row["prompt_tokens"] += 2
        for result in self.check("pass")["checks"]:
            self.assertEqual(result["metrics"]["token_comparison"]["max_prompt_delta"], 2)
        self.bundle["rows"][-1]["prompt_tokens"] += 1
        self.check("inconclusive")
        self.plan += "[limits]\nmax_prompt_token_delta = 0\n"
        self.assertEqual(self.check("inconclusive")["checks"][0]["status"], "inconclusive")

    def test_prompt_and_completion_tolerances_capped_at_ten_percent(self):
        for rows in (*self.sides.values(), self.bundle["rows"]):
            for row in rows:
                row.update(
                    prompt_tokens=7 if row["workload"] == "short" else 523, completion_tokens=11
                )
        self.plan += "[limits]\nmax_prompt_token_delta = 4\nmax_output_token_delta = 2\n"
        first = next(r for r in self.bundle["rows"] if r["workload"] == "short")
        first["completion_tokens"] = 10
        self.check("pass")
        first["completion_tokens"] = 9
        self.check("inconclusive")
        first.update(prompt_tokens=8, completion_tokens=11)
        self.check("inconclusive")

    def test_mixed_inputs_cannot_all_collapse_in_a_matched_comparison(self):
        for rows in (*self.sides.values(), self.bundle["rows"]):
            for row in rows:
                row["prompt_tokens"] = 22
        for check in self.check("inconclusive")["checks"]:
            self.assertIn("collapsed_mixed_inputs", " ".join(check["missing"]))

    def test_single_process_receipts_are_all_or_none_and_do_not_drift(self):
        self.assertEqual(self.check("pass")["gateway_instances"]["candidate"], {})
        for source in (self.sides["candidate"], self.bundle["rows"]):
            for row in source:
                row["gateway_fingerprint"] = "a" * 24
        report = self.check("pass")
        self.assertEqual(report["gateway_instances"]["resilience"], {"g0": "a" * 24})
        for row in self.bundle["rows"]:
            row["gateway_fingerprint"] = "b" * 24
        self.assertIn(
            "same gateway instances", self.check("inconclusive")["checks"][1]["missing"][0]
        )
        for row in self.bundle["rows"]:
            row.pop("gateway_fingerprint")
        self.check("inconclusive")
        for row in self.sides["candidate"][40:]:
            row["gateway_fingerprint"] = "c" * 24
        self.assertIn(
            "different_gateway_receipts", self.check("inconclusive")["checks"][0]["missing"][0]
        )

    def test_preflight_checks_observed_strategy_for_every_phase_and_attempt(self):
        for item in (self.bundle, *self.bundle["rows"], *self.bundle["stages"]):
            item["effective_strategy"] = "load-aware"
        report = self.check("pass")
        self.assertEqual(report["checks"][1]["metrics"]["effective_strategy"], "load-aware")
        self.bundle["stages"][1]["effective_strategy"] = "baseline"
        for row in self.bundle["rows"]:
            if row["phase"] == "without-a":
                row["effective_strategy"] = "baseline"
        result = self.check("inconclusive")["checks"][1]
        self.assertIn("inconsistent_effective_strategy", " ".join(result["missing"]))

    def test_replayed_inputs_must_match_exactly(self):
        for rows in (*self.sides.values(), self.bundle["rows"]):
            for row in rows:
                row.update(prefix_mode="replay", prefix_id=prefix_id_for_seed(row["seed"]))
        self.plan += '[workload]\nprefix_mode = "replay"\n'
        self.bundle["rows"][0]["prompt_tokens"] += 1
        self.check("inconclusive")

    def test_fully_rejected_withdrawal_is_a_confirmed_block_even_without_usage(self):
        for row in self.bundle["rows"]:
            if row["phase"] == "without-a":
                row.update(outcome="rejected", status=503)
                for key in ("prompt_tokens", "completion_tokens", "ttft_ms", "tpot_ms"):
                    row.pop(key)
        result = self.check("block")["checks"][1]
        self.assertIn("without-a", " ".join(result["blockers"]))
        self.assertEqual(result["metrics"]["windows"][1]["attainment"], 0)
        # Missing baseline cannot turn a measured withdrawal outage into an
        # apparent receipt mismatch.
        (self.root / "baseline/samples.jsonl").unlink()
        report = preflight(self.path, "test-after")
        self.assertEqual([r["status"] for r in report["checks"]], ["inconclusive", "block"])

    def test_no_usable_baseline_does_not_hide_total_candidate_outage(self):
        for rows in self.sides.values():
            for row in rows:
                row.update(outcome="rejected", status=503)
                for key in ("prompt_tokens", "completion_tokens", "ttft_ms", "tpot_ms"):
                    row.pop(key)
        result = self.check("block")["checks"][0]
        self.assertIn("candidate misses SLO", " ".join(result["blockers"]))
        self.assertTrue(result["missing"])

    def test_reject_missing_or_unverified_restore_and_changed_slo(self):
        self.bundle["stages"][1]["restored"] = False
        self.check("inconclusive")
        self.bundle["stages"][1]["restored"] = True
        self.bundle["policy"]["min_attainment"] = 0.85
        self.check("inconclusive")

    def test_untrusted_or_stale_plan(self):
        self.save()
        self.assertEqual(preflight(self.path, "different")["status"], "inconclusive")
        for line in (
            "expires_at = 2001-01-01T00:00:00Z",
            "unknown_gate = false",
            "[limits]\nmin_repeats = 3",
            "[limits]\nmax_prompt_token_delta = -1",
            "[limits]\nmax_output_token_delta = true",
            "[policy]\nmin_attainment = nan",
        ):
            with self.subTest(line=line):
                self.plan = PLAN + line
                self.check("inconclusive")

    def test_operator_changes_require_fresh_bound_reports(self):
        self.plan = PLAN.replace('["gateway"]', '["pd", "agent"]')
        self.check("inconclusive")
        old = REFERENCE.read_text().replace("../../docs", str(ROOT / "docs"))
        operator = self.root / "operators.toml"
        operator.write_text(old)
        report = self.check("inconclusive")
        self.assertIn("not bound", " ".join(report["checks"][2]["missing"]))
        operator.write_text(
            old
            + """
[release]
baseline = "test-before"
candidate = "test-after"
model = "test-chat"
hardware = "unit-test"
source = "inference"
"""
        )
        for check in self.check("inconclusive")["checks"][2:]:
            self.assertIn("historical", " ".join(check["missing"]))
