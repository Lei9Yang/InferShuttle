"""Offline release decisions using the checked-in matched trials and invalid input copies."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from benchmarks.release_gate.gate import REFERENCE, Policy, evaluate

ROOT = REFERENCE.parents[2]


def run_cli(*args):
    process = subprocess.run(
        ["./di", "release-gate", "--json", *args],
        cwd=ROOT,
        env={**os.environ, "DI_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return process.returncode, json.loads(process.stdout)


class HistoricalResults(unittest.TestCase):
    def test_cli_preserves_tradeoffs(self):
        code, report = run_cli()
        self.assertEqual((code, report["status"]), (1, "block"))
        medium, high, quiet, waves = report["cases"]
        self.assertEqual(medium["metrics"]["rounds"], 4)
        self.assertEqual(medium["metrics"]["control_slo"], 69)
        self.assertEqual(medium["metrics"]["candidate_slo"], 88)
        self.assertAlmostEqual(medium["metrics"]["goodput"]["change_pct"], 45.8024, places=4)
        self.assertEqual(medium["blockers"], ["median ttft_p95_ms exceeds 500 ms"])
        self.assertAlmostEqual(high["metrics"]["goodput"]["change_pct"], -15.7715, places=4)
        self.assertEqual(high["metrics"]["goodput"]["wins"], 1)
        self.assertEqual(high["status"], "block")
        self.assertEqual(quiet["status"], "block")
        self.assertIn("interval crosses", quiet["missing"][0])
        self.assertEqual(waves["status"], "pass")
        self.assertAlmostEqual(waves["metrics"]["ttft_ms"]["change_pct"], -85.61, places=2)
        self.assertAlmostEqual(waves["metrics"]["task_ms"]["change_pct"], -2.71, places=2)
        self.assertEqual(waves["metrics"]["native_computed"], 7960)
        self.assertEqual(waves["metrics"]["agent_computed"], 88)
        self.assertIn("transport not reconciled", report["missing"][0])

    def test_insufficient_rounds_and_pairs_do_not_lower_bar(self):
        code, report = run_cli("--min-rounds", "5", "--min-pairs", "13")
        self.assertEqual((code, report["status"]), (2, "inconclusive"))
        self.assertEqual([r["status"] for r in report["cases"]], ["inconclusive"] * 4)

    def test_absolute_budget_separate_from_original_goodput(self):
        report = evaluate(suite="pd", policy=Policy(ttft_budget_ms=1500))
        medium, high = report["cases"]
        self.assertEqual(medium["status"], "pass")
        self.assertEqual(medium["metrics"]["candidate_slo"], 88)
        self.assertEqual(high["status"], "block")
        self.assertEqual(report["status"], "block")

    def test_unreconciled_profile_blocks_broad_claim(self):
        report = evaluate(
            suite="agent", policy=Policy(max_regression_pct=25, max_task_regression_pct=2)
        )
        self.assertEqual([r["status"] for r in report["cases"]], ["pass", "pass"])
        self.assertEqual(report["status"], "inconclusive")

    def test_invalid_policy(self):
        for opts in (
            dict(min_pairs=0),
            dict(ttft_budget_ms=float("inf")),
            dict(max_regression_pct=float("nan")),
            dict(max_task_regression_pct=-1),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Policy(**opts)


class EvidencePlan(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.plan = Path(work.name) / "campaign.toml"
        self.text = REFERENCE.read_text().replace("../../docs", str(ROOT / "docs"))

    def run_plan(self, suite="pd"):
        self.plan.write_text(self.text)
        return evaluate(self.plan, suite)

    def change_table(self, suite, name, edit, *, update_digest=True):
        spec = tomllib.loads(self.text)[suite]
        source = Path(spec["directory"])
        self.text = self.text.replace(str(source), str(self.plan.parent))
        for file in spec["sha256"]:
            path = self.plan.parent / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((source / file).read_bytes())
        path = self.plan.parent / name
        with path.open() as f:
            rows = list(csv.DictReader(f))
        edit(rows)
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if update_digest:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.text = self.text.replace(spec["sha256"][name], digest)

    def test_real_short_case_can_pass_in_declared_scope(self):
        self.text = self.text[: self.text.index("cases =")] + (
            "cases = [{ input_tokens = 128, max_output = 128, rate = 5.891487 }]\n\n"
            + self.text[self.text.index("[pd.sha256]") :]
        )
        self.plan.write_text(self.text)
        code, report = run_cli("--suite", "pd", "--plan", self.plan)
        self.assertEqual((code, report["status"]), (0, "pass"))
        self.assertEqual(len(report["cases"]), 1)

    def test_real_low_load_1k_output_mismatch_is_blocked(self):
        self.text = self.text.replace("5.507365", "2.915664")
        low = self.run_plan()["cases"][0]
        self.assertEqual(low["status"], "block")
        self.assertIn("round 12", low["blockers"][0])

    def test_duplicate_control_and_context_drift(self):
        initial = self.text
        for old, new in (
            ('candidate = "fused"', 'candidate = "stock"'),
            ('candidate_context = "', 'candidate_context = "new GPU '),
            ('control = "stock"', 'wrong_field = "stock"'),
            ("rounds = [11, 12, 13, 14]", "rounds = [11, 12, 13]"),
        ):
            with self.subTest(new=new):
                self.text = initial.replace(old, new)
                self.assertEqual(self.run_plan()["status"], "inconclusive")

    def test_configuration_mismatch_or_missing_workload_never_passes(self):
        initial = self.text
        for old, new in (
            ("gateway = false", "gateway = true"),
            ("extra_probe = false", "extra_probe = true"),
            ("139776", "8704"),
            ('"waves56"', '"absent"'),
        ):
            with self.subTest(new=new):
                self.text = initial.replace(old, new)
                self.assertEqual(self.run_plan("agent")["cases"][1]["status"], "inconclusive")

    def test_changed_input_digest(self):
        self.change_table(
            "pd", "pool-service-rounds.csv", lambda rows: rows.pop(), update_digest=False
        )
        report = self.run_plan()
        self.assertEqual(report["status"], "inconclusive")
        self.assertIn("changed pool-service-rounds.csv", report["missing"][0])

    def test_corrupt_pairing_or_missing_measurements(self):
        original = self.text
        for edit in (
            lambda rows: rows.pop(),
            lambda rows: rows.append(rows[0]),
            lambda rows: rows[0].update(goodput_pct="nan"),
            lambda rows: rows[0].update(ttft_p95_ms_pct="0"),
            lambda rows: rows[0].update(pairs="39"),
        ):
            with self.subTest(edit=edit):
                self.text = original

                def alter(rows, edit=edit):
                    selected = [
                        r
                        for r in rows
                        if r["rate"] == "5.507365"
                        and r["arm"] == "fused"
                        and r["control"] == "stock"
                    ]
                    edit(selected)
                    rows[:] = selected

                self.change_table("pd", "pool-paired-rounds.csv", alter)
                self.assertEqual(self.run_plan()["cases"][0]["status"], "inconclusive")

    def test_unverified_delivery_does_not_pass(self):
        def alter(rows):
            row = next(r for r in rows if r["case"] == "waves56" and r["arm"] == "agent")
            row["verified_lease"] = "0"

        self.change_table("agent", "headroom/summary.csv", alter)
        report = self.run_plan("agent")
        self.assertEqual(report["status"], "inconclusive")
        self.assertIn("verified_supplement", report["missing"][0])

    def test_missing_plan_is_machine_readable(self):
        code, report = run_cli("--plan", self.plan)
        self.assertEqual((code, report["status"]), (2, "inconclusive"))
        self.assertTrue(report["missing"])
