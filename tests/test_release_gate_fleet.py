"""Synthetic scope and consistency checks. No traffic generation or inference claims."""

import unittest

from benchmarks.capacity.gateways import gateway_layout
from benchmarks.resilience import analyze_fleet
from tests.test_release_gate_preflight import PLAN, ReleaseFixture
from tests.test_resilience_fleet import fleet_bundle


class FleetPreflight(ReleaseFixture, unittest.TestCase):
    requests = 120

    def setUp(self):
        super().setUp()
        self.plan += 'gateway_scope = "fleet"\ngateway_count = 2\ntopology_id = "chat-pair"\n'
        self.single = self.bundle
        rows = [r.copy() for r in self.single["rows"]]
        layout = gateway_layout(2, "chat-pair")
        for source in (*self.sides.values(), rows):
            for row in source:
                idx = row["seq"] % 2
                receipt = idx + (1 if row["config_id"] == "test-before" else 3)
                row.update(**layout, gateway_index=idx, gateway_fingerprint=f"{receipt:024x}")
        self.bundle = fleet_bundle(rows, self.single["pools"], self.single["policy"])

    def test_explicit_plan_recomputes_all_gateway_and_class_counts_via_di(self):
        self.save()
        report = self.cli(0)
        receipts = report["gateway_instances"]
        self.assertNotEqual(receipts["baseline"], receipts["candidate"])
        self.assertEqual(receipts["candidate"], receipts["resilience"])
        self.assertEqual(report["checks"][1]["metrics"]["topology_id"], "chat-pair")
        for check in report["checks"]:
            for window in check["metrics"]["windows"]:
                self.assertEqual(window["attempts"], self.requests)
                for g in window["by_gateway"].values():
                    self.assertEqual(g["attempts"], self.requests // 2)
                    self.assertEqual(set(g["by_workload"]), {"short", "long"})

    def test_cannot_infer_fleet_from_evidence_or_accept_partial_scope(self):
        fleet_plan = self.plan
        for plan in (
            PLAN + "[workload]\nrequests = 120\n",
            fleet_plan.replace('gateway_scope = "fleet"', ""),
            fleet_plan.replace('topology_id = "chat-pair"', ""),
            fleet_plan.replace("gateway_count = 2", "gateway_count = 1"),
            fleet_plan.replace("gateway_count = 2", "gateway_count = 3"),
            fleet_plan.replace("chat-pair", "different-pair"),
        ):
            with self.subTest(plan=plan):
                self.plan = plan
                self.check("inconclusive")

    def test_fleet_plan_rejects_single_run_and_single_withdrawal(self):
        self.bundle = self.single
        for row in self.sides["baseline"]:
            for key in (
                "gateway_scope",
                "gateway_policy",
                "gateway_count",
                "gateway_index",
                "gateway_fingerprint",
                "topology_id",
            ):
                row.pop(key)
        report = self.check("inconclusive")
        self.assertEqual([c["status"] for c in report["checks"]], ["inconclusive"] * 2)

    def test_missing_duplicate_or_drifting_process_receipt_cannot_be_averaged_out(self):
        rows = self.sides["candidate"]
        original = [r.copy() for r in rows]
        for mutate in ("missing", "duplicate", "change", "assignment", "topology"):
            with self.subTest(mutate=mutate):
                rows[:] = [r.copy() for r in original]
                if mutate == "missing":
                    rows[1].pop("gateway_fingerprint")
                elif mutate == "duplicate":
                    for r in rows:
                        r["gateway_fingerprint"] = rows[0]["gateway_fingerprint"]
                elif mutate == "change":
                    for r in rows[self.requests :]:
                        if r["gateway_index"] == 1:
                            r["gateway_fingerprint"] = "f" * 24
                elif mutate == "assignment":
                    rows[0]["gateway_index"] = 1
                else:
                    for r in rows:
                        r["topology_id"] = "other"
                self.assertEqual(
                    self.check("inconclusive")["checks"][0]["status"], "inconclusive"
                )

    def test_valid_but_different_processes_between_capacity_and_maintenance(self):
        rows = self.bundle["rows"]
        for r in rows:
            if r["gateway_index"] == 0:
                r["gateway_fingerprint"] = "f" * 24
        self.bundle = fleet_bundle(rows, self.bundle["pools"], self.bundle["policy"])
        self.assertEqual(analyze_fleet(self.bundle)["inference_gate"], "pass")
        result = self.check("inconclusive")["checks"][1]
        self.assertIn("same gateway instances", " ".join(result["missing"]))

    def test_missing_control_evidence_and_wrong_manifest_are_inconclusive(self):
        self.bundle["manifest"]["b"]["model"] = "different"
        self.check("inconclusive")
        self.bundle["manifest"]["b"]["model"] = "test-chat"
        self.bundle["stages"][1]["restore"].pop("g0")
        self.check("inconclusive")

    def test_one_gateway_one_class_is_decisive_even_with_good_global_scores(self):
        row = next(
            r
            for r in self.bundle["rows"]
            if r["phase"] == "without-a" and r["gateway_index"] == 1 and r["workload"] == "long"
        )
        row.update(status=503, outcome="rejected")
        result = self.check("block")["checks"][1]
        window = result["metrics"]["windows"][1]
        self.assertGreater(window["by_workload"]["long"]["attainment"], 0.95)
        self.assertGreater(window["by_gateway"]["g1"]["attainment"], 0.95)
        self.assertIn("g1/long: rejection_rate exceeded", " ".join(result["blockers"]))

    def test_total_samples_do_not_replace_per_gateway_class_minimum(self):
        self.plan += "[policy]\nmin_per_workload = 15\n"
        self.bundle["policy"]["min_per_workload"] = 15
        report = self.check("inconclusive")
        self.assertIn("undersampled", " ".join(report["checks"][0]["missing"]))

    def test_relative_regression_can_affect_just_one_gateway_and_class(self):
        row = next(
            r
            for r in self.sides["candidate"]
            if r["seed"] == 1 and r["gateway_index"] == 1 and r["workload"] == "long"
        )
        # 1 of 13 exceeds the relative limit; 1 of 30 and 1 of 60 do not affect P95.
        row["ttft_ms"] = 99
        check = self.check("block")["checks"][0]
        self.assertTrue(check["metrics"]["windows"][0]["qualified"])
        self.assertEqual(len(check["blockers"]), 1)
        self.assertIn("gateway/g1/workload/long", check["blockers"][0])
