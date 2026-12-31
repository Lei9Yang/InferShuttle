"""No live service or optional dependencies are needed for the public maintenance table."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.results import (
    DOCS,
    _maintenance_example,
    _maintenance_results,
    main,
    maintenance,
    maintenance_by_pool,
    rows,
)

CSV = Path("platform/evidence/maintenance.csv")


class MaintenanceResults(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / CSV).parent.mkdir(parents=True)
        self.data = rows(DOCS / CSV)

    def replay(self, data, calculate=maintenance):
        with (self.base / CSV).open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=self.data[0].keys())
            out.writeheader()
            out.writerows(data)
        return calculate(self.base)

    def test_published_breakpoint_and_negative_control(self):
        highest, worst, results = maintenance()
        self.assertEqual(highest, 12)
        self.assertAlmostEqual(worst, 11.4018, places=4)
        for scope, rate, phase, met in (
            ("fleet", 16, "without-a", 254),
            ("fleet", 24, "without-a", 181),
            ("fleet", 24, "without-b", 285),
            ("single", 24, "without-a", 66),
        ):
            self.assertEqual(sum(x[0] for x in results[scope, rate, phase]), met)

    def test_live_precheck_publication_uses_its_own_three_rate_matrix(self):
        (highest, worst, windows), limits, matrix = _maintenance_results(DOCS, precheck=True)
        self.assertEqual((len(matrix), highest), (27, 12))
        self.assertAlmostEqual(worst, 11.41147, places=4)
        self.assertEqual({key[0] for key in matrix}, {"fleet"})
        self.assertEqual({key[1] for key in matrix}, {"8", "12", "16"})
        self.assertEqual(limits["a"]["highest_verified_rate"], 12)
        self.assertEqual(limits["b"]["highest_verified_rate"], 16)
        self.assertEqual(sorted(v[0] for v in windows["fleet", 16, "without-a"]), [84, 85, 85])
        self.assertEqual(sum(v[0] for v in windows["fleet", 16, "without-b"]), 288)
        self.assertEqual(sum(int(r["rejected"]) for r in matrix.values()), 34)
        self.assertEqual(sum(int(r["met"]) for r in matrix.values()), 2558)
        # The same aggregate miss count occurs in the older experiment.
        # Check the local group and time to prevent accidentally copying its rows.
        self.assertEqual(limits["a"]["failures"][0]["met"], 8)
        self.assertAlmostEqual(min(v[1] for v in windows["fleet", 16, "without-a"]), 13.10875, 4)
        readme = (DOCS.parent / "README.md").read_text()
        for phase, label in (
            ("healthy", "A 和 B"),
            ("without-a", "仅 B 单卡"),
            ("without-b", "仅 A 双卡"),
        ):
            tested = windows["fleet", 16, phase]
            met = sum(n for n, _ in tested)
            low = min(rate for _, rate in tested)
            rejected = sum(
                int(matrix["fleet", "16", str(seed), phase]["rejected"]) for seed in (1, 2, 3)
            )
            self.assertIn(f"| {label} | {met}/288 | {rejected} | {low:.2f}/s |", readme)

    def test_invalid_evidence(self):
        for data in (
            self.data[1:],
            self.data + self.data[:1],
            *(
                [dict(self.data[0], **changes), *self.data[1:]]
                for changes in (
                    {"ok": 95},
                    {"g1_long_met": 12},
                    {"duration_ms": "nan"},
                    {"tpot_p95_ms": "inf"},
                    {"g0_long_n": 12, "g1_long_n": 12},
                )
            ),
        ):
            with self.assertRaises(ValueError):
                self.replay(data)

    def test_one_small_stratum_stops_the_contiguous_sequence(self):
        # 95/96 overall would pass, but 10/11 long requests at one entrance would not.
        failed = dict(self.data[0], met=95, g0_long_met=10)
        highest, _, _ = self.replay([failed, *self.data[1:]])
        self.assertIsNone(highest)

    def test_named_maintenance_keeps_each_first_failure_and_ignores_single_control(self):
        plans = maintenance_by_pool()
        self.assertEqual(plans, self.replay(self.data[::-1], maintenance_by_pool))
        a, b = plans["a"], plans["b"]
        self.assertEqual((a["highest_verified_rate"], a["first_failed_rate"]), (12, 16))
        self.assertEqual(len(a["failures"]), 12)
        self.assertEqual(
            a["failures"][0],
            dict(phase="without-a", seed=3, gateway="g0", workload="long", met=7, attempts=10),
        )
        self.assertEqual({f["seed"] for f in a["failures"]}, {1, 2, 3})
        self.assertEqual(b, dict(highest_verified_rate=24, first_failed_rate=None, failures=[]))

    def test_missing_late_withdrawal_or_missing_group_invalidates_the_table(self):
        # Do not return a partial result when the first pool has already failed a lower rate.
        last = next(
            r
            for r in self.data
            if r["scope"] == "fleet"
            and r["offered_rps"] == "24"
            and r["phase"] == "without-b"
            and r["seed"] == "3"
        )
        for replacement in ([], [dict(last, g1_long_met="")], [last, last]):
            edited = [r for r in self.data if r is not last] + replacement
            with self.assertRaises(ValueError):
                self.replay(edited, maintenance_by_pool)
        with (self.base / CSV).open("w", newline="") as stream:
            fields = [f for f in self.data[0] if f != "g0_short_met"]
            out = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            out.writeheader()
            out.writerows(self.data)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            maintenance_by_pool(self.base)

    def test_one_failed_intersection_stops_only_the_named_pool_without_skipping(self):
        # A single miss still leaves 95/96 overall. Higher rates cannot repair this stratum.
        for r in self.data:
            if (r["scope"], r["offered_rps"], r["seed"], r["phase"]) == (
                "fleet",
                "12",
                "1",
                "without-b",
            ):
                r.update(met=95, g0_long_met=10)
        plans = self.replay(self.data, maintenance_by_pool)
        self.assertEqual(plans["a"]["highest_verified_rate"], 12)
        self.assertEqual(plans["b"]["highest_verified_rate"], 8)
        self.assertEqual(plans["b"]["first_failed_rate"], 12)
        self.assertEqual(
            plans["b"]["failures"],
            [dict(phase="without-b", seed=1, gateway="g0", workload="long", met=10, attempts=11)],
        )
        self.assertEqual(maintenance(self.base)[0], 8)

    def test_healthy_failure_stops_both_pools_at_the_same_rate(self):
        for rate, expected in ((8, None), (12, 8)):
            with self.subTest(rate=rate):
                data = [
                    dict(r, met=95, g1_long_met=13)
                    if (r["scope"], r["offered_rps"], r["seed"], r["phase"])
                    == ("fleet", str(rate), "3", "healthy")
                    else r
                    for r in self.data
                ]
                plans = self.replay(data, maintenance_by_pool)
                for plan in plans.values():
                    self.assertEqual(plan["highest_verified_rate"], expected)
                    self.assertEqual(plan["first_failed_rate"], rate)
                    self.assertEqual(plan["failures"][0]["phase"], "healthy")
                    self.assertEqual(plan["failures"][0]["gateway"], "g1")
                self.assertEqual(maintenance(self.base)[0], expected)

    def test_public_output_separates_the_two_deployments_and_retains_worst_case(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main()
        lines = output.getvalue().splitlines()
        normalized = [" ".join(line.split()) for line in lines]
        self.assertIn("双网关合计 16 请求/秒", output.getvalue())
        self.assertIn("每轮、每入口的长短请求各需 ≥95%", output.getvalue())
        self.assertIn("最低单轮达标吞吐（含收尾）", output.getvalue())
        self.assertIn("撤 A，剩 B 254/288 34 13.11 请求/秒", normalized)
        self.assertIn("撤 B，剩 A 288/288 0 14.85 请求/秒", normalized)
        self.assertIn("健康 A + B 288/288 0 14.85 请求/秒", normalized)
        self.assertIn("撤 A，剩 B 254/288 34 12.75 请求/秒", normalized)
        self.assertIn("撤 B，剩 A 288/288 0 14.90 请求/秒", normalized)
        self.assertIn("最差撤池达标吞吐 11.40 请求/秒", lines[-2])
        self.assertIn("维护 A 12 请求/秒", lines[-1])
        self.assertIn("首个失约档 16", lines[-1])
        self.assertIn("种子 3 g0 长请求 7/10", lines[-1])
        self.assertIn("维护 B 24 请求/秒（已测各档均通过）", lines[-1])

    def test_late_completion_is_not_a_rejection_and_tail_time_counts(self):
        for r in self.data:
            if (r["scope"], r["offered_rps"], r["seed"], r["phase"]) == (
                "fleet",
                "16",
                "3",
                "without-b",
            ):
                # 96 completed, one late. This is also the slowest trial of the three.
                r.update(met=95, g1_long_met=13, duration_ms=10_000)
        (_, _, windows), _, matrix = self.replay(self.data[::-1], _maintenance_results)
        output = io.StringIO()
        with redirect_stdout(output):
            _maintenance_example(matrix, windows)
        normalized = [" ".join(line.split()) for line in output.getvalue().splitlines()]
        self.assertIn("撤 B，剩 A 287/288 0 9.50 请求/秒", normalized)
        self.assertIn("撤 A，剩 B 254/288 34 12.75 请求/秒", normalized)
