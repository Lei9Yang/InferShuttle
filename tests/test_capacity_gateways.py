"""Shared schedule, receipt verification and per-gateway regression checks."""

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path

from benchmarks.capacity import compare, gateway_fingerprint, run_window, summarize
from benchmarks.capacity.cli import main
from benchmarks.capacity.gateways import INSTANCE_HEADER, endpoints, gateway_layout
from benchmarks.capacity.probe import TEMPLATE_ID, workload_order
from tests.test_capacity import samples

if find_spec("httpx"):
    import httpx


def fleet(count=80, gateways=2, name="test", topology="pair"):
    rows = samples(name, count=count, status=200)
    labels = gateway_layout(gateways, topology)
    for i, kind in enumerate(workload_order("mixed", count, 3)):
        rows[i].update(
            **labels,
            gateway_index=i % gateways,
            gateway_fingerprint=gateway_fingerprint(f"{i % gateways:032x}"),
            workload=kind,
            input_size=64 if kind == "long" else 8,
            prompt_tokens=90 if kind == "long" else 20,
        )
    return rows


class GatewayAccounting(unittest.TestCase):
    def test_receipts_must_not_disappear_or_rotate_inside_a_capacity_group(self):
        old = samples("old", status=200)
        current = samples("current", status=200, gateway_fingerprint="a" * 24)
        for rows in (old, current):
            self.assertTrue(summarize(rows)["windows"][0]["qualified"])
        for rows in (old, samples("new", status=200, gateway_fingerprint="b" * 24)):
            report = summarize(rows + current)
            self.assertEqual(report["capacity"][0]["status"], "unverified")
            for window in report["windows"]:
                self.assertIn("different_gateway_receipts", window["reasons"])
        current[0].pop("gateway_fingerprint")
        self.assertIn("gateway_unverified", summarize(current)["windows"][0]["reasons"])
        # Both windows have complete receipts, but g1 was restarted between rates.
        second = fleet(name="changed")
        for r in second:
            if r["gateway_index"] == 1:
                r["gateway_fingerprint"] = "b" * 24
        report = summarize(fleet() + second)
        self.assertTrue(all(w["gateway_verified"] for w in report["windows"]))
        self.assertEqual(report["capacity"][0]["status"], "unverified")

    def test_compare_rechecks_merged_single_gateway_summaries(self):
        first = summarize(samples("a", status=200, gateway_fingerprint="a" * 24))
        second = summarize(samples("b", rate=20, status=200, gateway_fingerprint="b" * 24))
        first["windows"].extend(second["windows"])
        with self.assertRaisesRegex(ValueError, "gateway identities changed"):
            compare(first, first)

        first["windows"].pop()
        first["windows"][0]["by_gateway"]["g0"]["receipt_observed"] -= 1
        with self.assertRaisesRegex(ValueError, "unconfirmed gateway response"):
            compare(first, first)

    def test_mixed_evidence_requires_length_order_only_for_distinct_inference_classes(self):
        def reasons(rows):
            return summarize(rows)["windows"][0]["reasons"]

        rows = samples(source="inference", template_id=TEMPLATE_ID, status=200, prompt_tokens=20)
        self.assertIn("collapsed_mixed_inputs", reasons(rows))
        for r in rows:
            r["input_size"] = 12 if r["workload"] == "long" else 8
        self.assertFalse(reasons(rows))
        for opts in (
            dict(source="simulation", template_id=TEMPLATE_ID),
            dict(source="inference", template_id="custom"),
        ):
            self.assertFalse(reasons(samples(prompt_tokens=20, status=200, **opts)))
        for r in rows:
            if r["workload"] == "long":
                r.update(input_size=512, status=503, outcome="rejected", prompt_tokens=None)
        self.assertIn("workload_attainment", reasons(rows))
        self.assertNotIn("collapsed_mixed_inputs", reasons(rows))

        # The two other gateways preserve the global median. One entrance sees
        # both inputs truncated to the same length.
        rows = fleet(count=240, gateways=3)
        for r in rows:
            r.update(source="inference", template_id=TEMPLATE_ID)
            if r["gateway_index"] == 1:
                r["prompt_tokens"] = 20
        self.assertIn("collapsed_mixed_inputs", reasons(rows))

    def test_original_single_endpoint_report_still_compares_with_its_reduction(self):
        current = summarize(samples(prefix_mode="unique", prefix_id="123456789012345678"))
        original = copy.deepcopy(current)
        for key in (*gateway_layout(1), "gateway_verified", "by_gateway"):
            original["windows"][0].pop(key)
        self.assertEqual(compare(original, current)["status"], "pass")

    def test_round_robin_is_global_and_each_group_uses_the_same_clock(self):
        rows = fleet(count=41)
        rows[-1]["end_ms"] += 300
        rows[1].update(status=429, outcome="rejected")
        window = summarize(rows)["windows"][0]
        groups = window["by_gateway"]
        self.assertTrue(window["gateway_verified"])
        self.assertEqual((groups["g0"]["attempts"], groups["g1"]["attempts"]), (21, 20))
        self.assertEqual(groups["g1"]["counts"]["rejected"], 1)
        self.assertEqual(groups["g1"]["receipt_observed"], 20)
        self.assertAlmostEqual(
            sum(g["goodput_rps"] for g in groups.values()), window["goodput_rps"]
        )
        self.assertAlmostEqual(groups["g0"]["sent_rps"], 21 / 4.361)
        for kind, totals in window["by_workload"].items():
            self.assertEqual(
                sum(g["by_workload"][kind]["met"] for g in groups.values()), totals["met"]
            )

    def test_bad_layout_wrong_order_or_missing_attempts_fail_closed(self):
        for key, value in (
            ("gateway_count", 3),
            ("gateway_index", 1),
            ("gateway_index", False),
            ("gateway_policy", "random"),
            ("gateway_scope", "single"),
            ("topology_id", None),
            ("gateway_fingerprint", "not-a-receipt"),
        ):
            rows = fleet()
            rows[0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            summarize(fleet()[:-1])
        for n in (0, 33, True):
            with self.assertRaises(ValueError):
                gateway_layout(n, "invalid")

    def test_unknown_aliasing_drift_and_missing_receipts_are_not_capacity(self):
        for mode in ("duplicate", "changed", "unavailable"):
            rows = fleet()
            if mode == "duplicate":
                for r in rows:
                    r["gateway_fingerprint"] = rows[0]["gateway_fingerprint"]
            elif mode == "changed":
                rows[-1]["gateway_fingerprint"] = gateway_fingerprint("f" * 32)
            else:
                rows[-1].update(gateway_fingerprint=None, status=None, outcome="timeout")
            report = summarize(rows)
            window = report["windows"][0]
            self.assertEqual(window["attempts"], 80)
            self.assertFalse(window["gateway_verified"])
            self.assertIn("gateway_unverified", window["reasons"])
            self.assertIsNone(report["capacity"][0]["verified_goodput_rps"])
            with self.assertRaises(ValueError):
                compare(report, report)

    def test_per_gateway_class_failure_can_hide_in_global_average(self):
        rows = fleet()
        baseline = summarize(rows)
        row = next(r for r in rows if r["gateway_index"] == 0 and r["workload"] == "long")
        row["ttft_ms"] = 40
        comparison = compare(baseline, summarize(rows))
        self.assertEqual(comparison["status"], "regression")
        metrics = comparison["windows"][0]["metrics"]
        self.assertFalse(metrics["workload/long"]["ttft_ms_p95"]["regression"])
        self.assertTrue(metrics["gateway/g0/workload/long"]["ttft_ms_p95"]["regression"])
        row.update(status=503, outcome="rejected")
        self.assertEqual(
            summarize(rows)["windows"][0]["reasons"], ["gateway_workload_attainment"]
        )

    def test_incomplete_class_or_incompatible_topology_cannot_pass(self):
        a = fleet()
        sparse = fleet()
        for r in sparse[::2]:
            r["workload"] = "short"
        self.assertIn("gateway_workload_coverage", summarize(sparse)["windows"][0]["reasons"])
        other = fleet(name="b", topology="other")
        third = fleet(name="c", gateways=3)
        single = samples("d", count=80)
        self.assertEqual(len(summarize(a + other + third + single)["capacity"]), 4)
        for group in (other, third, single):
            with self.assertRaises(ValueError):
                compare(summarize(a), summarize(group))

    def test_compare_rechecks_receipts_and_partitions(self):
        report = summarize(fleet())
        self.assertEqual(compare(report, report)["status"], "pass")
        for key, value in (
            ("attempts", 41),
            ("receipt_observed", 39),
            ("distinct_instances", 2),
            ("gateway_fingerprint", gateway_fingerprint("0" * 32)),
        ):
            changed = copy.deepcopy(report)
            changed["windows"][0]["by_gateway"]["g1"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare(report, changed)


@unittest.skipUnless(find_spec("httpx"), "requires platform HTTP client")
class GatewayProbe(unittest.IsolatedAsyncioTestCase):
    async def test_one_route_per_attempt_without_redirect_or_credential_leakage(self):
        a, b = "https://edge-a.invalid/v1", "https://edge-b.invalid/v1"
        requests = []

        def handler(request):
            requests.append((request.url.host, request.headers["Authorization"]))
            if request.url.host == "edge-a.invalid":
                return httpx.Response(307, headers={"location": b, INSTANCE_HEADER: "a" * 32})
            return httpx.Response(429, headers={INSTANCE_HEADER: "b" * 32})

        def client(url, key):
            return httpx.AsyncClient(
                base_url=url,
                headers={"Authorization": key},
                transport=httpx.MockTransport(handler),
                trust_env=False,
                follow_redirects=True,
            )

        async with client(a, "private-a") as first, client(b, "private-b") as second:
            args = dict(
                model="test",
                pool="all",
                hardware="sim",
                config_id="dev",
                phase="healthy",
                window="test",
                requests=9,
                rate=500,
                profile="short",
                topology_id="demo-pair",
            )
            rows = await run_window(gateways=[(first, a), (second, b)], **args)
            self.assertEqual(
                requests,
                [("edge-a.invalid", "private-a"), ("edge-b.invalid", "private-b")] * 4
                + [("edge-a.invalid", "private-a")],
            )
            self.assertEqual([r["planned_ms"] for r in rows], list(range(0, 18, 2)))
            self.assertEqual([r["gateway_index"] for r in rows], [i % 2 for i in range(9)])
            for secret in ("private-", "edge-a.invalid", "a" * 32):
                self.assertNotIn(secret, json.dumps(rows))
            for bad in (
                [(first, a), (second, a)],
                [(first, b), (second, a)],
                [(first, a), (first, b)],
            ):
                with self.assertRaises(ValueError):
                    await run_window(gateways=bad, **args)
            self.assertEqual(len(requests), 9)

    def test_reject_duplicate_and_unsafe_origins_before_dispatch(self):
        safe = "https://example.invalid/v1"
        for url in (
            "https://EXAMPLE.invalid:443/v1/",
            "https://example.invalid./v1",
            "http://private.invalid/v1",
            "https://user:secret@else.invalid/v1",
            "https://else.invalid/a/../v1",
            "https://else.invalid/v1?q=key",
            "https://%65lse.invalid/v1",
            "https://else.invalid:99999/v1",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                endpoints([safe, url])
        urls = ["http://127.0.0.1:8000/v1", "http://[::1]:8001/v1"]
        self.assertEqual(len(endpoints(urls)), 2)
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            out = Path(tmp) / "results"
            code = main(
                [
                    "run",
                    "--base-url",
                    urls[0],
                    "--base-url",
                    urls[1],
                    "--model",
                    "test",
                    "--pool",
                    "all",
                    "--hardware",
                    "test",
                    "--config-id",
                    "a",
                    "--rates",
                    "2",
                    "--topology-id",
                    "pair",
                    "--out",
                    str(out),
                    "--key-env",
                    "ONE_KEY",
                ]
            )
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


@unittest.skipUnless(
    os.getenv("DI_LIVE") == "1" and find_spec("httpx") and find_spec("uvicorn"),
    "two local gateway subprocesses with DI_LIVE=1",
)
class FleetCLI(unittest.TestCase):
    def test_two_real_gateway_processes_get_one_plan(self):
        from benchmarks.drill.backend import LocalBackend
        from benchmarks.drill.harness import LocalGateway

        with (
            tempfile.TemporaryDirectory() as tmp,
            LocalBackend("a", slots=4) as a,
            LocalBackend("b", slots=4) as b,
            LocalGateway([a]) as first,
            LocalGateway([b]) as second,
        ):
            out = Path(tmp) / "results"
            args = [
                "./di",
                "capacity",
                "run",
                "--base-url",
                first.base_url,
                "--base-url",
                second.base_url,
                "--key-env",
                "TEST_CAP_A",
                "--key-env",
                "TEST_CAP_B",
                "--topology-id",
                "test-pair",
                "--model",
                "chat",
                "--pool",
                "all",
                "--hardware",
                "cpu",
                "--source",
                "simulation",
                "--config-id",
                "demo",
                "--rates",
                "25",
                "--requests",
                "33",
                "--max-tokens",
                "4",
                "--max-lag-ms",
                "500",
                "--ttft-ms",
                "1000",
                "--tpot-ms",
                "1000",
                "--out",
                str(out),
            ]
            result = subprocess.run(
                args,
                text=True,
                capture_output=True,
                timeout=30,
                env=dict(
                    os.environ,
                    DI_PYTHON=sys.executable,
                    TEST_CAP_A=first.api_key,
                    TEST_CAP_B=second.api_key,
                ),
                cwd=Path(__file__).resolve().parents[1],
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            log = (out / "samples.jsonl").read_text()
            rows = [json.loads(line) for line in log.splitlines()]
            report = json.loads((out / "report.json").read_text())
            self.assertEqual((len(rows), a.requests, b.requests), (33, 17, 16))
            self.assertEqual(report, summarize(rows, **report["policy"]))
            window = report["windows"][0]
            self.assertTrue(window["qualified"], window["reasons"])
            self.assertTrue(window["gateway_verified"])
            self.assertEqual(window["met"], 33)
            self.assertLessEqual(window["goodput_rps"], 25)
            for i, gateway in enumerate((first, second)):
                tag = gateway.status()["instance_id"]
                self.assertEqual(
                    window["by_gateway"][f"g{i}"]["gateway_fingerprint"], gateway_fingerprint(tag)
                )
                for private in (tag, gateway.base_url, gateway.api_key, gateway.admin_key):
                    self.assertNotIn(
                        private, log + json.dumps(report) + result.stdout + result.stderr
                    )
