"""Offline comparability, outcome accounting and conditional recovery."""

import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.capacity.report import prefix_id_for_seed
from benchmarks.resilience import analyze
from benchmarks.resilience.cli import main
from benchmarks.resilience.exercise import Control, ExerciseError, exercise, gateway_origin
from benchmarks.resilience.report import SCHEMA
from infer.platform.access import owner_reference

try:
    import httpx
except ImportError:
    httpx = None


def data():
    rows = []
    for phase in ("healthy", "without-a", "without-b"):
        for i in range(8):
            rows.append(
                dict(
                    window=phase,
                    phase=phase,
                    seq=i,
                    planned_count=8,
                    planned_ms=i * 100,
                    sent_ms=i * 100,
                    end_ms=i * 100 + 30,
                    status=200,
                    outcome="ok",
                    workload="long" if i % 4 == 0 else "short",
                    profile="mixed",
                    input_size=512 if i % 4 == 0 else 16,
                    max_tokens=8,
                    prompt_tokens=17,
                    completion_tokens=3,
                    ttft_ms=10,
                    tpot_ms=5,
                    model="chat",
                    pool="all",
                    config_id="v1",
                    hardware="cpu",
                    rate=10,
                    timeout_s=30,
                    max_inflight=8,
                    seed=1,
                )
            )
    return dict(
        schema=SCHEMA,
        pools=["a", "b"],
        source="import",
        rows=rows,
        policy=dict(min_requests=8, min_per_workload=2, ttft_ms=15),
    )


class Accounting(unittest.TestCase):
    def test_prefix_isolation_and_cache_observations(self):
        bundle = data()
        self.assertEqual(analyze(bundle)["prefix_mode"], "legacy")
        for i, row in enumerate(bundle["rows"]):
            row.update(prefix_mode="unique", prefix_id=str(10**17 + i // 8))
        bundle["rows"][0]["cached_tokens"] = 7
        result = analyze(bundle)
        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["windows"]["healthy"]["cached_tokens_total"], 7)
        self.assertEqual(result["windows"]["healthy"]["cache_hit_requests"], 1)
        self.assertIsNone(result["windows"]["without-a"]["cached_tokens_total"])
        for row in bundle["rows"][:8]:
            row["prefix_id"] = bundle["rows"][-1]["prefix_id"]
        self.assertIn("reused_window_prefix", analyze(bundle)["issues"])
        for row in bundle["rows"][:8]:
            row.update(prefix_mode="replay", prefix_id=prefix_id_for_seed(1))
        self.assertIn("different_prefix_modes", analyze(bundle)["issues"])
        for row in bundle["rows"]:
            row.update(prefix_mode="replay", prefix_id=prefix_id_for_seed(1))
        self.assertEqual(analyze(bundle)["status"], "measured")
        for row in bundle["rows"][:8]:
            row["prefix_id"] = prefix_id_for_seed(2)
        self.assertEqual(analyze(bundle)["status"], "unknown")

    def test_verified_source_requires_consistent_rows_and_restoration(self):
        bundle = data()
        bundle.update(
            source="inference",
            stages=[
                {"phase": "healthy", "complete": True},
                *[
                    dict(phase=phase, complete=True, restored=True, drain_ms=3, restore_ms=5)
                    for phase in ("without-a", "without-b")
                ],
            ],
        )
        self.assertEqual(analyze(bundle)["inference_gate"], "unknown")
        for row in bundle["rows"]:
            row["source"] = "inference"
        self.assertEqual(analyze(bundle)["inference_gate"], "pass")
        # Older records lacked both flags. Contradictory flags cannot prove recovery.
        final = bundle["stages"][-1]
        for key, value in (
            ("recovery", "observed_without_receipt"),
            ("drain_acknowledged", False),
        ):
            with self.subTest(field=key):
                final[key] = value
                result = analyze(bundle)
                self.assertIn("without-b:unconfirmed_recovery", result["issues"])
                self.assertFalse(result["transitions"]["without-b"]["restored"])
                self.assertEqual(result["inference_gate"], "unknown")
                del final[key]
        final.update(recovery="confirmed", drain_acknowledged=True)
        self.assertEqual(analyze(bundle)["inference_gate"], "pass")
        for stage, slots in zip(
            bundle["stages"], ({"a": 2, "b": 1}, {"b": 1}, {"a": 1}), strict=True
        ):
            stage["serving_slots"] = slots
        self.assertEqual(analyze(bundle)["inference_gate"], "unknown")
        bundle["stages"][-1]["serving_slots"]["a"] = 2
        self.assertEqual(analyze(bundle)["inference_gate"], "pass")
        bundle["policy"]["min_attainment"] = 0.8
        bundle["rows"][8].update(status=429, outcome="rejected")
        report = analyze(bundle)
        self.assertGreater(report["windows"]["without-a"]["attainment"], 0.8)
        # Overall attainment is 7/8 but the long class is only 1/2.
        self.assertEqual(report["inference_gate"], "fail")
        bundle["stages"][-1].pop("restore_ms")
        self.assertEqual(analyze(bundle)["inference_gate"], "unknown")

    def test_worst_rate_and_worst_fraction_can_come_from_different_failures(self):
        bundle = data()
        rows = bundle["rows"]
        for i, outcome in enumerate(("rejected", "timeout", "interrupted", "error")):
            rows[8 + i].update(outcome=outcome, status=429 if not i else None)
        rows[12]["ttft_ms"] = 16  # Complete and slow. Not a success for the SLO.
        rows[-1]["end_ms"] = 4000  # The full tail counts against goodput.
        result = analyze(bundle)
        self.assertFalse(result["meets_slo"])
        self.assertEqual(result["windows"]["without-a"]["attempts"], 8)
        self.assertEqual(result["windows"]["without-a"]["met"], 3)
        observed = result["n_minus_one"]
        self.assertEqual(observed["goodput_rps"], 2)
        self.assertEqual(observed["goodput_without"], "b")
        self.assertAlmostEqual(observed["retained_fraction"], 0.2)
        self.assertEqual(observed["attainment"], 3 / 8)
        self.assertEqual(observed["attainment_without"], "a")
        self.assertEqual(observed["by_workload"]["long"]["attainment"], 0)

    def test_zero_goodput_is_measured_not_missing(self):
        bundle = data()
        for row in bundle["rows"]:
            row.update(outcome="rejected", status=503)
        report = analyze(bundle)
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["n_minus_one"]["goodput_rps"], 0)
        self.assertIsNone(report["n_minus_one"]["retained_fraction"])

    def test_no_green_result_on_missing_or_incomparable_evidence(self):
        for change in (
            lambda d: d["pools"].append("c"),
            lambda d: d.update(shared_pools=True),
            lambda d: d["rows"].pop(),
            lambda d: d["rows"][-1].update(input_size=77),
            lambda d: d["rows"][0].update(tpot_ms=None),
            lambda d: d["policy"].update(min_requests=9),
            lambda d: d["policy"].update(min_per_workload=3),
            lambda d: d.update(source="inference", stages=[]),
            lambda d: d["rows"][0].update(outcome="dropped", sent_ms=None),
            lambda d: [r.update(config_id="v2") for r in d["rows"][:8]],
            lambda d: [r.update(max_inflight=2) for r in d["rows"][:8]],
            lambda d: [r.update(seed=4) for r in d["rows"][:8]],
            lambda d: [r.update(model="other") for r in d["rows"][:8]],
            lambda d: [r.update(planned_count=None) for r in d["rows"]],
        ):
            with self.subTest(change=change):
                bundle = data()
                change(bundle)
                result = analyze(bundle)
                self.assertTrue(result["issues"])
                self.assertIsNone(result["n_minus_one"])
                self.assertIsNone(result["meets_slo"])

    def test_offline_jsonl_never_satisfies_a_live_gate(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            inputs = Path(folder) / "requests.jsonl"
            output = Path(folder) / "report.json"
            inputs.write_text("".join(json.dumps(r) + "\n" for r in data()["rows"]))
            args = [
                "analyze",
                str(inputs),
                "--pools",
                "a,b",
                "--min-requests",
                "8",
                "--min-per-workload",
                "2",
                "--output",
                str(output),
            ]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args + ["--require-slo"]), 1)
                before = output.read_text()
                self.assertTrue(json.loads(before)["meets_slo"])
                self.assertEqual(main(args), 2)  # no overwrite
                self.assertEqual(output.read_text(), before)

    def test_only_authorized_origins(self):
        self.assertEqual(gateway_origin("http://[::1]:8080/"), "http://[::1]:8080")
        self.assertEqual(gateway_origin("https://test.invalid", True), "https://test.invalid")
        for url in (
            "http://localhost:8080",
            "http://127.0.0.1:80/path",
            "https://test.invalid",
            "http://127.0.0.1:80?key=a",
            "http://127.0.0.1:80@bad.invalid",
            "http://[::1]bad.invalid:80",
            "http://127.0.0.1:80#test",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                gateway_origin(url)

    def test_exercise_requires_unabbreviated_opt_in(self):
        args = [
            "run",
            "--source",
            "simulation",
            "--admin-url",
            "http://127.0.0.1:8000",
            "--hardware",
            "cpu",
            "--model",
            "chat",
            "--config-id",
            "v1",
            "--pools",
            "a,b",
            "--rate",
            "10",
            "--output",
            "unused.json",
        ]
        for flags in ([], ["--isolated"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main(args + flags)
            self.assertEqual(exc.exception.code, 2)

    @unittest.skipIf(httpx is None, "HTTP exercise requires the platform environment")
    def test_shared_gateway_cli_attempts_read_only_discovery(self):
        calls = []
        client = httpx.AsyncClient

        def reply(request):
            calls.append((request.method, request.url.path))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "chat"}]})
            return httpx.Response(
                200,
                json={
                    "revision": "one",
                    "pools": {"a": {}, "b": {}},
                    "shared_pools": True,
                },
            )

        def local(**kwargs):
            return client(transport=httpx.MockTransport(reply), **kwargs)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", INFER_ADMIN_KEY="admin", INFER_API_KEY="tenant"),
            patch.object(httpx, "AsyncClient", side_effect=local),
            redirect_stderr(io.StringIO()) as errors,
        ):
            code = main(
                [
                    "run",
                    "--source",
                    "simulation",
                    "--admin-url",
                    "http://127.0.0.1:8000",
                    "--hardware",
                    "cpu",
                    "--model",
                    "chat",
                    "--config-id",
                    "v1",
                    "--pools",
                    "a,b",
                    "--rate",
                    "10",
                    "--output",
                    str(Path(folder) / "run.json"),
                    "--isolated-test",
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("shared_pools=false", errors.getvalue())
            self.assertEqual(calls, [("GET", "/v1/models"), ("GET", "/admin/status")])


@unittest.skipIf(httpx is None, "HTTP exercise requires the gateway environment")
class Withdrawal(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pools = {
            p: dict(
                model="chat",
                ready=True,
                draining=False,
                in_flight=0,
                drain_owner=None,
                health="ready",
                probe_fresh=True,
                probe_error=None,
            )
            for p in ("a", "b")
        }
        self.calls = []
        self.scope = {"shared_pools": False}
        self.nominal = {"stages": [], "rows": []}
        self.revision = 0
        self.fault = None
        self.masked = False
        self.owners = []
        self.client = httpx.AsyncClient(
            base_url="http://127.0.0.1:8080",
            transport=httpx.MockTransport(self.handle),
            trust_env=False,
        )
        self.addAsyncCleanup(self.client.aclose)
        self.control = Control(self.client, ["a", "b"], "chat", 0.1)

    def handle(self, request):
        if request.method == "POST":
            name, action = request.url.path.split("/")[-2:]
            owner = request.headers["X-Drain-Owner"]
            self.owners.append(owner)
            self.assertEqual(request.headers["If-Match"], f'"{self.revision}"')
            self.assertRegex(owner, r"^[0-9a-f]{32}$")
            self.calls.append((name, action))
            if action == "resume":
                self.assertEqual(self.pools[name]["drain_owner"], owner)
            draining = action == "drain"
            self.pools[name].update(
                ready=not draining,
                draining=draining,
                drain_owner=owner if draining else None,
            )
            self.revision += 1
            if self.fault == action:
                self.fault = None
                raise httpx.ReadTimeout("response lost")
        pools = {k: v.copy() for k, v in self.pools.items()}
        if self.masked:
            for pool in pools.values():
                if pool["drain_owner"]:
                    pool["drain_owner"] = owner_reference(pool["drain_owner"])
        return httpx.Response(
            200, json={"revision": str(self.revision), "pools": pools, **self.scope}
        )

    async def measure(self, name):
        drained = [key for key, p in self.pools.items() if p["draining"]]
        self.assertEqual(drained, [] if name == "healthy" else [name[-1]])
        return [{"phase": name}]

    async def test_prior_drain_and_busy_pool_are_untouched(self):
        for key in ("draining", "in_flight"):
            self.pools["b"][key] = True if key == "draining" else 1
            with self.assertRaises(ExerciseError):
                await exercise(self.nominal, self.control, self.measure)
            self.assertEqual(self.calls, [])
            self.pools["b"][key] = False if key == "draining" else 0

    async def test_maintainer_reference_is_only_used_for_comparison(self):
        self.masked = True
        await exercise(self.nominal, self.control, self.measure)
        self.assertEqual(self.calls, [(p, a) for p in ("a", "b") for a in ("drain", "resume")])
        self.assertTrue(all(s.get("restored") for s in self.nominal["stages"][1:]))
        saved = json.dumps(self.nominal)
        for owner in self.owners:
            self.assertNotIn(owner, saved)
            self.assertNotIn(owner_reference(owner), saved)

    async def test_shared_or_unconfirmed_scope_refused_before_traffic(self):
        for marker in (True, None, 0, "false"):
            self.scope = {} if marker is None else {"shared_pools": marker}
            with (
                self.subTest(marker=marker),
                self.assertRaisesRegex(ExerciseError, "shared_pools"),
            ):
                await exercise(self.nominal, self.control, self.measure)
            self.assertEqual(self.calls, [])
            self.assertEqual(self.nominal["stages"], [])

    async def test_scope_change_stops_without_writing_to_the_new_scope(self):
        async def switched(name):
            if name == "without-a":
                self.scope["shared_pools"] = True
            return []

        with self.assertRaisesRegex(ExerciseError, "inspect"):
            await exercise(self.nominal, self.control, switched)
        self.assertEqual(self.calls, [("a", "drain")])
        self.assertTrue(self.pools["a"]["draining"])
        self.assertFalse(self.nominal["stages"][-1]["complete"])

    async def test_lost_drain_response_does_not_authorize_new_writes(self):
        self.fault = "drain"
        with self.assertRaises(ExerciseError):
            await exercise(self.nominal, self.control, self.measure)
        self.assertEqual(self.calls, [("a", "drain")])
        self.assertTrue(self.pools["a"]["draining"])
        self.assertFalse(self.nominal["stages"][-1]["restored"])

    async def test_lost_resume_response_does_not_duplicate_resume(self):
        self.fault = "resume"
        with self.assertRaisesRegex(ExerciseError, "receipt"):
            await exercise(self.nominal, self.control, self.measure)
        self.assertEqual(self.calls, [("a", "drain"), ("a", "resume")])
        self.assertTrue(self.nominal["stages"][-1]["restored"])
        self.assertFalse(self.nominal["stages"][-1]["complete"])

    async def test_cancelled_measurement_restores_pool(self):
        async def cancelled(name):
            if name != "healthy":
                raise asyncio.CancelledError
            return []

        with self.assertRaises(asyncio.CancelledError):
            await exercise(self.nominal, self.control, cancelled)
        self.assertFalse(self.pools["a"]["draining"])

    async def test_competing_drain_is_never_resumed(self):
        async def stolen(name):
            if name != "healthy":
                self.pools["a"]["drain_owner"] = "another-operator"
                self.revision += 1
            return []

        with self.assertRaisesRegex(ExerciseError, "inspect"):
            await exercise(self.nominal, self.control, stolen)
        self.assertEqual(self.calls, [("a", "drain")])
