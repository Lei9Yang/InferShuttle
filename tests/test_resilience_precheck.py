"""Bind hand-built capacity fixtures to two read-only management origins."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

from benchmarks.capacity.gateways import gateway_fingerprint
from benchmarks.resilience.cli import main
from benchmarks.resilience.fleet_report import tag
from tests.test_platform_check import KEYS, ORIGINS, REV, snapshot
from tests.test_resilience_sweep import batch_fixture

NOW = 1_810_000_000_000


def _status(i, run):
    state, shared = snapshot(i, False)
    example, peer = state["pools"]["east"], shared["pools"]["east"]
    state["fleet"]["domain_id"] = state["quota"]["domain_id"] = run["domain_id"]
    state.update(
        admission=dict(closed=False, chat_connections=0, active=0, tokens=0, queued=0),
        effective_strategy={"chat": "load-aware"},
        ready_by_model={"chat": True},
        pools={},
    )
    shared.update(domain_id=run["domain_id"], pools={})
    for name, spec in run["manifest"].items():
        state["pools"][name] = {
            **example,
            **spec,
            "configured_slots": spec["slots"],
            "configured_token_capacity": 0,
            "capabilities": dict(eligible=True, supports_tools=None, context_limit=None),
        }
        shared["pools"][name] = {
            **peer,
            **spec,
            "id": name,
            "context_limit": None,
            "supports_tools": None,
            "contract": None,
        }
    return state, shared


class Maintenance(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.directory / "runs" / "001.json"
        self.path.parent.mkdir()
        self.record()

    def record(self, source="inference"):
        self.plan, (run,) = batch_fixture(self.directory, source=source)
        run.update(started_utc_ms=NOW - 20_000, finished_utc_ms=NOW - 10_000)
        for i in (0, 1):
            local, _ = _status(i, run)
            fp = gateway_fingerprint(local["instance_id"])
            for row in run["rows"]:
                if row["gateway_index"] == i:
                    row["gateway_fingerprint"] = fp
            for stage in run["stages"]:
                for event in ("before", "after", "restore"):
                    if event in stage:
                        stage[event][f"g{i}"].update(
                            gateway_fingerprint=fp, local_revision=tag(local["revision"])
                        )
            run["stages"][-1]["restore"][f"g{i}"].update(
                fleet_revision=tag(REV), effective_revision=tag(REV)
            )
        self.run_data = run
        self.path.write_text(json.dumps(run))

    def invoke(self, *extra, code=1, mutate=None, calls=0, now=(NOW, NOW)):
        seen = {}
        original = httpx.AsyncClient

        def request(req):
            self.assertEqual(req.method, "GET")
            i = ORIGINS.index("https://" + req.url.host)
            self.assertEqual(req.headers["authorization"], "Bearer " + KEYS[i])
            path = req.url.path
            self.assertIn(path, ("/admin/status", "/admin/fleet"))
            n = seen.get((i, path), 0)
            seen[i, path] = n + 1
            local, shared = _status(i, self.run_data)
            if mutate:
                mutate(i, n, local, shared)
            data = local if path.endswith("status") else shared
            return httpx.Response(
                200,
                json=data,
                headers={
                    "X-InferShuttle-Instance": local["instance_id"],
                    "ETag": f'"{data["revision"]}"',
                },
            )

        def client(**opts):
            self.assertFalse(opts["trust_env"])
            self.assertFalse(opts["follow_redirects"])
            return original(**opts, transport=httpx.MockTransport(request))

        out, err = io.StringIO(), io.StringIO()
        args = [
            "precheck",
            "--batch",
            str(self.directory),
            "--base-url",
            ORIGINS[0],
            "--base-url",
            ORIGINS[1],
            "--key-env",
            "ONE",
            "--key-env",
            "TWO",
            "--max-age-s",
            "60",
            "--check-pool",
            "b",
            "--check-rate",
            "8",
            *extra,
        ]
        with (
            patch.dict(os.environ, {"ONE": KEYS[0], "TWO": KEYS[1]}, clear=True),
            patch("benchmarks.resilience.precheck._now_ms", side_effect=now),
            patch.object(httpx, "AsyncClient", side_effect=client),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            result = main(args)
        output = out.getvalue()
        self.assertEqual(result, code, output)
        self.assertEqual(sum(seen.values()), calls, output)
        self.assertEqual(err.getvalue(), "")
        for secret in (*KEYS, *ORIGINS, str(self.directory), "1" * 32, "e" * 32):
            self.assertNotIn(secret, output)
        verdict = json.loads(output)
        if code != 0:
            self.assertIsNone(verdict["revision"])
            self.assertNotIn(REV, output)
        return verdict

    def test_pass_bound_to_target_with_another_pool_blocked(self):
        for r in self.run_data["rows"]:
            if r["phase"] == "without-a":
                r.update(ttft_ms=1400, end_ms=r["end_ms"] + 1500)
        self.path.write_text(json.dumps(self.run_data))
        (self.directory / "summary.json").write_text('{"status":"unknown"}')
        pin = hashlib.sha256(self.plan.read_bytes()).hexdigest()
        out = self.invoke("--plan-sha256", pin, "--require-idle", code=0, calls=8)
        self.assertEqual(out["revision"], REV)
        self.assertEqual(out["status"], "pass")
        self.assertEqual(out["without_pool"]["met"], 16)
        self.assertEqual(out["highest_verified_rate"], 8)
        self.assertEqual(self.invoke("--check-pool", "a")["status"], "block")

    def test_no_http_for_invalid_evidence_or_plan(self):
        self.assertEqual(self.invoke("--plan-sha256", "1" * 64)["reason"], "plan_mismatch")
        self.assertEqual(self.invoke("--check-rate", "9")["reason"], "untested_rate")
        self.assertEqual(self.invoke("--check-pool", "u")["reason"], "untested_pool")
        self.assertEqual(self.invoke("--max-age-s", "12")["reason"], "expired_evidence")
        self.assertEqual(self.invoke(now=[NOW - 11_000])["reason"], "future_evidence")
        self.assertEqual(self.invoke("--check-rate", "nan", code=2)["status"], "error")
        self.invoke("--secret", KEYS[0], code=2)
        self.invoke("--base-url", "http://unsafe.invalid", code=2)
        self.record("simulation")
        self.assertEqual(self.invoke()["reason"], "simulation")
        self.record()
        del self.run_data["started_utc_ms"], self.run_data["finished_utc_ms"]
        self.path.write_text(json.dumps(self.run_data))
        self.assertEqual(self.invoke()["reason"], "missing_timestamps")
        self.run_data.update(started_utc_ms=NOW, finished_utc_ms=NOW)
        self.path.write_text(json.dumps(self.run_data))
        self.assertEqual(self.invoke("--max-age-s", "1")["reason"], "incomplete_matrix")
        self.record()
        self.path.write_text("{}")
        self.assertEqual(self.invoke()["reason"], "incomplete_matrix")
        self.record()
        (self.directory / "partial.json").write_text("{}")
        self.assertEqual(self.invoke()["reason"], "invalid_batch")

    def test_expiry_during_readback_withholds_revision(self):
        out = self.invoke(calls=8, now=(NOW, NOW + 40_001))
        self.assertEqual((out["reason"], out["live"]), ("expired_evidence", "pass"))

    def test_relabeling_a_blocked_withdrawal_cannot_authorize_the_wrong_pool(self):
        rows = self.run_data["rows"]
        for row in rows:
            if row["phase"] == "without-b":
                row.update(ttft_ms=1400, end_ms=row["end_ms"] + 1500)
        self.path.write_text(json.dumps(self.run_data))
        self.assertEqual(self.invoke()["status"], "block")
        swap = {"without-a": "without-b", "without-b": "without-a"}
        for key in ("phase", "window"):
            for row in rows:
                row[key] = swap.get(row[key], row[key])
            self.path.write_text(json.dumps(self.run_data))
            self.assertEqual(self.invoke()["reason"], "incomplete_matrix")

    def test_consistent_current_gateways_can_both_differ_from_recorded_run(self):
        def other_domain(i, n, local, shared):
            shared["domain_id"] = local["fleet"]["domain_id"] = local["quota"]["domain_id"] = (
                "b" * 24
            )

        def another_revision(i, n, local, shared):
            shared["revision"] = local["fleet"]["revision"] = "c" * 32

        def upgrade(i, n, local, shared):
            shared["pools"]["a"]["version"] = local["pools"]["a"]["version"] = "v2"

        def change_strategy(i, n, local, shared):
            local["strategy"] = local["effective_strategy"]["chat"] = "baseline"

        for reason, change in (
            ("different_restore_revision", another_revision),
            ("different_manifest", upgrade),
            ("different_strategy", change_strategy),
            ("different_domain", other_domain),
            ("different_gateway", lambda i, n, lcl, s: lcl.update(instance_id=str(i + 4) * 32)),
            ("different_local_revision", lambda i, n, lcl, s: lcl.update(revision="a" * 32)),
            ("admission_closed", lambda i, n, lcl, s: lcl["admission"].update(closed=True)),
        ):
            with self.subTest(reason=reason):
                data = self.invoke(calls=8, mutate=change)
                self.assertEqual(data["status"], "unknown")
                self.assertTrue(all(reason in g["issues"] for g in data["gateways"]))

    def test_idle_checks_both_samples_without_changing_default(self):
        for side, name in (
            ("admission", "queued"),
            ("admission", "chat_connections"),
            ("admission", "tokens"),
            ("admission", "active"),
            ("local", "in_flight_tokens"),
            ("local", "in_flight"),
            ("shared", "in_flight"),
            ("shared", "tokens"),
        ):
            with self.subTest(side=side, name=name):

                def occupied(i, n, local, shared, side=side, name=name):
                    if i or n:
                        return
                    counters = {
                        "admission": local["admission"],
                        "local": local["pools"]["b"],
                        "shared": shared["pools"]["b"],
                    }
                    counters[side][name] = 1

                out = self.invoke("--require-idle", calls=8, mutate=occupied)
                self.assertIn("work_in_progress", out["gateways"][0]["issues"])
                self.invoke(calls=8, mutate=occupied, code=0)
