"""Run the public CLI twice against a local ./di serve and two CPU SSE fixtures."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, LocalGateway, wait_for


@unittest.skipUnless(os.getenv("DI_LIVE") == "1", "set DI_LIVE=1 in the platform environment")
class LiveResilience(unittest.TestCase):
    def setUp(self):
        self.a = self.enterContext(LocalBackend("a", slots=2))
        self.b = self.enterContext(LocalBackend("b", slots=2))
        self.gateway = self.enterContext(LocalGateway([self.a, self.b]))
        self.env = dict(
            os.environ,
            DI_PYTHON=sys.executable,
            INFER_API_KEY=self.gateway.api_key,
            INFER_ADMIN_KEY=self.gateway.admin_key,
        )
        self.output = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run.json"
        self.run_cli = [
            "./di",
            "resilience",
            "run",
            "--isolated-test",
            "--source",
            "simulation",
            "--admin-url",
            self.gateway.root_url,
            "--pools",
            "a,b",
            "--model",
            "chat",
            "--hardware",
            "cpu",
            "--config-id",
            "test",
            "--requests",
            "8",
            "--rate",
            "12",
            "--min-requests",
            "8",
            "--min-per-workload",
            "2",
            "--max-lag-ms",
            "1000",
            "--ttft-ms",
            "2000",
            "--tpot-ms",
            "1000",
            "--output",
            str(self.output),
        ]

    def _restored(self):
        pools = self.gateway.status()["pools"]
        self.assertTrue(all(p["ready"] and not p["draining"] for p in pools.values()))

    def test_online_then_offline(self):
        done = subprocess.run(
            self.run_cli, env=self.env, cwd=ROOT, capture_output=True, timeout=30, text=True
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["gateway_scope"], "single")
        self.assertEqual(report["prefix_mode"], "unique")
        self.assertEqual(len({w["prefix_id"] for w in report["windows"].values()}), 3)
        self.assertTrue(report["meets_slo"])
        self.assertEqual(self.a.requests + self.b.requests, 24)
        self.assertGreaterEqual(min(self.a.requests, self.b.requests), 8)
        self._restored()
        raw = self.output.read_text()
        self.assertIs(json.loads(raw)["shared_pools"], False)
        for secret in (self.gateway.api_key, self.gateway.admin_key, "Ignore these words"):
            self.assertNotIn(secret, raw + done.stdout + done.stderr)
        stages = json.loads(raw)["stages"]
        self.assertEqual([s["phase"] for s in stages], ["healthy", "without-a", "without-b"])
        self.assertTrue(all(s["restored"] for s in stages[1:]))
        self.assertEqual(
            [s["serving_slots"] for s in stages], [{"a": 2, "b": 2}, {"b": 2}, {"a": 2}]
        )
        analyze = subprocess.run(
            ["./di", "resilience", "analyze", str(self.output), "--require-slo"],
            env={"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable},
            cwd=ROOT,
            capture_output=True,
            timeout=10,
            text=True,
        )
        self.assertEqual(analyze.returncode, 1, analyze.stderr)  # simulated inference
        self.assertEqual(json.loads(analyze.stdout), report)

    def test_explicit_replay_reuses_one_prefix(self):
        done = subprocess.run(
            self.run_cli + ["--prefix-mode", "replay"],
            env=self.env,
            cwd=ROOT,
            capture_output=True,
            timeout=30,
            text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report["prefix_mode"], "replay")
        self.assertEqual(len({w["prefix_id"] for w in report["windows"].values()}), 1)
        self._restored()

    def test_sigterm_while_drained(self):
        with subprocess.Popen(
            self.run_cli + ["--rate", "5"],
            env=self.env,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            try:
                wait_for(
                    lambda: self.gateway.status()["pools"]["a"]["draining"],
                    "planned withdrawal",
                    timeout=10,
                )
                process.terminate()
                _, errors = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 130, errors)
            finally:
                if process.poll() is None:
                    process.terminate()
        self._restored()
        interrupted = json.loads(self.output.read_text())["stages"][-1]
        self.assertTrue(interrupted["restored"])
        self.assertFalse(interrupted["complete"])

    def test_preexisting_maintenance_is_untouched(self):
        owner = "outside-maintenance"

        def change(action):
            revision = self.gateway.status()["revision"]
            reply = self.gateway.request(
                f"/admin/pools/a/{action}",
                key=self.gateway.admin_key,
                body={},
                headers={"If-Match": f'"{revision}"', "X-Drain-Owner": owner},
            )
            self.assertEqual(reply.status, 200)
            return reply.json()["revision"]

        previous = change("drain")
        try:
            done = subprocess.run(
                self.run_cli, env=self.env, cwd=ROOT, capture_output=True, timeout=15, text=True
            )
            self.assertEqual(done.returncode, 2)
            status = self.gateway.status()
            self.assertEqual(status["revision"], previous)
            self.assertEqual(status["pools"]["a"]["drain_owner"], owner)
            self.assertEqual(self.a.requests + self.b.requests, 0)
        finally:
            change("resume")
