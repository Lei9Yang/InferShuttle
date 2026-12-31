"""Real gateway CLI, two HTTP fixtures and disposable Redis/Valkey only."""

import io
import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, wait_for
from benchmarks.resilience import batch
from benchmarks.resilience.cli import main
from benchmarks.resilience.fleet_report import tag
from tests.test_platform_fleet_live import Gateway as SharedGateway
from tests.test_platform_quota_live import _SERVER, _isolated_redis


class Gateway(SharedGateway):
    def __init__(self, backends):
        super().__init__(backends)
        self.maintainer = secrets.token_urlsafe(32)
        self._extra_env["RESILIENCE_MAINTAINER"] = self.maintainer

    def _config(self, folder):
        return (
            super()._config(folder)
            + """
[[operators]]
id="maintain-a"
role="maintainer"
key_env="RESILIENCE_MAINTAINER"
pools=["a"]
"""
        )


@unittest.skipUnless(_SERVER, "set INFERSHUTTLE_TEST_REDIS_SERVER to a disposable test binary")
class FleetCli(unittest.TestCase):
    def setUp(self):
        _, db = self.enterContext(_isolated_redis(_SERVER))
        self.enterContext(patch.dict(os.environ, INFER_REDIS_URL=db))
        self.a = self.enterContext(LocalBackend("a", slots=2))
        self.b = self.enterContext(LocalBackend("b", slots=1))
        self.nodes = [self.enterContext(Gateway([self.a, self.b])) for _ in range(2)]
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "fleet.json"

    def state(self, index=0):
        node = self.nodes[index]
        return node.request("/admin/fleet", key=node.admin_key).json()

    def launch(self, *, revision=None, nodes=None, rate=12):
        args = [
            "./di",
            "resilience",
            "fleet",
            "--isolated-test",
            "--pools",
            "a,b",
            "--topology-id",
            "pair",
            "--fleet-revision",
            revision or self.state()["revision"],
            "--source",
            "simulation",
            "--model",
            "chat",
            "--hardware",
            "cpu",
            "--config-id",
            "test",
            "--requests",
            "16",
            "--rate",
            str(rate),
            "--min-requests",
            "16",
            "--min-per-workload",
            "2",
            "--max-lag-ms",
            "1000",
            "--ttft-ms",
            "2000",
            "--tpot-ms",
            "1000",
            "--output",
            str(self.path),
        ]
        env = {"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable}
        for i, node in enumerate(nodes or self.nodes):
            env[f"ADMIN_{i}"] = node.admin_key
            env[f"TENANT_{i}"] = node.api_key
            args.extend(
                [
                    "--base-url",
                    node.base_url,
                    "--admin-key-env",
                    f"ADMIN_{i}",
                    "--key-env",
                    f"TENANT_{i}",
                ]
            )
        return dict(
            args=args,
            env=env,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_fleet_single_stream_and_offline_replay(self):
        first = self.state()["revision"]
        done = subprocess.run(**self.launch(), timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout[:800])
        raw = self.path.read_text()
        report = json.loads(done.stdout)
        self.assertEqual(report["gateway_scope"], "fleet")
        self.assertEqual(report["inference_gate"], "unknown")
        self.assertEqual(len(set(report["gateway_fingerprints"].values())), 2)
        self.assertEqual(self.a.requests + self.b.requests, 48)
        self.assertGreaterEqual(min(self.a.requests, self.b.requests), 16)
        for w in report["windows"].values():
            self.assertEqual(w["attempts"], 16)
            self.assertEqual([g["attempts"] for g in w["by_gateway"].values()], [8, 8])
            self.assertTrue(w["gateway_verified"])
        for i, node in enumerate(self.nodes):
            status = node.status()
            self.assertTrue(all(p["ready"] for p in status["pools"].values()))
            self.assertFalse(any(p["draining"] for p in self.state(i)["pools"].values()))
            for private in (
                first,
                node.api_key,
                node.admin_key,
                node.root_url,
                status["instance_id"],
            ):
                self.assertNotIn(private, raw + done.stdout + done.stderr)
        replay = subprocess.run(
            ["./di", "resilience", "analyze", str(self.path), "--require-slo"],
            cwd=ROOT,
            env={"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable},
            timeout=10,
            capture_output=True,
            text=True,
        )
        self.assertEqual(replay.returncode, 1, replay.stderr)
        self.assertEqual(json.loads(replay.stdout), report)

    def test_never_overrides_prior_owner(self):
        first = self.state()["revision"]
        keeper = self.nodes[0]
        opts = ("--pool", "a", "--owner", "outside-maintenance", "--revision")
        active = keeper.admin("fleet-drain", *opts, first)
        try:
            done = subprocess.run(**self.launch(), timeout=12)
            self.assertEqual(done.returncode, 2)
            self.assertEqual(self.state(1)["revision"], active["revision"])
            self.assertEqual(self.a.requests + self.b.requests, 0)
        finally:
            keeper.admin("fleet-resume", *opts, active["revision"])

    def test_overload_keeps_rejections_in_each_gateway_denominator(self):
        self.b.update(delay_s=0.12)
        done = subprocess.run(**self.launch(rate=20), timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads(done.stdout)
        self.assertFalse(report["meets_slo"])
        reduced = report["windows"]["without-a"]
        self.assertEqual(reduced["attempts"], 16)
        self.assertGreater(reduced["counts"]["rejected"], 0)
        self.assertEqual(reduced["attainment"], reduced["met"] / 16)
        self.assertEqual(
            sum(w["counts"]["rejected"] for w in reduced["by_gateway"].values()),
            reduced["counts"]["rejected"],
        )
        self.assertAlmostEqual(
            sum(w["goodput_rps"] for w in reduced["by_gateway"].values()),
            reduced["goodput_rps"],
        )

    def test_different_domains_do_not_share_an_exercise(self):
        with (
            _isolated_redis(_SERVER) as (_, other),
            patch.dict(os.environ, INFER_REDIS_URL=other),
            Gateway([self.a, self.b]) as foreign,
        ):
            first = self.state()["revision"]
            done = subprocess.run(**self.launch(nodes=[self.nodes[0], foreign]), timeout=12)
            self.assertEqual(done.returncode, 2)
            self.assertEqual(self.state()["revision"], first)
            self.assertEqual(self.a.requests + self.b.requests, 0)

    def test_signal_restores_every_member(self):
        with subprocess.Popen(**self.launch(rate=8)) as proc:
            try:
                wait_for(
                    lambda: self.state(1)["pools"]["a"]["draining"], "withdrawal", timeout=12
                )
                proc.terminate()
                _, err = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 130, err)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        self.assertTrue(json.loads(self.path.read_text())["stages"][-1]["restored"])
        for i, node in enumerate(self.nodes):
            self.assertTrue(node.status()["pools"]["a"]["ready"])
            self.assertFalse(self.state(i)["pools"]["a"]["draining"])

    def test_remaining_peer_keeps_drain_when_writer_disappears(self):
        with subprocess.Popen(**self.launch(rate=8)) as proc:
            try:
                wait_for(
                    lambda: self.state(1)["pools"]["a"]["draining"], "withdrawal", timeout=12
                )
                # Only the disposable child created by this test is terminated.
                self.nodes[0].close()
                _, err = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 2, err)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        stage = json.loads(self.path.read_text())["stages"][-1]
        self.assertIs(stage["shared_drain_cleared"], False)
        self.assertEqual(stage["recovery"], "precheck_failed")
        self.assertFalse(stage["restored"])
        self.assertFalse(stage["complete"])
        self.assertTrue(self.state(1)["pools"]["a"]["draining"])
        self.assertFalse(self.nodes[1].status()["pools"]["a"]["ready"])

    def test_stale_revision_refused_before_traffic(self):
        current = self.state()["revision"]
        done = subprocess.run(**self.launch(revision="0" * 32), timeout=12)
        self.assertEqual(done.returncode, 2)
        self.assertEqual(self.state(1)["revision"], current)
        self.assertEqual(self.a.requests + self.b.requests, 0)

    def test_scoped_writer_and_admin_witness_compare_the_same_owner(self):
        cmd = self.launch()
        cmd["env"]["ADMIN_0"] = self.nodes[0].maintainer
        done = subprocess.run(**cmd, timeout=25)
        self.assertEqual(done.returncode, 0, done.stderr)
        doc = json.loads(self.path.read_text())
        self.assertEqual([s["recovery"] for s in doc["stages"][1:]], ["confirmed"] * 2)
        self.assertTrue(all(not p["draining"] for p in self.state()["pools"].values()))
        self.assertNotIn("ref:", self.path.read_text() + done.stdout + done.stderr)

    def test_unhealthy_peer_prevents_healthy_writer_from_restoring(self):
        with LocalBackend("a", slots=2) as peer_a, Gateway([peer_a, self.b]) as peer:
            with subprocess.Popen(**self.launch(nodes=[self.nodes[0], peer], rate=8)) as proc:
                try:
                    wait_for(
                        lambda: self.state()["pools"]["a"]["draining"], "withdrawal", timeout=12
                    )
                    held = self.state()
                    owner = held["pools"]["a"]["drain_owner"]
                    peer_a.update(healthy=False)
                    wait_for(
                        lambda: peer.status()["pools"]["a"]["probe_error"], "peer lost its path"
                    )
                    out, err = proc.communicate(timeout=20)
                    self.assertEqual(proc.returncode, 2)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
            self.assertIn("Inspect /admin/fleet", err)
            self.assertEqual(self.state()["revision"], held["revision"])
            self.assertTrue(self.state()["pools"]["a"]["draining"])
            self.assertNotIn(owner, out + err + self.path.read_text())
            self.assertEqual(
                json.loads(self.path.read_text())["stages"][-1]["recovery"], "precheck_failed"
            )

    def test_denied_second_withdrawal_preserves_partial_and_private_receipts(self):
        cmd = self.batch_command(seeds="1")
        for i, node in enumerate(self.nodes):
            cmd["env"][f"ADMIN_{i}"] = node.maintainer
        with subprocess.Popen(**cmd) as proc:
            try:
                owner = wait_for(
                    lambda: self.state()["pools"]["a"]["drain_owner"],
                    "first scoped drain",
                    timeout=12,
                )
                out, err = proc.communicate(timeout=20)
                self.assertEqual(proc.returncode, 2)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        self.assertIn("403", err)
        partial = json.loads((self.path / "partial.json").read_text())
        self.assertEqual(len(partial["rows"]), 32)
        self.assertEqual(partial["stages"][1]["recovery"], "confirmed")
        self.assertTrue(partial["stages"][1]["complete"])
        self.assertEqual(partial["stages"][2]["recovery"], "unchanged")
        self.assertFalse(partial["stages"][2]["complete"])
        self.assertFalse(any(p["draining"] for p in self.state()["pools"].values()))
        self.assertFalse(json.loads((self.path / "summary.json").read_text())["matrix_complete"])
        saved = "".join(p.read_text() for p in self.path.rglob("*.json"))
        for private in (owner, "ref:", *(node.maintainer for node in self.nodes)):
            self.assertNotIn(private, out + err + saved)

    def batch_command(self, seeds="1,2"):
        cmd = self.launch()
        args = cmd["args"]
        args[2] = "fleet-sweep"
        start = args.index("--rate")
        args[start : start + 2] = ["--rates", "12,16", "--seeds", seeds, "--execute"]
        return cmd

    def test_batch_revision_chain_and_offline_replay(self):
        cmd = self.batch_command()
        prior = tag(self.state()["revision"])
        done = subprocess.run(**cmd, timeout=50)
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout[:400])
        raw = sorted((self.path / "runs").glob("*.json"))
        self.assertEqual(len(raw), 4)
        self.assertEqual(len(list((self.path / "reports").glob("*.json"))), 4)
        for path in raw:
            bundle = json.loads(path.read_text())
            self.assertEqual(bundle["stages"][0]["before"]["g0"]["fleet_revision"], prior)
            prior = bundle["stages"][-1]["restore"]["g0"]["fleet_revision"]
        self.assertEqual(prior, tag(self.state(1)["revision"]))
        summary = json.loads((self.path / "summary.json").read_text())
        self.assertTrue(summary["matrix_complete"])
        self.assertIsNone(summary["highest_verified_rate"])
        self.assertEqual(summary["conditions"]["strategy"]["evidence"], "admin_status")
        self.assertEqual(summary["final_revision_id"], prior)
        self.assertEqual(
            summary["started_utc_ms"], json.loads(raw[0].read_text())["started_utc_ms"]
        )
        self.assertEqual(
            summary["finished_utc_ms"], json.loads(raw[-1].read_text())["finished_utc_ms"]
        )
        self.assertLess(summary["started_utc_ms"], summary["finished_utc_ms"])
        self.assertEqual(sum(level["observed"] for level in summary["levels"]), 192)
        replay = subprocess.run(
            [
                "./di",
                "resilience",
                "sweep",
                "--plan",
                self.path / "plan.json",
                "--source",
                "simulation",
                "--rates",
                "12,16",
                "--seeds",
                "1,2",
                *raw,
            ],
            env={"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable},
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(json.loads(replay.stdout), summary)
        saved = "".join(p.read_text() for p in self.path.rglob("*.json"))
        for node in self.nodes:
            for secret in (
                node.root_url,
                node.api_key,
                node.admin_key,
                node.status()["instance_id"],
                self.state()["revision"],
            ):
                self.assertNotIn(secret, saved)

    def test_batch_never_adopts_a_concurrent_revision_even_if_ready_again(self):
        cmd = self.batch_command(seeds="1")
        write = batch._save
        other = self.nodes[1]

        def intervene(path, document):
            write(path, document)
            if path == self.path / "reports" / "001.json":
                opts = ("--pool", "a", "--owner", "outside-maintenance", "--revision")
                paused = other.admin("fleet-drain", *opts, self.state()["revision"])
                other.admin("fleet-resume", *opts, paused["revision"])

        errors = io.StringIO()
        with (
            patch.dict(os.environ, cmd["env"]),
            patch.object(batch, "_save", side_effect=intervene),
            redirect_stderr(errors),
        ):
            self.assertEqual(main(cmd["args"][2:]), 2)
        self.assertIn("fleet revision changed", errors.getvalue())
        self.assertEqual(self.a.requests + self.b.requests, 48)
        self.assertFalse(json.loads((self.path / "summary.json").read_text())["matrix_complete"])
        self.assertEqual(json.loads((self.path / "partial.json").read_text())["rows"], [])

    def test_batch_signal_restores_own_drain_and_keeps_first_round(self):
        with subprocess.Popen(**self.batch_command(seeds="1")) as proc:
            try:
                wait_for(
                    lambda: (
                        (self.path / "reports" / "001.json").exists()
                        and self.state(1)["pools"]["a"]["draining"]
                    ),
                    "second trial withdrawal",
                    timeout=20,
                )
                proc.terminate()
                _, err = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 130, err)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        partial = json.loads((self.path / "partial.json").read_text())
        self.assertTrue(partial["stages"][-1]["restored"])
        self.assertFalse(any(p["draining"] for p in self.state()["pools"].values()))
        self.assertEqual(len(list((self.path / "runs").glob("*.json"))), 1)
        summary = json.loads((self.path / "summary.json").read_text())
        self.assertEqual(summary["status"], "unknown")
        self.assertIsNone(summary["highest_simulated_rate"])
