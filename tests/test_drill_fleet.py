"""Use an explicit local server binary for the two-gateway integration tests."""

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from benchmarks.drill.cli import main
from benchmarks.drill.coordinator import server_binary
from benchmarks.drill.harness import HOST, ROOT, HarnessError

SERVER = os.environ.get("INFERSHUTTLE_TEST_REDIS_SERVER")
COMMAND = ["./di", "drill", "fleet"]


class FleetDrillTests(unittest.TestCase):
    def test_only_a_local_executable(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PATH=tmp):
            binary = Path(tmp, "redis-server")
            binary.touch(mode=0o600)
            for value in (None, "./redis-server", sys.executable, binary):
                with self.assertRaises(HarnessError):
                    server_binary(value)
            binary.chmod(0o700)
            self.assertEqual(server_binary(), binary)
            self.assertEqual(server_binary(str(binary)), binary)

    def test_url_rejected_before_start_and_redacted(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(output):
            bad = "redis://:do-not-log@127.0.0.1:6379"
            with patch("benchmarks.drill.fleet.isolated_redis") as create:
                self.assertEqual(main(["fleet", "--server", bad, "--out", tmp]), 2)
                create.assert_not_called()
            raw = Path(tmp, "report.json").read_text()
            self.assertFalse(json.loads(raw)["ok"])
            with redirect_stderr(output), self.assertRaises(SystemExit) as error:
                main(["fleet", "--redis-url", bad])
            self.assertEqual(error.exception.code, 2)
            self.assertNotIn("do-not-log", raw + output.getvalue())


@unittest.skipUnless(SERVER, "set INFERSHUTTLE_TEST_REDIS_SERVER to a local server binary")
class FleetDrillLive(unittest.TestCase):
    def test_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run(
                [*COMMAND, "--server", SERVER, "--out", tmp],
                env={**os.environ, "DI_PYTHON": sys.executable, "DI_DRILL_STORE": "ignored"},
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            [report] = Path(tmp).iterdir()
            self.assertEqual(report.name, "report.json")
            raw = report.read_text()
            for marker in ("127.0.0.1", "redis://", "Bearer", "Drain-Owner", SERVER):
                self.assertNotIn(marker, raw + run.stdout + run.stderr)
            result = json.loads(raw)
            self.assertTrue(result["ok"])
            self.assertEqual(result["source"], "simulation")
            self.assertEqual(result["upstream_attempts"], {"a": 3, "b": 2})
            steps = result["steps"]
            self.assertEqual(steps["fleet-check"]["gateways"], 2)
            self.assertEqual(steps["shared-slots"]["overflow"], 429)
            self.assertEqual(steps["cross-gateway-drain"]["new_pool"], "b")
            self.assertTrue(steps["cross-gateway-drain"]["old_stream_done"])
            self.assertEqual(steps["unsafe-resume"], {"status": 409, "revision_unchanged": True})
            self.assertTrue(steps["verified-resume"]["revision_advanced"])
            self.assertTrue(steps["gateway-loss"]["stream_interrupted"])
            self.assertEqual(steps["gateway-loss"]["overflow"], 429)
            self.assertGreater(steps["lease-recovery"]["observed_reclaim_ms"], 0)
            self.assertEqual(steps["lease-recovery"]["status"], 200)

    def test_failure_closes_children_and_hides_credentials(self):
        ports = []
        secrets = []

        def fail(left, right, *_):
            db = urlsplit(left._extra_env["DI_DRILL_STORE"])
            ports.extend([db.port, left.port, right.port])
            secrets.extend([db.password, left.api_key, right.admin_key])
            raise ValueError(str(secrets))

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(output):
            with patch("benchmarks.drill.fleet._exercise", side_effect=fail):
                self.assertEqual(main(["fleet", "--server", SERVER, "--out", tmp]), 1)
            raw = Path(tmp, "report.json").read_text()
            self.assertEqual(json.loads(raw)["error"], "ValueError")
            self.assertEqual(len(ports), 3)
            for secret in secrets:
                self.assertNotIn(secret, raw + output.getvalue())
            self.assert_closed(ports)

    def assert_closed(self, ports):
        for port in ports:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((HOST, port))

    def test_sigterm_cleans_up_path_discovered_server_and_both_gateways(self):
        path = str(Path(SERVER).parent) + os.pathsep + os.environ["PATH"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            subprocess.Popen(
                COMMAND,
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "DI_PYTHON": sys.executable, "PATH": path, "TMPDIR": tmp},
            ) as proc,
        ):
            try:
                self.assertIn("PASS  fleet-check", proc.stdout.readline())
                configs = list(Path(tmp).glob("di-drill-*/gateway.toml"))
                self.assertEqual(len(configs), 2)
                ports = [tomllib.loads(p.read_text())["server"]["port"] for p in configs]
                self.assertEqual(len(list(Path(tmp).glob("di-coordinator-*"))), 1)
            finally:
                proc.terminate()
                _, errors = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 130, errors)
            self.assertEqual(list(Path(tmp).glob("di-*")), [])
            self.assert_closed(ports)
