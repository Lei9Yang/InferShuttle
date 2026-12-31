"""Run DI_LIVE=1 for loopback tests. No GPU, model download or user cluster is involved."""

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.cli import CheckFailed, Drill, save_report
from benchmarks.drill.harness import ROOT, LocalGateway


class DrillContracts(unittest.TestCase):
    def test_ephemeral_credential_config(self):
        a = LocalBackend("a")
        a.base_url = "http://127.0.0.1:18000/v1"
        a.metrics_url = "http://127.0.0.1:18000/metrics"
        g = LocalGateway([a])
        g.port = 14000
        raw = g._config(Path("/tmp/path with spaces"))
        cfg = tomllib.loads(raw)
        self.assertEqual(cfg["server"]["host"], "127.0.0.1")
        self.assertEqual(cfg["pools"][0]["namespace"], "di-a")
        self.assertNotEqual(g.api_key, g.admin_key)
        for credential in (g.api_key, g.admin_key):
            self.assertGreaterEqual(len(credential), 24)
            self.assertNotIn(credential, raw)

    def test_failure_is_redacted_and_nonpassing(self):
        drill = Drill()
        for secret in (drill.marker, drill.gateway.api_key, drill.gateway.admin_key):
            with self.assertRaises(CheckFailed):
                drill.redacted(secret.encode())
        out = io.StringIO()
        with (
            patch.object(LocalBackend, "__enter__", side_effect=ValueError(drill.marker)),
            redirect_stdout(out),
        ):
            report = drill.run()
        self.assertFalse(report["ok"])
        self.assertFalse(report["steps"][0]["ok"])
        self.assertEqual(report["error"], "ValueError")
        self.assertNotIn(drill.marker, out.getvalue() + json.dumps(report))

    def test_report_replaces_link_without_following_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "preserve"
            target.write_text("unchanged")
            (folder / "report.json").symlink_to(target)
            save_report(folder, {"ok": True})
            self.assertEqual(target.read_text(), "unchanged")
            self.assertTrue(json.loads((folder / "report.json").read_text())["ok"])


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for local HTTP")
class BackendLive(unittest.TestCase):
    def test_independent_faults_and_stream_truncation(self):
        with LocalBackend("a") as backend:
            host = urlsplit(backend.base_url)
            client = HTTPConnection(host.hostname, host.port, timeout=2)
            self.addCleanup(client.close)
            backend.update(metrics=False)
            client.request("GET", "/metrics")
            response = client.getresponse()
            self.assertEqual(response.status, 503)
            response.read()
            client.request("GET", "/v1/models")
            self.assertEqual(json.loads(client.getresponse().read())["data"][0]["id"], "demo")
            backend.update(metrics=True, queue=9)
            client.request("GET", "/metrics")
            self.assertIn(b"} 9\n", client.getresponse().read())
            body = json.dumps({"model": "demo", "stream": True, "max_tokens": 2})
            client.request("POST", "/v1/chat/completions", body)
            stream = client.getresponse().read()
            self.assertIn(b'"completion_tokens": 2', stream)
            self.assertTrue(stream.endswith(b"data: [DONE]\n\n"))
            backend.update(interrupt=True)
            client.request("POST", "/v1/chat/completions", body)
            with self.assertRaises(IncompleteRead) as error:
                client.getresponse().read()
            self.assertIn(b'"content": "a"', error.exception.partial)
            self.assertNotIn(b"[DONE]", error.exception.partial)
            self.assertEqual(backend.requests, 2)


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for local HTTP")
class GatewayLive(unittest.TestCase):
    def test_sigterm_stops_gateway_and_cleans_up(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            subprocess.Popen(
                ["./di", "drill"],
                cwd=ROOT,
                env={**os.environ, "DI_PYTHON": sys.executable, "TMPDIR": tmp},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc,
        ):
            try:
                self.assertIn("PASS  startup", proc.stdout.readline())
                [path] = Path(tmp).glob("di-drill-*/gateway.toml")
                port = tomllib.loads(path.read_text())["server"]["port"]
            finally:
                proc.terminate()
                _, errors = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 130, errors)
            self.assertFalse(path.exists())
            with socket.socket() as client:
                client.settimeout(1)
                self.assertNotEqual(client.connect_ex(("127.0.0.1", port)), 0)

    def test_drill_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["./di", "drill", "--out", tmp],
                cwd=ROOT,
                env={**os.environ, "DI_PYTHON": sys.executable},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")
            path = Path(tmp) / "report.json"
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertNotIn("prompt-", path.read_text() + result.stdout + result.stderr)
            report = json.loads(path.read_text())
            self.assertTrue(report["ok"])
            steps = {s["name"]: s for s in report["steps"]}
            self.assertTrue(all(row["ok"] for row in steps.values()))
            for stage in ("client-cancellation", "interrupted-stream"):
                self.assertEqual(sum(steps[stage]["upstream_attempts"].values()), 1)
            self.assertEqual(steps["all-unavailable"]["http_status"], {"503": 1})
            self.assertGreaterEqual(steps["recover"]["recovery_probes"], 2)
            self.assertGreater(steps["expired-telemetry"]["min_age_s"], 0.79)
            self.assertEqual(sum(steps["bounded-queue"]["upstream_attempts"].values()), 4)
            self.assertEqual(steps["bounded-queue"]["http_status"], {"200": 4, "429": 2})
            self.assertEqual(steps["isolate"]["upstream_attempts"], {"a": 0, "b": 3})
            outcomes = steps["access-and-telemetry"]["outcomes"]
            self.assertEqual(outcomes["cancelled"], 1)
            self.assertEqual(outcomes["interrupted"], 1)
            self.assertEqual(outcomes["rejected"], 3)
            self.assertEqual(sum(outcomes.values()), report["chat_responses"])
            self.assertEqual(
                report["chat_responses"],
                sum(sum(s["http_status"].values()) for s in steps.values()),
            )
            for pool in ("a", "b"):
                self.assertEqual(
                    report["upstream_attempts"][pool],
                    sum(s["upstream_attempts"][pool] for s in steps.values()),
                )
