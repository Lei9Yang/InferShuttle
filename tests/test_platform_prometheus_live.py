"""Opt-in loopback acceptance for the real gateway, Prometheus scrapes and alert rules."""

import json
import os
import secrets
import socket
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import HOST, ROOT, LocalGateway, wait_for

_BINARY = os.environ.get("INFERSHUTTLE_TEST_PROMETHEUS")
_CONFIG = ROOT / "deploy" / "observability"
_NO_POOL = "InferShuttleNoReadyPool"
_STALE = "InferShuttleMetricsStale"


class _Gateway(LocalGateway):
    def _config(self, folder):
        config = super()._config(folder)
        return config.replace("[server]", '[server]\nmetrics_key_env="DI_TEST_METRICS"', 1)

    def chat(self):
        return self.request(
            "/v1/chat/completions",
            key=self.api_key,
            body={
                "model": "chat",
                "messages": [{"role": "user", "content": "test"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 3,
            },
        )


def _credential(path, value):
    staged = path.with_suffix(".new")
    with os.fdopen(os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        stream.write(value)
    staged.replace(path)


def _configure(folder, gateway_port, credential):
    import yaml

    config = yaml.safe_load((_CONFIG / "prometheus.yml").read_text())
    # Refuse new destinations or discovery methods in the source template until reviewed.
    if set(config) != {"global", "rule_files", "scrape_configs"} or config["rule_files"] != [
        "alerts.yml"
    ]:
        raise AssertionError("Expected the repository's single-target configuration")
    (job,) = config["scrape_configs"]
    if (
        set(job)
        != {"job_name", "metrics_path", "follow_redirects", "authorization", "static_configs"}
        or job["job_name"] != "infershuttle"
        or job["metrics_path"] != "/metrics"
        or job["follow_redirects"] is not False
        or job["authorization"]
        != {"type": "Bearer", "credentials_file": "/run/secrets/infershuttle-metrics-key"}
    ):
        raise AssertionError("Review the scrape job before running it in a loopback test")
    job["static_configs"] = [{"targets": [f"{HOST}:{gateway_port}"]}]
    job["authorization"]["credentials_file"] = str(credential)
    config["global"] = {
        "scrape_interval": "500ms",
        "scrape_timeout": "450ms",
        "evaluation_interval": "250ms",
    }
    rules = yaml.safe_load((_CONFIG / "alerts.yml").read_text())
    names = set()
    for group in rules["groups"]:
        for rule in group["rules"]:
            names.add(rule["alert"])
            if rule["alert"] in {_NO_POOL, _STALE}:
                rule["for"] = "2s"  # Keep the production expressions and labels intact.
    for name, data in (("prometheus.yml", config), ("alerts.yml", rules)):
        (folder / name).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return names


@contextmanager
def _server(executable, folder):
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    # No inherited credentials, proxy settings, remote storage or external alert receivers.
    with (folder / "prometheus.log").open("wb") as log:
        proc = subprocess.Popen(
            [
                str(executable),
                "--config.file=prometheus.yml",
                "--storage.tsdb.path=tsdb",
                f"--web.listen-address={HOST}:{port}",
                "--log.level=warn",
            ],
            cwd=folder,
            env={"HOME": str(folder), "TMPDIR": str(folder), "NO_PROXY": HOST, "GOMAXPROCS": "2"},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            yield proc, port
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


@unittest.skipUnless(
    os.getenv("DI_LIVE") == "1" and _BINARY,
    "set DI_LIVE=1 and INFERSHUTTLE_TEST_PROMETHEUS to a verified absolute executable path",
)
class LivePrometheus(unittest.TestCase):
    def _api(self, method, **params):
        if self.proc.poll() is not None:
            self.fail(f"Temporary Prometheus exited with status {self.proc.returncode}")
        connection = HTTPConnection(HOST, self.port, timeout=2)
        try:
            query = "?" + urlencode(params) if params else ""
            connection.request("GET", "/api/v1/" + method + query)
            with connection.getresponse() as response:
                if response.status == 503:
                    return None
                self.assertEqual(response.status, 200, method)
                result = json.loads(response.read())
                self.assertEqual(result["status"], "success")
                return result["data"]
        except OSError:
            return None  # Listener not yet open.
        finally:
            connection.close()

    def _sample(self, selector, expected):
        def check():
            data = self._api("query", query=selector)
            if not data or not data["result"]:
                return False
            (sample,) = data["result"]
            return float(sample["value"][1]) == expected

        wait_for(check, f"{selector} = {expected}", timeout=12)

    def _rules(self):
        response = self._api("rules")
        return (
            {r["name"]: r for group in response["groups"] for r in group["rules"]}
            if response
            else {}
        )

    def _alert(self, name, expected, *, after=None):
        def check():
            rule = self._rules().get(name)
            if rule and rule["health"] == "ok" and rule["state"] == expected:
                if rule["lastEvaluation"] != after:
                    return rule
            return None

        rule = wait_for(check, f"{name} {expected}", timeout=15)
        if expected == "inactive":
            self.assertEqual(rule["alerts"], [])
        else:
            (alert,) = rule["alerts"]
            self.assertEqual(alert["state"], expected)
            self.assertEqual(alert["labels"]["job"], "infershuttle")
            self.assertEqual(alert["labels"]["model"], "chat")
            self.assertEqual(
                alert["labels"]["severity"], "warning" if name == _STALE else "critical"
            )
            if name == _STALE:
                self.assertEqual(alert["labels"]["pool"], "east")
        return rule["lastEvaluation"]

    def test_read_only_scrape_maintenance_outages_and_recovery(self):
        binary = Path(_BINARY)
        self.assertTrue(binary.is_absolute() and binary.is_file() and os.access(binary, os.X_OK))
        metrics_key = secrets.token_urlsafe(32)
        with (
            tempfile.TemporaryDirectory(prefix="di-prometheus-") as tmp,
            patch.dict(os.environ, DI_TEST_METRICS=metrics_key),
            LocalBackend("east") as backend,
            _Gateway([backend]) as gateway,
        ):
            self.assertEqual(gateway.request("/metrics").status, 401)
            self.assertEqual(gateway.request("/metrics", key=gateway.api_key).status, 401)
            self.assertEqual(gateway.request("/metrics", key=metrics_key).status, 200)
            self.assertEqual(gateway.request("/admin/status", key=metrics_key).status, 401)
            self.assertEqual(gateway.request("/v1/models", key=metrics_key).status, 401)
            folder = Path(tmp)
            credential = folder / "read-only.key"
            _credential(credential, secrets.token_urlsafe(32))
            names = _configure(folder, gateway.port, credential)
            with _server(binary, folder) as (self.proc, self.port):
                wait_for(lambda: self._api("status/buildinfo"), "Prometheus startup", timeout=35)
                up = 'up{job="infershuttle"}'
                self._sample(up, 0)
                (target,) = self._api("targets", state="active")["activeTargets"]
                self.assertEqual(target["scrapeUrl"], gateway.root_url + "/metrics")
                self.assertIn("401", target["lastError"])
                _credential(credential, metrics_key)
                self._sample(up, 1)
                self._sample('infershuttle_model_ready{model="chat"}', 1)
                self._sample('infershuttle_pool_metrics_fresh{pool="east"}', 1)

                def evaluated():
                    rules = self._rules()
                    return rules.keys() == names and all(
                        r["health"] == "ok" for r in rules.values()
                    )

                wait_for(evaluated, "all deployed alert rules evaluated", timeout=10)
                response = gateway.chat()
                self.assertEqual(response.status, 200)
                self.assertIn(b"data: [DONE]", response.body)
                self._sample('infershuttle_requests_total{model="chat",outcome="ok"}', 1)
                self._sample('infershuttle_tokens_total{model="chat",direction="completion"}', 3)

                # A deliberate gateway drain must not trigger a model outage page.
                self.assertEqual(
                    gateway.request("/admin/drain", key=gateway.admin_key, body={}).status, 200
                )
                self._sample("infershuttle_draining", 1)
                self._sample(
                    'infershuttle_admin_writes_total{scope="local",operation="drain",result="success"}',
                    1,
                )
                self._sample('infershuttle_model_ready{model="chat"}', 0)
                previous = self._alert(_NO_POOL, "inactive")
                self._alert(_NO_POOL, "inactive", after=previous)
                self.assertEqual(
                    gateway.request("/admin/resume", key=gateway.admin_key, body={}).status, 200
                )
                self._sample("infershuttle_draining", 0)
                self._sample('infershuttle_model_ready{model="chat"}', 1)

                # Missing load metrics must be observable without affecting availability.
                backend.update(metrics=False)
                self._alert(_STALE, "pending")
                self._alert(_STALE, "firing")
                self._sample("infershuttle_stale_pools", 1)
                self._sample('infershuttle_pool_ready{pool="east"}', 1)
                self._alert(_NO_POOL, "inactive")
                self.assertEqual(gateway.chat().status, 200)
                self._sample('infershuttle_attempts_total{pool="east",reason="fallback"}', 1)
                backend.update(metrics=True)
                self._sample("infershuttle_stale_pools", 0)
                self._alert(_STALE, "inactive")

                backend.update(healthy=False)
                self._alert(_NO_POOL, "pending")
                self._alert(_NO_POOL, "firing")
                self._sample('infershuttle_model_ready{model="chat"}', 0)
                self._sample(up, 1)
                self.assertEqual(gateway.chat().status, 503)
                self._sample(
                    'infershuttle_request_failures_total{model="chat",reason="no_capacity"}', 1
                )
                backend.update(healthy=True)
                self._sample('infershuttle_model_ready{model="chat"}', 1)
                self._alert(_NO_POOL, "inactive")
                self._alert(_STALE, "inactive")
                self._sample(up, 1)
                self.assertEqual(gateway.chat().status, 200)
                self._sample('infershuttle_requests_total{model="chat",outcome="ok"}', 3)
            self.assertEqual(self.proc.returncode, 0)
            self.assertFalse(metrics_key.encode() in (folder / "prometheus.log").read_bytes())
        self.assertFalse(folder.exists())
