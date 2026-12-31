"""Check both provisioning outputs and optionally query through a real local Grafana."""

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import HOST, ROOT, wait_for
from deploy.observability import dashboard
from tests.test_platform_prometheus_live import _configure, _credential, _Gateway, _server

PROM = os.getenv("INFERSHUTTLE_TEST_PROMETHEUS")
GRAFANA = os.getenv("INFERSHUTTLE_TEST_GRAFANA_HOME")
UID = "prom-infershuttle"


class Render(unittest.TestCase):
    def test_cli_configmap_and_file_are_identical(self):
        cmd = [sys.executable, "-B", str(Path(dashboard.__file__)), "--prometheus-uid", UID]
        doc = json.loads(subprocess.check_output(cmd, cwd=ROOT))
        self.assertNotIn("__inputs", doc)
        self.assertNotIn("DS_PROMETHEUS", json.dumps(doc))
        self.assertEqual(doc["templating"]["list"][0]["datasource"]["uid"], UID)
        self.assertIn("$__rate_interval", json.dumps(doc))
        bundled = json.loads(
            subprocess.check_output([*cmd, "--configmap", "di-panels"], cwd=ROOT)
        )
        self.assertEqual(bundled["metadata"]["labels"], {"grafana_dashboard": "1"})
        self.assertEqual(json.loads(bundled["data"]["infershuttle.json"]), doc)

    def test_only_explicit_identifiers(self):
        for arg in ("", "../path", "name:80", "https://host", "x" * 41):
            with self.assertRaises(ValueError):
                dashboard.render(arg)
        with self.assertRaises(ValueError):
            dashboard.render(UID, "A/B")


@contextmanager
def grafana(folder, prometheus_port):
    import yaml

    home = Path(GRAFANA)
    binary = home / "bin/grafana"
    if not home.is_absolute() or not binary.is_file():
        raise ValueError("Expected an absolute path to a standalone Grafana distribution")
    provisioning = folder / "provisioning"
    dashboards = folder / "boards"
    dashboards.mkdir()
    for category in ("datasources", "dashboards", "alerting", "plugins", "access-control"):
        (provisioning / category).mkdir(parents=True)
    (dashboards / "infershuttle.json").write_text(json.dumps(dashboard.render(UID)))
    datasource = {
        "name": "prom",
        "uid": UID,
        "type": "prometheus",
        "url": f"http://{HOST}:{prometheus_port}",
        "access": "proxy",
        "isDefault": True,
        # Use one-second steps with the fixture's 500 ms scrapes. Grafana's default
        # 15-second alignment can place an instant query before the first request.
        "jsonData": {"timeInterval": "1s"},
    }
    provider = {"name": "serving", "type": "file", "options": {"path": str(dashboards)}}
    for category, data in (
        ("datasources", {"datasources": [datasource]}),
        ("dashboards", {"providers": [provider]}),
    ):
        (provisioning / category / "test.yaml").write_text(
            yaml.safe_dump({"apiVersion": 1, **data})
        )
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    password = secrets.token_hex(32)
    env = {
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "GOMAXPROCS": "2",
        "NO_PROXY": HOST,
        "GF_SERVER_HTTP_ADDR": HOST,
        "GF_SERVER_HTTP_PORT": str(port),
        "GF_SECURITY_ADMIN_PASSWORD": password,
        "GF_SECURITY_SECRET_KEY": secrets.token_hex(32),
        "GF_ANALYTICS_REPORTING_ENABLED": "false",
        "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false",
        "GF_PLUGINS_PREINSTALL_DISABLED": "true",
        "GF_PLUGINS_PLUGIN_ADMIN_ENABLED": "false",
        "GF_LOG_MODE": "console",
        "GF_PATHS_PROVISIONING": str(provisioning),
        "GF_PATHS_LOGS": str(folder / "logs"),
        "GF_PATHS_DATA": str(folder / "data"),
        "GF_PATHS_PLUGINS": str(folder / "plugins"),
    }
    with (folder / "grafana.log").open("wb") as log:
        proc = subprocess.Popen(
            [str(binary), "server", "--homepath", str(home)],
            env=env,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(
                base_url=f"http://{HOST}:{port}",
                trust_env=False,
                timeout=6,
                auth=("admin", password),
            ) as api:

                def started():
                    if proc.poll() is not None:
                        raise AssertionError(f"Test Grafana exited with code {proc.returncode}")
                    try:
                        response = api.get("/api/health", auth=None)
                        return (
                            response.status_code == 200
                            and response.json().get("database") == "ok"
                        )
                    except httpx.HTTPError:
                        return False

                wait_for(started, "isolated Grafana startup", timeout=60)
                yield api
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


@unittest.skipUnless(
    os.getenv("DI_LIVE") == "1" and PROM and GRAFANA, "requires isolated Grafana and Prometheus"
)
class LiveDashboard(unittest.TestCase):
    def test_file_provisioning_and_panel_queries(self):
        token = secrets.token_urlsafe(32)
        with (
            tempfile.TemporaryDirectory(prefix="di-panels-") as tmp,
            patch.dict(os.environ, DI_TEST_METRICS=token),
            LocalBackend("east") as east,
            _Gateway([east]) as gateway,
        ):
            folder = Path(tmp)
            credential = folder / "metrics.token"
            _credential(credential, token)
            _configure(folder, gateway.port, credential)
            with _server(Path(PROM), folder) as (_, port), grafana(folder, port) as client:
                uid = dashboard.render(UID)["uid"]
                fetched = client.get("/api/dashboards/uid/" + uid)
                self.assertEqual(fetched.status_code, 200)
                installed = fetched.json()["dashboard"]
                self.assertEqual(len(installed["panels"]), len(dashboard.render(UID)["panels"]))
                queries = []
                for panel in installed["panels"]:
                    for target in panel["targets"]:
                        expr = (
                            target["expr"]
                            .replace("$__rate_interval", "30s")
                            .replace("$model", ".*")
                            .replace("$instance", ".*")
                        )
                        self.assertNotIn("$", expr)
                        self.assertEqual(target["datasource"]["uid"], UID)
                        queries.append(
                            {
                                "refId": f"Q{len(queries)}",
                                "datasource": target["datasource"],
                                "expr": expr,
                                "range": False,
                                "instant": True,
                                "intervalMs": 1000,
                            }
                        )
                count = sum(len(p["targets"]) for p in dashboard.render(UID)["panels"])
                self.assertEqual(len(queries), count)

                def fetch(batch):
                    result = client.post(
                        "/api/ds/query", json={"queries": batch, "from": "now-2m", "to": "now"}
                    )
                    self.assertEqual(result.status_code, 200)
                    rows = result.json()["results"]
                    self.assertEqual(set(rows), {q["refId"] for q in batch})
                    self.assertTrue(all(not row.get("error") for row in rows.values()))
                    return rows

                def sample():
                    # Before two samples have been scraped a successful query can
                    # contain an empty frame. A missing value is distinct from zero.
                    time.sleep(0.25)
                    for frame in fetch(queries[:1])["Q0"]["frames"]:
                        columns = frame["data"]["values"]
                        if len(columns) >= 2 and columns[1]:
                            return columns[1][0]
                    return None

                self.assertEqual(gateway.chat().status, 200)
                wait_for(lambda: sample() is not None, "first request rate sample", timeout=25)
                for _ in range(3):
                    self.assertEqual(gateway.chat().status, 200)
                wait_for(lambda: (sample() or 0) > 0, "nonzero request rate", timeout=20)
                rows = fetch(queries)
                # First panel plots completed requests per second.
                self.assertGreater(rows["Q0"]["frames"][0]["data"]["values"][1][0], 0)
