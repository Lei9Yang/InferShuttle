"""Exercise the documented two-gateway profile without touching its fixed ports."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.coordinator import isolated_redis
from benchmarks.drill.harness import ROOT, LocalGateway

CONFIG = ROOT / "configs/serve.fleet.toml"
ALIAS = "qwen3-0.6b"
MODEL = "Qwen/Qwen3-0.6B"
SERVER = os.getenv("INFERSHUTTLE_TEST_REDIS_SERVER")


class PairConfig(unittest.TestCase):
    def test_same_pool_layout_with_strict_shared_registration(self):
        original = tomllib.loads((ROOT / "configs/serve.toml").read_text())
        config = tomllib.loads(CONFIG.read_text())
        server = config["server"]
        self.assertEqual((server["host"], server["port"]), ("127.0.0.1", 14000))
        self.assertEqual(server["redis_registration"], "join")
        self.assertEqual(server["redis_url_env"], "INFER_REDIS_URL")
        self.assertTrue(server["shared_pools"])
        self.assertEqual(server["strategy"], "load-aware")
        self.assertEqual(config["models"], original["models"])
        self.assertEqual([(p["id"], p["slots"]) for p in config["pools"]], [("a", 16), ("b", 8)])
        for pool in config["pools"]:
            self.assertTrue(pool.pop("version"))
        self.assertEqual(config["pools"], original["pools"])
        (tenant,) = config["tenants"]
        self.assertEqual(tenant["models"], [ALIAS])
        self.assertEqual(tenant["max_concurrency"], 24)
        self.assertFalse(tenant.get("rpm") or tenant.get("tpm"))


def _local_config(backends, port):
    # Replace only addresses. All non-network settings come from the published file.
    text = CONFIG.read_text().replace("port = 14000", f"port = {port}")
    for old, backend in zip(tomllib.loads(text)["pools"], backends, strict=True):
        text = text.replace(old["base_url"], backend.base_url)
        text = text.replace(old["metrics_url"], backend.metrics_url)
    config = tomllib.loads(text)
    if config["server"]["port"] != port:
        raise AssertionError("Refusing to use a fixed gateway port")
    for row, backend in zip(config["pools"], backends, strict=True):
        if (row["base_url"], row["metrics_url"]) != (backend.base_url, backend.metrics_url):
            raise AssertionError("Refusing to contact a non-fixture backend")
    return text


class _PairGateway(LocalGateway):
    def _config(self, folder):
        return _local_config(self.backends, self.port)


@unittest.skipUnless(
    os.getenv("DI_LIVE") == "1" and SERVER,
    "set DI_LIVE=1 and INFERSHUTTLE_TEST_REDIS_SERVER for disposable loopback tests",
)
class PairCli(unittest.TestCase):
    def command(self, *args, as_json=True, expected=0):
        proc = subprocess.run(
            ["./di", *args], env=self.env, cwd=ROOT, capture_output=True, text=True, timeout=20
        )
        self.assertEqual(proc.returncode, expected, proc.stderr[:300])
        for key in ("INFER_ADMIN_KEY", "INFER_API_KEY", "INFER_REDIS_URL"):
            self.assertNotIn(self.env[key], proc.stdout + proc.stderr)
        return json.loads(proc.stdout) if as_json else proc.stdout

    def test_pair_from_bootstrap_to_preview_and_shutdown(self):
        _, database = self.enterContext(isolated_redis(SERVER))
        backends = [
            self.enterContext(LocalBackend(name, model=MODEL, slots=slots))
            for name, slots in (("a", 16), ("b", 8))
        ]
        self.env = dict(
            PATH=os.environ["PATH"],
            DI_PYTHON=sys.executable,
            INFER_API_KEY=secrets.token_hex(32),
            INFER_ADMIN_KEY=secrets.token_hex(32),
            INFER_REDIS_URL=database,
        )
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = folder / "shared.toml"
        # init-domain and --check never open a listener.
        path.write_text(_local_config(backends, 14000))
        self.assertIn(
            "2 pools", self.command("serve", "--config", path, "--check", as_json=False)
        )
        for backend in backends:
            check = self.command("verify-pool", "--config", path, "--pool", backend.name)
            self.assertEqual(check["status"], "pass")
        domain = self.command("init-domain", "--config", path)
        self.assertTrue(domain["created"])
        self.assertEqual(domain["mode"], "shared_pools")

        nodes = []
        for _ in range(2):
            gateway = _PairGateway(backends, extra_env={"INFER_REDIS_URL": database})
            gateway.api_key = self.env["INFER_API_KEY"]
            gateway.admin_key = self.env["INFER_ADMIN_KEY"]
            nodes.append(self.enterContext(gateway))
        left, right = nodes
        checked = self.command(
            "fleet-check",
            "--base-url",
            left.root_url,
            "--base-url",
            right.root_url,
            "--revision",
            domain["revision"],
        )
        self.assertEqual(checked["status"], "pass")
        for node in nodes:
            state = self.command("admin", "--base-url", node.root_url, "status")
            self.assertEqual(state["fleet"]["domain_id"], domain["domain_id"])
            self.assertEqual(state["effective_strategy"][ALIAS], "load-aware")
            self.assertEqual(
                {p: s["slots"] for p, s in state["pools"].items()}, {"a": 16, "b": 8}
            )
            smoke = self.command("smoke", "--base-url", node.base_url, "--model", ALIAS)
            self.assertTrue(smoke["ok"] and smoke["stream"]["done"])

        requests = sum(b.requests for b in backends)
        self.assertEqual(requests, 6)
        output = folder / "maintenance"
        options = [
            "resilience",
            "fleet-sweep",
            "--isolated-test",
            "--fleet-revision",
            checked["revision"],
            "--base-url",
            left.base_url,
            "--base-url",
            right.base_url,
            "--topology-id",
            "pair",
            "--pools",
            "a,b",
            "--model",
            ALIAS,
            "--source",
            "simulation",
            "--hardware",
            "test-fleet",
            "--config-id",
            "pair-load-aware-v1",
            "--max-inflight",
            "128",
            "--output",
            output,
        ]
        plan = self.command(
            *options, "--rates", "8,12,16,20,24", "--seeds", "1,2,3", "--requests", "96"
        )
        self.assertEqual(plan["total_attempts"], 4320)
        self.assertEqual(plan["total_phases"], 45)
        self.assertFalse(output.exists())
        self.assertEqual(sum(b.requests for b in backends), requests)

        # A smaller real exercise also checks that both request shapes can enter
        # both pools without a local tokenizer. Only simulation evidence is valid.
        self.command(
            *options,
            "--rates",
            "12",
            "--seeds",
            "1",
            "--requests",
            "16",
            "--min-requests",
            "16",
            "--min-per-workload",
            "2",
            "--min-goodput-fraction",
            "0.25",
            "--max-lag-ms",
            "1000",
            "--ttft-ms",
            "2000",
            "--tpot-ms",
            "1000",
            "--execute",
            as_json=False,
        )
        report = json.loads((output / "summary.json").read_text())
        self.assertTrue(report["matrix_complete"])
        self.assertIsNone(report["highest_verified_rate"])
        self.assertEqual(report["levels"][0]["observed"], 48)
        calls = sum(b.requests for b in backends)
        replay = self.command(
            "resilience",
            "sweep",
            "--plan",
            output / "plan.json",
            *sorted((output / "runs").glob("*.json")),
        )
        self.assertTrue(replay["matrix_complete"])
        self.assertEqual(replay["levels"], report["levels"])
        self.assertEqual(replay["min_goodput_fraction"], 0.25)
        self.assertEqual(len(replay["plan_sha256"]), 64)
        self.assertIsNone(replay["highest_verified_rate"])
        self.assertEqual(replay, report)
        precheck = self.command(
            "resilience",
            "precheck",
            "--batch",
            output,
            "--check-pool",
            "b",
            "--check-rate",
            "12",
            "--max-age-s",
            "600",
            "--base-url",
            left.root_url,
            "--base-url",
            right.root_url,
            expected=1,
        )
        self.assertEqual(precheck["reason"], "simulation")
        self.assertEqual(precheck["live"], "not_checked")
        self.assertIsNone(precheck["revision"])
        self.assertEqual(calls, sum(b.requests for b in backends))
        for node in nodes:
            status = self.command("admin", "--base-url", node.root_url, "fleet-status")
            self.assertFalse(any(p["draining"] for p in status["pools"].values()))
            stopped = self.command("admin", "--base-url", node.root_url, "drain", "--wait", "5")
            self.assertTrue(stopped["draining"])
            self.assertEqual(stopped["admission"]["active"], 0)
