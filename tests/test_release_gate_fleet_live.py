"""Two temporary gateways and simulated backends. Never relabel this as inference."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.capacity import summarize
from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT
from benchmarks.release_gate import scope
from benchmarks.resilience import analyze_fleet
from tests.test_platform_fleet_live import Gateway
from tests.test_platform_quota_live import _SERVER, _isolated_redis

PLAN = """schema = 1
baseline = "baseline"
candidate = "candidate"
model = "chat"
hardware = "cpu"
pools = ["a", "b"]
changes = ["gateway"]
gateway_scope = "fleet"
gateway_count = 2
topology_id = "pair"
rates = [12,12]
withdrawal_rate = 12
[workload]
requests = 16
[policy]
min_requests = 16
min_per_workload = 2
max_lag_ms = 1000
ttft_ms = 2000
tpot_ms = 1000
"""


@unittest.skipUnless(os.getenv("DI_LIVE") == "1" and _SERVER, "requires isolated loopback tests")
class SimulationPreflight(unittest.TestCase):
    def test_full_cli_capture_replay_and_refusal(self):
        _, url = self.enterContext(_isolated_redis(_SERVER))
        self.enterContext(patch.dict(os.environ, INFER_REDIS_URL=url))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        a, b = [self.enterContext(LocalBackend(name, slots=2)) for name in ("a", "b")]
        nodes = [self.enterContext(Gateway([a, b])) for _ in range(2)]
        env = {"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable}
        targets, admins = [], []
        for i, node in enumerate(nodes):
            env[f"API_{i}"], env[f"ADMIN_{i}"] = node.api_key, node.admin_key
            targets.extend(("--base-url", node.base_url, "--key-env", f"API_{i}"))
            admins.extend(("--admin-key-env", f"ADMIN_{i}"))

        def run(*args, expected=0):
            result = subprocess.run(
                ["./di", *args],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, expected, result.stderr)
            return result.stdout

        common = [
            *targets,
            "--topology-id",
            "pair",
            "--source",
            "simulation",
            "--model",
            "chat",
            "--hardware",
            "cpu",
            "--requests",
            "16",
            "--min-requests",
            "16",
            "--max-lag-ms",
            "1000",
            "--ttft-ms",
            "2000",
            "--tpot-ms",
            "1000",
        ]
        for side in ("baseline", "candidate"):
            run(
                "capacity",
                "run",
                *common,
                "--config-id",
                side,
                "--pool",
                "all",
                "--rates",
                "12,12",
                "--out",
                folder / side,
            )
        run(
            "resilience",
            "fleet",
            "--isolated-test",
            *common,
            *admins,
            "--pools",
            "a,b",
            "--config-id",
            "candidate",
            "--fleet-revision",
            nodes[0].admin("fleet-status")["revision"],
            "--min-per-workload",
            "2",
            "--rate",
            "12",
            "--output",
            folder / "resilience.json",
        )
        self.assertEqual(a.requests + b.requests, 16 * 7)

        path = folder / "release.toml"
        path.write_text(PLAN)
        result = json.loads(
            run(
                "release-gate",
                "preflight",
                "--plan",
                path,
                "--candidate",
                "candidate",
                "--json",
                expected=2,
            )
        )
        self.assertEqual(result["status"], "inconclusive")
        for check in result["checks"]:
            self.assertIn("inference", " ".join(check["missing"]))

        # Independently verify the real HTTP receipts without changing the source.
        plan, observed = result["plan"], {}
        for side in ("baseline", "candidate", "resilience"):
            if side == "resilience":
                bundle = json.loads((folder / "resilience.json").read_text())
                rows = bundle["rows"]
                report = analyze_fleet(bundle)
                self.assertEqual(report["inference_gate"], "unknown")
                self.assertEqual(report["status"], "measured")
                windows = list(report["windows"].values())
            else:
                lines = (folder / side / "samples.jsonl").read_text().splitlines()
                rows = [json.loads(line) for line in lines]
                windows = summarize(rows, min_requests=16)["windows"]
            scope.verify_rows(rows, plan)
            self.assertEqual(len(windows), 3 if side == "resilience" else 2)
            for window in windows:
                scope.verify_instance_set(window, plan, side, observed)
        self.assertEqual(len(set(observed["gateway_instances"]["candidate"].values())), 2)
