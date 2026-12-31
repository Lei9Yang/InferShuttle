"""The CPU gateway and GPU service examples must agree without running a GPU."""

import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ROOT / "deploy/engines"
CHART = ROOT / "deploy/helm/infershuttle"
HELM = shutil.which("helm")


@unittest.skipUnless(find_spec("yaml"), "install PyYAML to check Kubernetes examples")
class EngineManifests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml

        resources = list(yaml.safe_load_all((ENGINES / "vllm.yaml").read_text()))
        cls.resources = {item["kind"]: item for item in resources}
        cls.deployment = cls.resources["Deployment"]["spec"]
        cls.pod = cls.deployment["template"]["spec"]
        (cls.engine,) = cls.pod["containers"]
        cls.env = {item["name"]: item for item in cls.engine["env"]}
        cls.lab = tomllib.loads((ROOT / "configs/lab.toml").read_text())["model"]

    def test_local_weights_and_gpu_budget(self):
        self.assertEqual(set(self.resources), {"Deployment", "Service", "NetworkPolicy"})
        self.assertEqual(self.deployment["replicas"], 1)
        self.assertEqual(self.deployment["strategy"]["type"], "Recreate")
        engine_requirements = (ROOT / "requirements/engine.txt").read_text()
        version = re.search(r"^vllm==(.+)$", engine_requirements, re.M)[1]
        prefix = f"vllm/vllm-openai:v{version}@sha256:"
        self.assertRegex(self.engine["image"], "^" + re.escape(prefix) + "[0-9a-f]{64}$")
        self.assertEqual(self.engine["command"], ["vllm", "serve"])
        args = self.engine["args"]
        self.assertEqual(args[0], "/models/qwen3")
        self.assertNotIn("--trust-remote-code", args)
        volumes = {v["name"]: v for v in self.pod["volumes"]}
        mounts = {v["name"]: v for v in self.engine["volumeMounts"]}
        self.assertEqual(mounts["model"]["mountPath"], args[0])
        self.assertTrue(mounts["model"]["readOnly"])
        claim = volumes["model"]["persistentVolumeClaim"]
        self.assertEqual(claim, {"claimName": "qwen3-0-6b", "readOnly": True})
        self.assertEqual(mounts["shm"]["mountPath"], "/dev/shm")
        self.assertEqual(volumes["shm"]["emptyDir"]["medium"], "Memory")
        self.assertEqual(self.env["HF_HUB_OFFLINE"]["value"], "1")
        self.assertEqual(self.env["TRANSFORMERS_OFFLINE"]["value"], "1")
        for key in ("requests", "limits"):
            budget = self.engine["resources"][key]
            self.assertEqual(budget["nvidia.com/gpu"], "1")
            self.assertTrue({"memory", "cpu", "ephemeral-storage"} <= budget.keys())
        for flag, expected in (
            ("--served-model-name", self.lab["name"]),
            ("--max-model-len", self.lab["max_model_len"]),
            ("--max-num-seqs", self.lab["max_num_seqs"]),
            ("--attention-backend", self.lab["attention_backend"]),
        ):
            self.assertEqual(args[args.index(flag) + 1], str(expected))
        self.assertGreater(
            self.pod["terminationGracePeriodSeconds"],
            int(args[args.index("--shutdown-timeout") + 1]),
        )

    def test_access_is_private_and_health_paths_match(self):
        service = self.resources["Service"]["spec"]
        policy = self.resources["NetworkPolicy"]["spec"]
        labels = self.deployment["template"]["metadata"]["labels"]
        self.assertEqual(self.deployment["selector"]["matchLabels"], labels)
        self.assertEqual(service["selector"], labels)
        self.assertEqual(policy["podSelector"]["matchLabels"], labels)
        self.assertEqual(service["type"], "ClusterIP")
        self.assertEqual(policy["egress"], [])
        self.assertIn("Egress", policy["policyTypes"])
        (ingress,) = policy["ingress"]
        (source,) = ingress["from"]
        self.assertEqual(
            source["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"], "inference"
        )
        self.assertEqual(
            source["podSelector"]["matchLabels"]["app.kubernetes.io/name"], "infershuttle"
        )
        (port,) = self.engine["ports"]
        self.assertEqual(ingress["ports"][0]["port"], port["containerPort"])
        self.assertEqual(service["ports"][0]["targetPort"], port["name"])
        for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
            self.assertEqual(
                self.engine[probe]["httpGet"], {"path": "/health", "port": port["name"]}
            )
        self.assertFalse(self.pod["automountServiceAccountToken"])
        self.assertTrue(self.pod["securityContext"]["runAsNonRoot"])
        self.assertTrue(self.engine["securityContext"]["readOnlyRootFilesystem"])
        self.assertFalse(self.engine["securityContext"]["allowPrivilegeEscalation"])
        self.assertEqual(self.engine["securityContext"]["capabilities"]["drop"], ["ALL"])
        self.assertEqual(
            self.env["VLLM_API_KEY"]["valueFrom"]["secretKeyRef"],
            {"name": "vllm-credentials", "key": "INFER_VLLM_KEY"},
        )

    @unittest.skipUnless(
        HELM and find_spec("starlette"), "install Helm and platform dependencies"
    )
    def test_each_overlay_passes_the_real_gateway_check(self):
        import yaml

        for engine in ("vllm", "dynamo"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                manifest = subprocess.check_output(
                    [
                        HELM,
                        "template",
                        "infershuttle",
                        CHART,
                        "-n",
                        "inference",
                        "-f",
                        ENGINES / f"values-{engine}.yaml",
                    ],
                    text=True,
                    timeout=15,
                )
                docs = {obj["kind"]: obj for obj in yaml.safe_load_all(manifest)}
                self.assertEqual(set(docs), {"ConfigMap", "Deployment", "Service"})
                raw = docs["ConfigMap"]["data"]["serve.toml"]
                config = tomllib.loads(raw)
                (model,) = config["models"]
                (pool,) = config["pools"]
                self.assertEqual(model["id"], pool["model"])
                self.assertEqual(model["contract"], pool["contract"])
                self.assertEqual(model["max_model_len"], pool["context_limit"])
                self.assertEqual(pool["upstream_model"], self.lab["name"])
                self.assertEqual(model["max_model_len"], self.lab["max_model_len"])
                self.assertEqual(pool["slots"], self.lab["max_num_seqs"])
                if engine == "vllm":
                    service = self.resources["Service"]
                    host = service["metadata"]["name"]
                    port = service["spec"]["ports"][0]["port"]
                    url = f"http://{host}.gpu.svc:{port}"
                    self.assertEqual(pool["base_url"], url + "/v1")
                    self.assertEqual(pool["metrics_url"], url + "/metrics")
                    ref = self.env["VLLM_API_KEY"]["valueFrom"]["secretKeyRef"]
                    self.assertEqual(pool["api_key_env"], ref["key"])
                else:
                    self.assertEqual(pool["base_url"], "http://vllm-agg-frontend.gpu.svc:8000/v1")
                    self.assertNotIn("metrics_url", pool)
                (gateway,) = docs["Deployment"]["spec"]["template"]["spec"]["containers"]
                values = {item["name"]: secrets.token_hex(32) for item in gateway["env"]}
                path = Path(tmp) / "serve.toml"
                path.write_text(raw)
                check = subprocess.run(
                    [ROOT / "di", "serve", "--config", path, "--check"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    env={**os.environ, **values, "DI_PYTHON": sys.executable},
                )
                self.assertEqual(check.returncode, 0, check.stderr)
                for value in values.values():
                    self.assertNotIn(value, raw + check.stdout + check.stderr)
