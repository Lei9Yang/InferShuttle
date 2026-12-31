"""Deployment contracts. Helm tests render locally and never contact a cluster."""

import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deploy.container import lifecycle
from deploy.e2e import cluster
from deploy.helm import prepare_hpa

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy/helm/infershuttle"
HELM = shutil.which("helm")


class Versions(unittest.TestCase):
    @unittest.skipUnless(find_spec("yaml"), "install PyYAML to check published versions")
    def test_app_version_matches_chart_and_api(self):
        import yaml

        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        chart = yaml.safe_load((CHART / "Chart.yaml").read_text())
        api = yaml.safe_load((ROOT / "docs/platform/openapi.yaml").read_text())["info"]
        self.assertEqual(chart["appVersion"], project["version"])
        self.assertEqual(api["version"], project["version"])


class Handoff(unittest.TestCase):
    def setUp(self):
        self.deployment = {
            "metadata": {
                "namespace": "isolated",
                "name": "shuttle",
                "uid": "test",
                "resourceVersion": "1234",
                "generation": 3,
                "labels": {
                    "app.kubernetes.io/managed-by": "Helm",
                    "app.kubernetes.io/name": "infershuttle",
                    "app.kubernetes.io/instance": "shuttle",
                },
            },
            "spec": {"replicas": 2, "other": "do not copy"},
            "status": {
                "observedGeneration": 3,
                "updatedReplicas": 2,
                "availableReplicas": 2,
                "readyReplicas": 2,
                "replicas": 2,
            },
        }

    @patch.object(prepare_hpa.subprocess, "check_output")
    def test_replicas_only_with_version_and_dry_run(self, command):
        for apply in (False, True):
            obj = self.deployment
            field = {
                "manager": prepare_hpa.MANAGER,
                "fieldsV1": {"f:spec": {"f:replicas": {}}},
            }
            result = {**obj, "metadata": {**obj["metadata"], "managedFields": [field]}}
            command.side_effect = map(json.dumps, [obj, {"items": []}, result])
            n = prepare_hpa.prepare("cluster", "isolated", "shuttle", 2, apply=apply)
            self.assertEqual(n, 2)
            args, kwargs = command.call_args
            self.assertEqual("--dry-run=server" in args[0], not apply)
            self.assertNotIn("--force-conflicts", args[0])
            body = json.loads(kwargs["input"])
            self.assertEqual(body["spec"], {"replicas": 2})
            self.assertEqual(body["metadata"]["resourceVersion"], "1234")
            self.assertEqual(body["metadata"]["uid"], "test")

    @patch.object(prepare_hpa.subprocess, "check_output")
    def test_existing_hpa_stale_rollout_or_foreign_deployment(self, command):
        obj = self.deployment
        hpa = {"spec": {"scaleTargetRef": {"kind": "Deployment", "name": "shuttle"}}}
        command.side_effect = map(json.dumps, [obj, {"items": [hpa]}])
        with self.assertRaisesRegex(ValueError, "already targeted"):
            prepare_hpa.prepare("cluster", "isolated", "shuttle", 2, apply=True)
        self.assertEqual(command.call_count, 2)
        for ns, minimum in (("other", 2), ("isolated", 3)):
            with self.assertRaises(ValueError):
                prepare_hpa.replica_patch(obj, ns, "shuttle", minimum)
        obj["status"]["observedGeneration"] = 2
        with self.assertRaises(ValueError):
            prepare_hpa.replica_patch(obj, "isolated", "shuttle", 2)

    @patch.object(prepare_hpa.subprocess, "check_output")
    def test_does_not_report_success_without_ownership(self, command):
        obj = self.deployment
        command.side_effect = map(json.dumps, [obj, {"items": []}, obj])
        with self.assertRaisesRegex(ValueError, "not confirmed"):
            prepare_hpa.prepare("cluster", "isolated", "shuttle", 2)


class Lifecycle(unittest.TestCase):
    @patch("deploy.container.lifecycle.time.sleep")
    @patch("deploy.container.lifecycle.HTTPConnection")
    def test_live_is_anonymous_and_drain_never_prints_credentials(self, connection, sleep):
        conn = connection.return_value
        response = conn.getresponse.return_value.__enter__.return_value
        response.status = 200
        self.assertEqual(lifecycle.probe("live"), 0)
        connection.assert_called_once_with("127.0.0.1", 14000, timeout=2)
        conn.request.assert_called_once_with("GET", "/livez")
        sleep.assert_not_called()

        key = secrets.token_hex(24)
        err = io.StringIO()
        response.status = 302
        with patch.dict(os.environ, INFER_ADMIN_KEY=key), redirect_stderr(err):
            self.assertEqual(lifecycle.probe("drain"), 1)
        conn.request.assert_called_with(
            "POST", "/admin/drain", headers={"Authorization": "Bearer " + key}
        )
        self.assertNotIn(key, err.getvalue())
        self.assertEqual(conn.request.call_count, 2)
        sleep.assert_called_once_with(5)


def _lab(image="localhost/infershuttle:dev", redis_image="localhost/lab-redis:7.4"):
    return cluster.Lab(
        SimpleNamespace(context="kind-isolated", image=image, redis_image=redis_image)
    )


class DisposableCluster(unittest.TestCase):
    """Mock every Kubernetes call, including failure and cleanup paths."""

    @patch.object(cluster, "run", return_value="fixture-uid")
    def test_explicit_context_and_namespace_for_every_resource(self, run):
        lab = _lab()
        self.assertRegex(lab.ns, r"^infer-check-[a-f0-9]{12}$")

        def prepare():
            lab.fixtures()
            lab.install()

        with patch.object(lab, "check", side_effect=prepare), redirect_stdout(io.StringIO()):
            lab.execute()
        namespace = run.call_args_list[0].args[1]
        self.assertEqual(namespace["kind"], "Namespace")
        self.assertEqual(namespace["metadata"]["name"], lab.ns)
        self.assertEqual(
            namespace["metadata"]["labels"]["pod-security.kubernetes.io/enforce"], "restricted"
        )
        for call in run.call_args_list:
            command = call.args[0]
            flag = {"kubectl": "--context", "helm": "--kube-context"}[command[0]]
            self.assertEqual(command[1:5], [flag, "kind-isolated", "-n", lab.ns])
            if len(call.args) > 1 and call.args[1].get("kind") == "Pod":
                (container,) = call.args[1]["spec"]["containers"]
                self.assertEqual(container["imagePullPolicy"], "Never")
        self.assertEqual(run.call_args.args[0][5:8], ["delete", "namespace", lab.ns])

    def test_changed_namespace_uid_stops_cleanup(self):
        lab = _lab()
        with (
            patch.object(cluster, "run", side_effect=["original", "replacement"]) as run,
            patch.object(lab, "check"),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "identity changed"),
        ):
            lab.execute()
        self.assertFalse(any("delete" in call.args[0] for call in run.call_args_list))

    @patch.object(cluster.subprocess, "run")
    def test_secret_validation_error_never_repeats_the_input(self, command):
        marker = secrets.token_hex(24)
        command.return_value = subprocess.CompletedProcess([], 1, stderr=marker)
        with self.assertRaisesRegex(RuntimeError, "manifest rejected") as error:
            _lab().create({"kind": "Secret", "stringData": {"token": marker}})
        self.assertNotIn(marker, str(error.exception))
        self.assertNotIn(marker, " ".join(command.call_args.args[0]))
        self.assertIn(marker, command.call_args.kwargs["input"])


@unittest.skipUnless(HELM and find_spec("yaml"), "install Helm and PyYAML to test packaging")
class Chart(unittest.TestCase):
    def render(self, values=None, *, fail=False, gateway_api=False):
        import yaml

        command = [HELM, "template", "infershuttle", CHART, "--values", "-"]
        if gateway_api:
            command.extend(["--api-versions", "gateway.networking.k8s.io/v1/HTTPRoute"])
        result = subprocess.run(
            command,
            input=json.dumps(values or {}),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if fail:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        docs = list(yaml.safe_load_all(result.stdout))
        self.assertEqual(len(docs), len({doc["kind"] for doc in docs}))
        return {doc["kind"]: doc for doc in docs}

    def check_gateway(self, docs):
        if not find_spec("starlette") or not find_spec("httpx"):
            self.skipTest("install requirements/platform.txt for CLI validation")
        config = docs["ConfigMap"]["data"]["serve.toml"]
        template = docs["Deployment"]["spec"]["template"]
        names = [v["name"] for v in template["spec"]["containers"][0]["env"]]
        env = {name: secrets.token_hex(32) for name in names}
        if "INFER_REDIS_URL" in env:
            env["INFER_REDIS_URL"] = "redis://127.0.0.1:16379/15"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "serve.toml"
            path.write_text(config)
            check = subprocess.run(
                [ROOT / "di", "serve", "--config", path, "--check"],
                env={**os.environ, **env, "DI_PYTHON": sys.executable},
                capture_output=True,
                text=True,
                timeout=20,
            )
        for value in env.values():
            self.assertNotIn(value, check.stdout + check.stderr)
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_ci_cluster_uses_local_images_and_valid_helm_values(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/platform.yml").read_text())
        settings = workflow["jobs"]["kind"]["env"]
        lab = _lab(settings["GATEWAY_IMAGE"], settings["CACHE_IMAGE"])
        docs = self.render(lab.values)
        pod = docs["Deployment"]["spec"]["template"]["spec"]
        (gateway,) = pod["containers"]
        self.assertEqual(gateway["image"], settings["GATEWAY_IMAGE"])
        self.assertEqual(gateway["imagePullPolicy"], "Never")
        self.assertEqual(docs["Deployment"]["spec"]["replicas"], 2)
        (rule,) = docs["NetworkPolicy"]["spec"]["ingress"]
        (source,) = rule["from"]
        self.assertEqual(
            source["namespaceSelector"]["matchLabels"], {"kubernetes.io/metadata.name": lab.ns}
        )
        config = tomllib.loads(docs["ConfigMap"]["data"]["serve.toml"])
        self.assertTrue(config["server"]["shared_pools"])
        self.assertEqual(config["server"]["redis_namespace"], lab.ns)
        self.assertEqual(config["server"]["ready_policy"], "all")
        self.assertEqual({pool["model"] for pool in config["pools"]}, {"chat"})
        self.check_gateway(docs)

    def test_minimal_private_service_and_real_configuration(self):
        docs = self.render()
        self.assertEqual(set(docs), {"Deployment", "Service", "ConfigMap"})
        deployment = docs["Deployment"]["spec"]
        template = deployment["template"]
        pod = template["spec"]
        (gateway,) = pod["containers"]
        service = docs["Service"]["spec"]
        self.assertEqual(service["type"], "ClusterIP")
        self.assertEqual(service["selector"], template["metadata"]["labels"])
        self.assertEqual(service["ports"][0]["port"], 14000)
        self.assertEqual(service["ports"][0]["targetPort"], gateway["ports"][0]["name"])
        self.assertEqual(deployment["replicas"], 1)
        self.assertEqual(
            deployment["strategy"]["rollingUpdate"],
            {
                "maxUnavailable": 0,
                "maxSurge": 1,
            },
        )
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertTrue(pod["securityContext"]["runAsNonRoot"])
        self.assertEqual(pod["securityContext"]["seccompProfile"]["type"], "RuntimeDefault")
        self.assertEqual(
            gateway["securityContext"],
            {
                "readOnlyRootFilesystem": True,
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            },
        )
        self.assertNotIn("envFrom", gateway)
        self.assertEqual(gateway["livenessProbe"]["httpGet"]["path"], "/livez")
        self.assertEqual(gateway["readinessProbe"]["httpGet"]["path"], "/readyz")
        self.assertEqual(
            gateway["lifecycle"]["preStop"]["exec"]["command"],
            [
                "python",
                "lifecycle.py",
                "drain",
            ],
        )
        self.assertEqual(gateway["volumeMounts"][0]["mountPath"], "/etc/infershuttle/serve.toml")
        self.assertTrue(gateway["volumeMounts"][0]["readOnly"])
        raw = docs["ConfigMap"]["data"]["serve.toml"]
        config = tomllib.loads(raw)
        self.assertEqual(config["server"]["port"], gateway["ports"][0]["containerPort"])
        self.assertEqual(
            template["metadata"]["annotations"]["checksum/config"],
            hashlib.sha256(raw.encode()).hexdigest(),
        )
        self.assertGreaterEqual(
            pod["terminationGracePeriodSeconds"], config["server"]["shutdown_timeout_s"] + 10
        )
        self.check_gateway(docs)

    def test_multiple_tenants_upstreams_and_secret_references(self):
        tenants = [
            {"id": "first", "models": ["chat"], "key_env": "INFER_A", "rpm": 60},
            {"id": "second", "models": ["chat"], "key_env": "INFER_B", "tpm": 4096},
        ]
        pools = [
            {
                "id": name,
                "model": "chat",
                "upstream_model": "org/model",
                "adapter": "openai" if name == "west" else "litellm",
                "base_url": f"https://{name}:8000/v1",
                "api_key_env": "INFER_POOL_KEY",
                "metrics_url": f"http://{name}:8080/metrics",
                "namespace": "di-" + name,
                "token_capacity": 16384,
            }
            for name in ("west", "east")
        ]
        gateway = {
            "server": {"strategy": "load-aware", "max_queue": 20, "shutdown_timeout_s": 120},
            "tenants": tenants,
            "pools": pools,
            "models": [{"id": "chat", "max_output_tokens": 512}],
        }
        docs = self.render({"existingSecret": "site-credentials", "gateway": gateway})
        cfg = tomllib.loads(docs["ConfigMap"]["data"]["serve.toml"])
        self.assertEqual(cfg["pools"], pools)
        self.assertEqual(cfg["tenants"], tenants)
        self.assertEqual(cfg["models"], gateway["models"])
        pod = docs["Deployment"]["spec"]["template"]["spec"]
        self.assertEqual(pod["terminationGracePeriodSeconds"], 135)
        env = pod["containers"][0]["env"]
        self.assertCountEqual(
            [entry["name"] for entry in env],
            [
                "INFER_ADMIN_KEY",
                "INFER_METRICS_KEY",
                "INFER_A",
                "INFER_B",
                "INFER_POOL_KEY",
            ],
        )
        for entry in env:
            self.assertEqual(
                entry["valueFrom"]["secretKeyRef"],
                {
                    "name": "site-credentials",
                    "key": entry["name"],
                },
            )
        self.check_gateway(docs)

    def test_autoscaling_does_not_override_replica_count(self):
        digest = "sha256:" + "a" * 64
        docs = self.render(
            {
                "autoscaling": {"enabled": True, "minReplicas": 3, "maxReplicas": 6},
                "networkPolicy": {"enabled": True, "allowedNamespaces": ["apps", "monitoring"]},
                "tokenizerClaim": "model-tokenizers",
                "gateway": {
                    "models": [{"id": "chat", "tokenizer_file": "/tokenizers/model.json"}]
                },
                "image": {"digest": digest},
            }
        )
        dep = docs["Deployment"]["spec"]
        self.assertNotIn("replicas", dep)
        hpa = docs["HorizontalPodAutoscaler"]["spec"]
        self.assertEqual((hpa["minReplicas"], hpa["maxReplicas"]), (3, 6))
        self.assertEqual(hpa["scaleTargetRef"]["name"], docs["Deployment"]["metadata"]["name"])
        self.assertEqual(docs["PodDisruptionBudget"]["spec"]["selector"], dep["selector"])
        policy = docs["NetworkPolicy"]["spec"]
        self.assertEqual(policy["podSelector"], dep["selector"])
        self.assertEqual(len(policy["ingress"][0]["from"]), 2)
        pod = dep["template"]["spec"]
        self.assertTrue(pod["containers"][0]["image"].endswith("@" + digest))
        self.assertTrue(pod["volumes"][-1]["persistentVolumeClaim"]["readOnly"])

    def test_shared_quota_opt_in_and_revision_rollout(self):
        config = {
            "replicaCount": 2,
            "secretRevision": "2",
            "gateway": {
                "server": {
                    "redis_url_env": "INFER_REDIS_URL",
                    "redis_namespace": "test",
                }
            },
        }
        docs = self.render(config)
        self.assertIn("PodDisruptionBudget", docs)
        self.assertNotIn("HorizontalPodAutoscaler", docs)
        pod = docs["Deployment"]["spec"]["template"]
        self.assertEqual(pod["metadata"]["annotations"]["infershuttle.io/secret-revision"], "2")
        self.assertIn("INFER_REDIS_URL", [e["name"] for e in pod["spec"]["containers"][0]["env"]])
        self.assertNotIn("redis://", docs["ConfigMap"]["data"]["serve.toml"])
        self.check_gateway(docs)

    def test_optional_gateway_api_is_a_closed_allowlist(self):
        parent = {"name": "edge", "namespace": "gateways", "sectionName": "https"}
        route = {"enabled": True, "parentRef": parent, "hostname": "chat.example.org"}
        self.render({"httpRoute": route}, fail=True)
        for invalid in [
            {"enabled": True},
            {**route, "hostname": "*.example.org"},
            {**route, "paths": ["/admin"]},
            {**route, "parentRef": {"name": "edge"}},
        ]:
            self.render({"httpRoute": invalid}, fail=True, gateway_api=True)
        docs = self.render({"httpRoute": route}, gateway_api=True)
        self.assertEqual(set(docs), {"Service", "Deployment", "ConfigMap", "HTTPRoute"})
        spec = docs["HTTPRoute"]["spec"]
        self.assertEqual(spec["hostnames"], ["chat.example.org"])
        self.assertEqual(
            spec["parentRefs"],
            [{**parent, "group": "gateway.networking.k8s.io", "kind": "Gateway"}],
        )
        (rule,) = spec["rules"]
        self.assertEqual(set(rule), {"matches", "backendRefs"})
        self.assertEqual(
            rule["matches"],
            [
                {"path": {"type": "Exact", "value": path}}
                for path in ("/v1/models", "/v1/chat/completions")
            ],
        )
        self.assertEqual(
            rule["backendRefs"], [{"kind": "Service", "name": "infershuttle", "port": 14000}]
        )

    def test_shared_pool_coordination_requires_redis_and_per_pool_versions(self):
        pool = {"id": "a", "model": "chat", "upstream_model": "q", "base_url": "http://a/v1"}
        shared = {"shared_pools": True, "redis_url_env": "INFER_REDIS_URL"}
        versioned = {**pool, "version": "v1"}
        for gateway in [
            {"server": {"shared_pools": True}, "pools": [versioned]},
            {"server": shared, "pools": [versioned, {**pool, "id": "b"}]},
            {"server": shared, "pools": [{**pool, "version": "invalid/key"}]},
        ]:
            self.render({"gateway": gateway}, fail=True)
        docs = self.render({"gateway": {"server": shared, "pools": [versioned]}})
        config = tomllib.loads(docs["ConfigMap"]["data"]["serve.toml"])
        self.assertIs(config["server"]["shared_pools"], True)
        self.assertEqual(config["pools"][0]["version"], "v1")
        self.check_gateway(docs)

    def test_model_contract_settings_keep_boolean_and_integer_types(self):
        model = {"id": "chat", "contract": "qwen3-chat-v1"}
        pool = {
            "id": "a",
            "model": "chat",
            "upstream_model": "q",
            "base_url": "http://a/v1",
            "contract": model["contract"],
            "context_limit": 8192,
            "supports_tools": False,
        }
        docs = self.render({"gateway": {"models": [model], "pools": [pool]}})
        config = tomllib.loads(docs["ConfigMap"]["data"]["serve.toml"])
        self.assertEqual(config["models"][0], model)
        self.assertIs(config["pools"][0]["supports_tools"], False)
        self.assertEqual(config["pools"][0]["context_limit"], 8192)
        self.check_gateway(docs)
        for bad in [{"supports_tools": "false"}, {"context_limit": 0}, {"contract": "!"}]:
            self.render({"gateway": {"pools": [{**pool, **bad}]}}, fail=True)

    def test_bad_values_fail_before_any_cluster_access(self):
        pool = {"id": "a", "model": "chat", "upstream_model": "q", "base_url": "http://dynamo/v1"}
        for values in [
            {"gateway": {"pools": [pool, pool]}},
            {"gateway": {"pools": [{**pool, "adapter": "unknown"}]}},
            {"gateway": {"pools": [{**pool, "api_key_env": "INFER_API_KEY"}]}},
            {"gateway": {"pools": [{**pool, "base_url": "http://name:token@dynamo/v1"}]}},
            {"gateway": {"pools": [{**pool, "model": "missing"}]}},
            {"gateway": {"server": {"admin_key": "forbidden"}}},
            {"gateway": {"server": {"metrics_key_env": "INFER_ADMIN_KEY"}}},
            {"gateway": {"server": {"redis_url_env": "INFER_API_KEY"}}},
            {"gateway": {"models": [{"id": "chat", "tokenizer_file": "/tokenizers/a"}]}},
            {"gateway": {"models": [{"id": "chat", "max_output_tokens": 128}]}},
            {"autoscaling": {"enabled": True, "minReplicas": 4, "maxReplicas": 2}},
            {"networkPolicy": {"enabled": True}},
        ]:
            with self.subTest(values=values):
                self.render(values, fail=True)
