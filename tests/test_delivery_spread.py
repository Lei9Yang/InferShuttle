"""Render hostname placement and Service traffic preferences offline."""

import json
import shutil
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path

CHART = Path(__file__).resolve().parents[1] / "deploy/helm/infershuttle"
HELM = shutil.which("helm")
STRICT = {"topologySpread": {"enabled": True}}
FIXED = {**STRICT, "replicaCount": 2}
SCALED = {**STRICT, "autoscaling": {"enabled": True, "minReplicas": 3}}
SELECTOR = {
    "matchLabels": {
        "app.kubernetes.io/name": "infershuttle",
        "app.kubernetes.io/instance": "edge",
    }
}
HOST = "kubernetes.io/hostname"


@unittest.skipUnless(HELM and find_spec("yaml"), "install Helm and PyYAML to test placement")
class HostnameSpread(unittest.TestCase):
    def render(self, version, values, *, error=None):
        import yaml

        result = subprocess.run(
            [HELM, "template", "edge", CHART, "--kube-version", version, "-f", "-"],
            input=json.dumps(values),
            text=True,
            capture_output=True,
            timeout=15,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        docs = {doc["kind"]: doc for doc in yaml.safe_load_all(result.stdout)}
        deployment = docs["Deployment"]["spec"]
        self.assertEqual(deployment["selector"], SELECTOR)
        self.assertEqual(deployment["template"]["metadata"]["labels"], SELECTOR["matchLabels"])
        self.assertEqual(
            deployment["strategy"],
            {
                "type": "RollingUpdate",
                "rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1},
            },
        )
        pod = deployment["template"]["spec"]
        affinity = pod["affinity"]["podAntiAffinity"]
        self.assertNotIn("requiredDuringSchedulingIgnoredDuringExecution", affinity)
        (soft,) = affinity["preferredDuringSchedulingIgnoredDuringExecution"]
        self.assertEqual(
            soft["podAffinityTerm"], {"topologyKey": HOST, "labelSelector": SELECTOR}
        )
        return docs, deployment, pod

    def test_soft_default_across_supported_versions(self):
        for version in ("1.27.0", "1.32.0", "1.36.0"):
            with self.subTest(version=version):
                docs, deployment, pod = self.render(version, {})
                self.assertNotIn("topologySpreadConstraints", pod)
                self.assertNotIn("PodDisruptionBudget", docs)
                self.assertEqual(deployment["replicas"], 1)
        _, _, pod = self.render(
            "1.27.0", {"replicaCount": 2, "topologySpread": {"enabled": False}}
        )
        self.assertNotIn("topologySpreadConstraints", pod)

    def test_strict_scope_is_per_release_and_revision_with_fixed_or_scaled_replicas(self):
        for version in ("1.30.0", "1.32.0", "1.36.0"):
            for values in (FIXED, {**FIXED, "replicaCount": 3}, SCALED):
                with self.subTest(version=version, values=values):
                    docs, deployment, pod = self.render(version, values)
                    self.assertEqual(
                        pod["topologySpreadConstraints"],
                        [
                            {
                                "topologyKey": HOST,
                                "maxSkew": 1,
                                "minDomains": 2,
                                "whenUnsatisfiable": "DoNotSchedule",
                                "nodeTaintsPolicy": "Honor",
                                "labelSelector": SELECTOR,
                                "matchLabelKeys": ["pod-template-hash"],
                            }
                        ],
                    )
                    self.assertEqual(
                        docs["PodDisruptionBudget"]["spec"],
                        {
                            "maxUnavailable": 1,
                            "selector": SELECTOR,
                        },
                    )
                    if "autoscaling" in values:
                        self.assertNotIn("replicas", deployment)
                        hpa = docs["HorizontalPodAutoscaler"]["spec"]
                        self.assertEqual(hpa["minReplicas"], 3)
                        self.assertEqual(hpa["scaleTargetRef"]["name"], "edge")
                    else:
                        self.assertEqual(deployment["replicas"], values["replicaCount"])
                        self.assertNotIn("HorizontalPodAutoscaler", docs)

    def test_strict_mode_needs_a_supported_scheduler_and_minimum_of_two(self):
        for version in ("1.27.0", "1.29.9"):
            for values in (FIXED, SCALED):
                with self.subTest(version=version, values=values):
                    self.render(version, values, error="Kubernetes 1.30")
        self.render("1.32.0", STRICT, error="at least two replicas")
        self.render(
            "1.32.0",
            {**FIXED, "autoscaling": {"enabled": True, "minReplicas": 1}},
            error="minReplicas",
        )

    def test_schema_accepts_only_the_boolean_switch(self):
        for invalid in (
            True,
            {"enabled": "false"},
            {"enabled": 1},
            {"enabled": True, "maxSkew": 2},
        ):
            with self.subTest(invalid=invalid):
                self.render(
                    "1.36.0", {**FIXED, "topologySpread": invalid}, error="topologySpread"
                )

    def test_empty_service_preference_keeps_the_proxy_default(self):
        for version in ("1.27.0", "1.34.0", "1.36.0"):
            with self.subTest(version=version):
                default, _, _ = self.render(version, {})
                empty, _, _ = self.render(version, {"service": {"trafficDistribution": ""}})
                self.assertEqual(default, empty)
                service = default["Service"]["spec"]
                self.assertEqual(service["type"], "ClusterIP")
                for field in (
                    "trafficDistribution",
                    "internalTrafficPolicy",
                    "externalTrafficPolicy",
                ):
                    self.assertNotIn(field, service)

    def test_only_the_service_changes_when_preferring_nearby_endpoints(self):
        for version, base in (("1.35.0", {}), ("1.36.0", SCALED), ("1.37.4+k3s1", FIXED)):
            default, _, _ = self.render(version, base)
            for preference in ("PreferSameNode", "PreferSameZone"):
                with self.subTest(version=version, preference=preference):
                    values = {**base, "service": {"trafficDistribution": preference}}
                    changed, _, _ = self.render(version, values)
                    self.assertEqual(
                        changed["Service"]["spec"].pop("trafficDistribution"), preference
                    )
                    self.assertEqual(changed, default)

    def test_unsupported_service_preferences_fail_during_rendering(self):
        for version in ("1.27.0", "1.34.9"):
            for preference in ("PreferSameNode", "PreferSameZone"):
                with self.subTest(version=version, preference=preference):
                    values = {"service": {"trafficDistribution": preference}}
                    self.render(version, values, error="Kubernetes 1.35")
        for value in ("Local", "PreferClose", "preferSameNode", "Cluster", False, 1):
            with self.subTest(value=value):
                self.render(
                    "1.36.0",
                    {"service": {"trafficDistribution": value}},
                    error="trafficDistribution",
                )
        self.render(
            "1.36.0",
            {"service": {"internalTrafficPolicy": "Local"}},
            error="internalTrafficPolicy",
        )
