"""Offline Helm and gateway checks for overlapping tenant credentials."""

import hashlib
import json
import os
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
CHART = ROOT / "deploy/helm/infershuttle"
HELM = shutil.which("helm")
OLD, NEW = "INFER_ALPHA", "INFER_ALPHA_NEXT"
ALPHA = {"id": "alpha", "models": ["chat"], "key_env": OLD, "rpm": 15}
BETA = {
    "id": "beta",
    "models": ["chat"],
    "key_env": "INFER_BETA",
    "secondary_key_env": "INFER_BETA_NEXT",
}
RESERVED = {"INFER_ADMIN_KEY", "INFER_OBSERVE", "INFER_DATABASE", "INFER_UPSTREAM"}


@unittest.skipUnless(HELM and find_spec("yaml"), "install Helm and PyYAML to test rotation")
class TenantRotation(unittest.TestCase):
    def render(self, tenants, *, reject=False):
        import yaml

        values = {
            "existingSecret": "site-keys",
            "gateway": {
                "server": {"metrics_key_env": "INFER_OBSERVE", "redis_url_env": "INFER_DATABASE"},
                "tenants": tenants,
                "pools": [
                    {
                        "id": "a",
                        "model": "chat",
                        "upstream_model": "example",
                        "base_url": "http://pool:8000/v1",
                        "api_key_env": "INFER_UPSTREAM",
                    }
                ],
            },
        }
        result = subprocess.run(
            [HELM, "template", "rotation", CHART, "-f", "-"],
            input=json.dumps(values),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if reject:
            self.assertNotEqual(result.returncode, 0)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        docs = {d["kind"]: d for d in yaml.safe_load_all(result.stdout)}
        self.assertNotIn("Secret", docs)
        raw = docs["ConfigMap"]["data"]["serve.toml"]
        self.assertEqual(tomllib.loads(raw)["tenants"], tenants)
        pod = docs["Deployment"]["spec"]["template"]
        checksum = pod["metadata"]["annotations"]["checksum/config"]
        self.assertEqual(checksum, hashlib.sha256(raw.encode()).hexdigest())
        (gateway,) = pod["spec"]["containers"]
        self.assertNotIn("envFrom", gateway)
        names = RESERVED | {t["key_env"] for t in tenants}
        names.update(t["secondary_key_env"] for t in tenants if "secondary_key_env" in t)
        self.assertCountEqual(
            gateway["env"],
            [
                {"name": name, "valueFrom": {"secretKeyRef": {"name": "site-keys", "key": name}}}
                for name in names
            ],
        )
        return raw, checksum, names

    def test_add_promote_remove_and_rollback(self):
        before = self.render([ALPHA])
        self.assertNotIn("secondary_key_env", before[0])
        overlap = self.render([{**ALPHA, "secondary_key_env": NEW}])
        promoted = self.render([{**ALPHA, "key_env": NEW, "secondary_key_env": OLD}])
        retired = self.render([{**ALPHA, "key_env": NEW}])
        self.assertEqual(len({stage[1] for stage in (before, overlap, promoted, retired)}), 4)
        self.assertEqual(overlap[2], promoted[2])
        self.assertNotIn(OLD, retired[2])
        self.assertEqual(before, self.render([ALPHA]))

    def test_secondary_uses_the_primary_schema(self):
        schema = json.loads((CHART / "values.schema.json").read_text())
        gateway = schema["properties"]["gateway"]["properties"]
        fields = gateway["tenants"]["items"]["properties"]
        self.assertEqual(fields["key_env"], fields["secondary_key_env"])
        for invalid in (False, [], "", "OTHER_KEY", "INFER_lower", "INFER_" + "A" * 123):
            with self.subTest(invalid=invalid):
                self.render([{**ALPHA, "secondary_key_env": invalid}], reject=True)

    def test_names_cannot_collide_regardless_of_tenant_order(self):
        self.render([{**ALPHA, "secondary_key_env": NEW}, BETA])
        for key in RESERVED | {OLD, BETA["key_env"], BETA["secondary_key_env"]}:
            rotating = {**ALPHA, "secondary_key_env": key}
            for tenants in ([rotating, BETA], [BETA, rotating]):
                with self.subTest(conflict=key, first=tenants[0]["id"]):
                    self.render(tenants, reject=True)

    @unittest.skipUnless(
        find_spec("starlette") and find_spec("httpx"), "install platform dependencies"
    )
    def test_gateway_rejects_missing_or_reused_secret_values(self):
        raw, _, names = self.render([{**ALPHA, "secondary_key_env": NEW}, BETA])
        keys = {key: secrets.token_hex(32) for key in names}
        keys["INFER_DATABASE"] = "redis://127.0.0.1:16379/15"
        clean = {key: value for key, value in os.environ.items() if not key.startswith("INFER_")}
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "serve.toml"
            config.write_text(raw)
            for source in (NEW, None, *sorted(names - {NEW})):
                with self.subTest(source=source):
                    env = {**clean, **keys, "DI_PYTHON": sys.executable}
                    if source is None:
                        del env[NEW]
                    else:
                        env[NEW] = keys[source]
                    check = subprocess.run(
                        [ROOT / "di", "serve", "--config", config, "--check"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(check.returncode == 0, source == NEW)
                    for value in keys.values():
                        self.assertNotIn(value, raw + check.stdout + check.stderr)
