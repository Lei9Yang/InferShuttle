"""Render named operator scopes and check the resulting configuration offline."""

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
VIEWER = {"id": "audit", "role": "viewer", "key_env": "INFER_AUDIT_KEY"}
MAINTAINER = {
    "id": "team.1_A",
    "role": "maintainer",
    "key_env": "INFER_ONCALL_KEY",
    "pools": ["north"],
}
ADMIN = {"id": "lead", "role": "admin", "key_env": "INFER_LEAD_KEY"}
OPERATORS = [VIEWER, MAINTAINER, ADMIN]
RESERVED = {
    "INFER_ADMIN_KEY",
    "INFER_METRICS_KEY",
    "INFER_REDIS_URL",
    "INFER_API_KEY",
    "INFER_API_NEXT",
    "INFER_NORTH_KEY",
    "INFER_SOUTH_KEY",
}


@unittest.skipUnless(HELM and find_spec("yaml"), "install Helm and PyYAML to test operators")
class OperatorDelivery(unittest.TestCase):
    def render(self, operators=None, *, reject=False):
        import yaml

        gateway = {
            "server": {"redis_url_env": "INFER_REDIS_URL"},
            "tenants": [
                {
                    "id": "alpha",
                    "models": ["chat"],
                    "key_env": "INFER_API_KEY",
                    "secondary_key_env": "INFER_API_NEXT",
                }
            ],
            "pools": [
                {
                    "id": name,
                    "model": "chat",
                    "upstream_model": "example",
                    "base_url": f"http://{name}:8000/v1",
                    "api_key_env": f"INFER_{name.upper()}_KEY",
                }
                for name in ("north", "south")
            ],
        }
        if operators is not None:
            gateway["operators"] = operators
        result = subprocess.run(
            [HELM, "template", "ops", CHART, "-f", "-"],
            input=json.dumps({"existingSecret": "site-keys", "gateway": gateway}),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if reject:
            self.assertNotEqual(result.returncode, 0)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        docs = {doc["kind"]: doc for doc in yaml.safe_load_all(result.stdout)}
        self.assertNotIn("Secret", docs)
        raw = docs["ConfigMap"]["data"]["serve.toml"]
        config = tomllib.loads(raw)
        if operators:
            self.assertEqual(config["operators"], operators)
        else:
            self.assertNotIn("operators", config)
        pod = docs["Deployment"]["spec"]["template"]
        checksum = pod["metadata"]["annotations"]["checksum/config"]
        self.assertEqual(checksum, hashlib.sha256(raw.encode()).hexdigest())
        (container,) = pod["spec"]["containers"]
        self.assertNotIn("envFrom", container)
        names = RESERVED | {op["key_env"] for op in operators or []}
        self.assertCountEqual(
            container["env"],
            [
                {"name": name, "valueFrom": {"secretKeyRef": {"name": "site-keys", "key": name}}}
                for name in names
            ],
        )
        return raw, checksum, names

    def test_opt_in_scope_change_and_removal_roll_pods(self):
        before = self.render()
        enabled = self.render(OPERATORS)
        expanded = self.render([VIEWER, {**MAINTAINER, "pools": ["north", "south"]}, ADMIN])
        self.assertEqual(enabled[2], expanded[2])
        self.assertEqual(len({before[1], enabled[1], expanded[1]}), 3)
        self.assertEqual(before, self.render([]))

    def test_exact_roles_and_required_fields(self):
        for field in VIEWER:
            with self.subTest(missing=field):
                self.render([{k: v for k, v in VIEWER.items() if k != field}], reject=True)
        for role in ("maintainer", "Admin", "reader", "", False):
            with self.subTest(role=role):
                self.render([{**VIEWER, "role": role}], reject=True)
        self.render([{**VIEWER, "key": "inline"}], reject=True)

    def test_only_maintainers_can_name_pools(self):
        for pools in (
            [],
            None,
            "north",
            [1],
            ["north", "north"],
            ["chat"],
            ["*"],
            ["north", "other"],
        ):
            with self.subTest(pools=pools):
                self.render([{**MAINTAINER, "pools": pools}], reject=True)
        for op in (VIEWER, ADMIN):
            for pools in ([], ["north"]):
                with self.subTest(role=op["role"], pools=pools):
                    self.render([{**op, "pools": pools}], reject=True)

    def test_operator_ids_and_count_boundaries(self):
        self.render([{**VIEWER, "id": "_"}, {**ADMIN, "id": "z" * 64}])
        for name in ("admin", "shared-admin", VIEWER["id"], "", ".name", "a b", "z" * 65):
            with self.subTest(name=name):
                self.render([VIEWER, {**ADMIN, "id": name}], reject=True)
        members = [{**VIEWER, "id": f"team-{i}", "key_env": f"INFER_TEAM_{i}"} for i in range(65)]
        self.render(members[:64])
        self.render(members, reject=True)

    def test_each_operator_requires_a_dedicated_secret_key(self):
        for key in sorted(RESERVED | {VIEWER["key_env"], "INFER_lower", "OTHER_KEY", ""}):
            with self.subTest(key=key):
                self.render([VIEWER, {**ADMIN, "key_env": key}], reject=True)

    @unittest.skipUnless(
        find_spec("starlette") and find_spec("httpx"), "install platform dependencies"
    )
    def test_gateway_checks_secret_values_after_rendering(self):
        raw, _, names = self.render(OPERATORS)
        keys = {key: secrets.token_hex(32) for key in names}
        keys["INFER_REDIS_URL"] = "redis://127.0.0.1:16379/15"
        clean = {k: v for k, v in os.environ.items() if not k.startswith("INFER_")}
        target = MAINTAINER["key_env"]
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "serve.toml"
            config.write_text(raw)
            for source in (
                target,
                None,
                VIEWER["key_env"],
                "INFER_API_NEXT",
                "INFER_ADMIN_KEY",
                "INFER_NORTH_KEY",
            ):
                with self.subTest(source=source):
                    env = {**clean, **keys, "DI_PYTHON": sys.executable}
                    if source is None:
                        del env[target]
                    else:
                        env[target] = keys[source]
                    check = subprocess.run(
                        [ROOT / "di", "serve", "--config", config, "--check"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(check.returncode == 0, source == target)
                    for value in keys.values():
                        self.assertNotIn(value, raw + check.stdout + check.stderr)
