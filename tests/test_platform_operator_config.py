"""Offline checks for the optional local operator roster and its restart boundary."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from infer.platform.config import Config, Operator, load_config
from infer.platform.quota import policy_digest
from infer.platform.routing import Routes
from infer.platform.runtime import ControlError, Runtime

_ROOT = Path(__file__).resolve().parents[1]
_BASE = """
[server]
metrics_key_env = "DI_METRICS"
[server.catalog_credentials]
DI_ARCHIVE = "http://archive.invalid/v1"
[[tenants]]
id = "team"
models = ["chat"]
key_env = "DI_PRIMARY"
secondary_key_env = "DI_SECONDARY"
[[pools]]
id = "east"
model = "chat"
upstream_model = "worker"
base_url = "http://east.invalid/v1"
api_key_env = "DI_UPSTREAM"
version = "release1"
contract = "version1"
slots = 2
"""


def operator(name="reader", role="viewer", key="DI_VIEW", **fields):
    data = {"id": name, "role": role, "key_env": key, **fields}
    return "\n[[operators]]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in data.items())


_ROSTER = (
    operator()
    + operator("east-oncall", "maintainer", "DI_MAINTAIN", pools=["east"])
    + operator("lead", "admin", "DI_LEAD")
)


class OperatorConfigTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        names = (
            "INFER_ADMIN_KEY",
            "DI_METRICS",
            "DI_ARCHIVE",
            "DI_UPSTREAM",
            "DI_PRIMARY",
            "DI_SECONDARY",
            "DI_VIEW",
            "DI_MAINTAIN",
            "DI_LEAD",
        )
        self.env = {name: "test_" + secrets.token_hex(16) for name in names}
        self.enterContext(patch.dict(os.environ, self.env))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "gateway.toml"

    def load(self, text):
        self.path.write_text(text)
        return load_config(self.path)

    def redacted(self, text):
        self.assertFalse(any(value in text for value in self.env.values()), "Exposed credential")

    def invalid(self, text):
        with self.assertRaises(ValueError) as rejected:
            self.load(text)
        self.redacted(str(rejected.exception))

    def test_optional_operators_preserve_positional_config_and_shared_policy(self):
        original = self.load(_BASE)
        positional = Config(
            original.server,
            original.path,
            original.tenants,
            original.pools,
            original.models,
            original.admin_key,
            original.metrics_key,
            original.redis_url,
        )
        self.assertEqual(original, positional)
        self.assertEqual(original.operators, ())
        configured = self.load(_BASE + _ROSTER)
        self.assertEqual(
            configured.operators,
            (
                Operator("reader", "viewer", self.env["DI_VIEW"]),
                Operator("east-oncall", "maintainer", self.env["DI_MAINTAIN"], ("east",)),
                Operator("lead", "admin", self.env["DI_LEAD"]),
            ),
        )
        self.redacted(repr(configured))
        self.redacted(repr(configured.operators))
        self.assertEqual(policy_digest(original), policy_digest(configured))

    def test_strict_roles_ids_and_field_types(self):
        for name in ("", "admin", "shared-admin", "-bad", ".bad", "bad/", "a" * 65, False):
            self.invalid(_BASE + operator(name))
        for name in ("_", "0", "Admin", "a.B-_1", "a" * 64):
            self.assertEqual(self.load(_BASE + operator(name)).operators[0].id, name)
        self.invalid(_BASE + operator() + operator(key="DI_LEAD"))
        for role in ("Viewer", "operator", "", 2, ["admin"]):
            self.invalid(_BASE + operator(role=role))
        for field in ("id", "role", "key_env"):
            lines = (line for line in operator().splitlines() if not line.startswith(field))
            self.invalid(_BASE + "\n".join(lines))
        self.invalid(_BASE + "\n[operators]\nid='single'")
        self.invalid(_BASE + operator(extra=True))
        self.invalid(_BASE + operator(key="INVALID-VAR"))
        self.invalid(_BASE + operator(key=self.env["DI_VIEW"]))
        for value in ("", "a" * 23, "a" * 4097, " " * 24, "字" * 24):
            with patch.dict(os.environ, DI_VIEW=value):
                self.invalid(_BASE + operator())

    def test_roster_bound_and_pool_scope(self):
        keys = {f"DI_OP_{i}": secrets.token_hex(16) for i in range(65)}
        entries = [operator(name, key=name) for name in keys]
        with patch.dict(os.environ, keys):
            self.assertEqual(len(self.load(_BASE + "".join(entries[:64])).operators), 64)
            self.invalid(_BASE + "".join(entries))
        for role in ("admin", "viewer"):
            for scope in ([], ["east"]):
                self.invalid(_BASE + operator(role=role, pools=scope))
        self.invalid(_BASE + operator(role="maintainer"))
        for scope in ("east", [], ["east", "east"], ["west"], [1], [[]], ["*"]):
            self.invalid(_BASE + operator(role="maintainer", pools=scope))

    def test_scope_is_checked_against_static_and_catalog_pools(self):
        catalog = self.path.parent / "pools"
        catalog.mkdir(mode=0o700)
        source = catalog / "archive.toml"
        source.write_text(
            '[[pools]]\nid="archive"\nmodel="chat"\nupstream_model="worker"\n'
            'base_url="http://archive.invalid/v1"\napi_key_env="DI_ARCHIVE"\n'
        )
        source.chmod(0o600)
        text = _BASE.replace("[server]", '[server]\ncatalog_dir="pools"')
        text += operator(role="maintainer", pools=["east", "archive"])
        self.assertEqual(self.load(text).operators[0].pools, ("east", "archive"))
        with patch.dict(os.environ, DI_ARCHIVE=self.env["DI_VIEW"]):
            self.invalid(text)
        source.write_text(source.read_text().replace('id="archive"', 'id="other"'))
        self.invalid(text)

    def test_forbid_cross_role_references_values_and_public_label_leaks(self):
        for name, secret in self.env.items():
            if name != "DI_VIEW":
                with self.subTest(role=name):
                    self.invalid(_BASE + _ROSTER.replace("DI_VIEW", name))
                    with patch.dict(os.environ, DI_VIEW=secret):
                        self.invalid(_BASE + _ROSTER)
            self.invalid(_BASE + _ROSTER.replace("reader", "ops-" + secret))
        token = self.env["DI_VIEW"]
        for item in ("team", "east", "chat", "worker", "release1", "version1"):
            self.invalid(_BASE.replace(item, "visible-" + token) + operator())
        redis = _BASE.replace("[server]", '[server]\nredis_url_env="DI_REDIS"')
        with patch.dict(os.environ, DI_REDIS=f"redis://:{token}@127.0.0.1:6379/0"):
            self.invalid(redis + operator())
            self.invalid(redis + operator(key="DI_REDIS"))

    def test_offline_cli_checks_default_commented_examples_and_invalid_roster(self):
        example = (_ROOT / "configs/serve.toml").read_text()
        enabled = "\n".join(
            line.removeprefix("# ")
            if line.startswith(
                ("# [[operators]]", "# id =", "# role =", "# key_env =", "# pools =")
            )
            else line
            for line in example.splitlines()
        )
        env = {
            **os.environ,
            "DI_PYTHON": sys.executable,
            "INFER_API_KEY": self.env["DI_PRIMARY"],
            "INFER_VIEWER_KEY": self.env["DI_VIEW"],
            "INFER_MAINTAINER_KEY": self.env["DI_MAINTAIN"],
        }
        invalid = enabled.replace("oncall-reader", self.env["DI_VIEW"])
        for source, ok in ((example, True), (enabled, True), (invalid, False)):
            self.path.write_text(source)
            result = subprocess.run(
                ["./di", "serve", "--config", str(self.path), "--check"],
                env=env,
                cwd=_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.redacted(result.stdout + result.stderr)
            self.assertEqual(result.returncode == 0, ok)

    async def test_operator_changes_require_restart_and_rejected_reload_is_atomic(self):
        def offline(_):
            raise AssertionError("No service access expected")

        original = self.load(_BASE + _ROSTER)
        client = httpx.AsyncClient(transport=httpx.MockTransport(offline))
        runtime = Runtime(original, Routes(original), client=client, probes=client)
        self.addAsyncCleanup(runtime.close)
        revision = runtime.revision
        for roster in ("", _ROSTER.replace("viewer", "admin"), _ROSTER.replace("lead", "boss")):
            self.path.write_text(_BASE.replace("slots = 2", "slots = 4") + roster)
            with self.assertRaises(ControlError) as denied:
                await runtime.reload()
            self.assertEqual(denied.exception.status, 409)
            self.assertIs(runtime.config, original)
            self.assertEqual(runtime.revision, revision)
        self.path.write_text(_BASE.replace("slots = 2", "slots = 4") + _ROSTER)
        with (
            patch.dict(os.environ, DI_VIEW=secrets.token_hex(16)),
            self.assertRaises(ControlError),
        ):
            await runtime.reload()
        self.assertIs(runtime.config, original)
        await runtime.reload()
        self.assertEqual(runtime.config.operators, original.operators)
        self.assertEqual(runtime.config.pools[0].slots, 4)
