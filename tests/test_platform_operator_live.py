"""Exercise operator permissions through ./di and two real, isolated gateway processes."""

import json
import os
import secrets
import subprocess
import sys
import unittest
from contextlib import closing
from http.client import HTTPConnection

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.coordinator import isolated_redis
from benchmarks.drill.harness import HOST, ROOT, LocalGateway, wait_for

_SERVER = os.getenv("INFERSHUTTLE_TEST_REDIS_SERVER")
_ROLES = ("viewer", "maintainer", "admin")
_OPERATORS = """
[[operators]]
id = "health-check"
key_env = "CHECK_VIEWER"
role = "viewer"
[[operators]]
id = "maintain-a"
key_env = "CHECK_MAINTAINER"
role = "maintainer"
pools = ["a"]
[[operators]]
id = "operations"
key_env = "CHECK_ADMIN"
role = "admin"
"""


class Gateway(LocalGateway):
    def __init__(self, backends, redis_url):
        keys = {role: secrets.token_urlsafe(32) for role in _ROLES}
        env = {"CHECK_" + role.upper(): value for role, value in keys.items()}
        super().__init__(backends, extra_env={**env, "CHECK_REDIS": redis_url})
        self.keys = {**keys, "legacy": self.admin_key}

    def _config(self, folder):
        return (
            super()._config(
                folder,
                server_options=('redis_url_env="CHECK_REDIS"', "shared_pools=true"),
                pool_options=('version="v1"',),
            )
            + _OPERATORS
        )


@unittest.skipUnless(_SERVER, "set INFERSHUTTLE_TEST_REDIS_SERVER to an isolated test binary")
class OperatorLive(unittest.TestCase):
    def setUp(self):
        _, redis_url = self.enterContext(isolated_redis(_SERVER))
        self.backends = [self.enterContext(LocalBackend(name)) for name in ("a", "b")]
        self.left = self.enterContext(Gateway(self.backends, redis_url))
        self.right = self.enterContext(Gateway(self.backends, redis_url))
        self.owner = secrets.token_hex(16)

    def tearDown(self):
        # Administrative actions and rejected data-plane calls must not trigger inference.
        self.assertEqual([backend.requests for backend in self.backends], [0, 0])

    def cli(self, *args, keys, expected=0, show_owner=False):
        env = {
            **os.environ,
            "DI_PYTHON": sys.executable,
            "INFER_ADMIN_KEY": "",
            "INFER_API_KEY": "",
            **keys,
        }
        run = subprocess.run(
            ["./di", *args], cwd=ROOT, env=env, timeout=12, capture_output=True, text=True
        )
        output = run.stdout + run.stderr
        self.assertFalse(any(k in output for k in keys.values()), "operator key in CLI output")
        if not show_owner:
            self.assertFalse(self.owner in output, "raw owner in restricted CLI output")
        self.assertEqual(run.returncode, expected, output)
        return json.loads(run.stdout) if expected == 0 else output

    def admin(self, gateway, role, *args, expected=0):
        return self.cli(
            "admin",
            "--base-url",
            gateway.root_url,
            "--key-env",
            "CHECK_OPERATOR",
            *args,
            keys={"CHECK_OPERATOR": gateway.keys[role]},
            expected=expected,
            show_owner=role in ("admin", "legacy"),
        )

    def check(self, *args, roles=("viewer", "viewer")):
        row = self.cli(
            "fleet-check",
            "--base-url",
            self.left.root_url,
            "--key-env",
            "CHECK_LEFT",
            "--base-url",
            self.right.root_url,
            "--key-env",
            "CHECK_RIGHT",
            *args,
            keys={
                "CHECK_LEFT": self.left.keys[roles[0]],
                "CHECK_RIGHT": self.right.keys[roles[1]],
            },
        )
        self.assertEqual(row["status"], "pass")
        self.assertNotIn("ref:", json.dumps(row))
        return row["revision"]

    def audited(self, gateway):
        events = self.admin(gateway, "admin", "audit")["events"]
        log = gateway._folder / "logs" / "audit.jsonl"
        wait_for(
            lambda: log.is_file() and log.read_bytes().count(b"\n") == len(events),
            "operator audit log flush",
        )
        raw = log.read_text()
        self.assertFalse(
            any(value in raw for value in (*gateway.keys.values(), self.owner, "ref:")),
            "credential or drain receipt in audit log",
        )
        self.assertEqual([json.loads(line) for line in raw.splitlines()], events[::-1])
        return events

    def test_viewer_checks_shared_drain_and_maintainer_restores_at_peer(self):
        revision = self.check()
        control = ("--pool", "a", "--owner", self.owner, "--revision")
        drained = self.admin(
            self.left, "maintainer", "fleet-drain", *control, revision, "--wait", "3"
        )
        ref = drained["pools"]["a"]["drain_owner"]
        self.assertRegex(ref, r"^ref:[0-9a-f]{32}$")
        revision = drained["revision"]
        wait_for(lambda: self.right.status()["fleet"]["revision"] == revision, "drain on peer")
        for gateway, role in (
            (self.left, "viewer"),
            (self.right, "maintainer"),
            (self.right, "admin"),
            (self.left, "legacy"),
        ):
            state = self.admin(gateway, role, "fleet-status")
            expected = self.owner if role in ("admin", "legacy") else ref
            self.assertEqual(state["pools"]["a"]["drain_owner"], expected)
        for roles in (("viewer", "viewer"), ("viewer", "admin"), ("maintainer", "viewer")):
            self.assertEqual(
                self.check("--resume-pool", "a", "--revision", revision, roles=roles), revision
            )
        denied = self.right.request(
            "/admin/fleet/pools/a/resume",
            key=self.right.keys["maintainer"],
            body={},
            headers={"X-Drain-Owner": ref, "If-Match": f'"{revision}"'},
        )
        self.assertEqual((denied.status, denied.json()["error"]["code"]), (400, "invalid_owner"))
        self.assertNotIn(self.owner.encode(), denied.body)
        self.assertIn(
            "403",
            self.admin(
                self.right,
                "maintainer",
                "fleet-replace",
                *control,
                revision,
                "--version",
                "v2",
                expected=1,
            ),
        )
        self.assertEqual(self.admin(self.left, "viewer", "fleet-status"), drained)
        restored = self.admin(self.right, "maintainer", "fleet-resume", *control, revision)
        self.assertFalse(restored["pools"]["a"]["draining"])
        wait_for(
            lambda: self.left.status()["fleet"]["revision"] == restored["revision"], "resume"
        )
        self.assertEqual(self.check(), restored["revision"])
        for gateway, op in ((self.left, "drain"), (self.right, "resume")):
            events = self.audited(gateway)
            self.assertEqual(
                [
                    (
                        e["scope"],
                        e["operation"],
                        e["pool_id"],
                        e["operator_id"],
                        e["operator_role"],
                    )
                    for e in events
                    if e["status"] == 200
                ],
                [("fleet", op, "a", "maintain-a", "maintainer")],
            )
            self.assertNotIn(self.owner, json.dumps(events))

    def test_local_drain_role_audit_and_legacy_admin(self):
        gw = self.left
        control = ("--pool", "a", "--owner", self.owner)
        state = self.admin(gw, "maintainer", "drain", *control, "--wait", "2")
        masked = state["pools"]["a"]["drain_owner"]
        self.assertRegex(masked, r"^ref:[0-9a-f]{32}$")
        self.assertEqual(self.admin(gw, "viewer", "status")["pools"]["a"]["drain_owner"], masked)
        self.assertEqual(
            self.admin(gw, "admin", "status")["pools"]["a"]["drain_owner"], self.owner
        )
        self.assertFalse(self.right.status()["pools"]["a"]["draining"])
        self.admin(gw, "maintainer", "resume", *control)
        self.admin(gw, "admin", "reload")
        self.admin(gw, "legacy", "drain", "--wait", "2")
        self.admin(gw, "legacy", "resume")
        events = self.audited(gw)
        self.assertEqual(
            [e["operation"] for e in reversed(events)],
            ["drain", "resume", "reload", "drain", "resume"],
        )
        for event in events[:2]:
            self.assertNotIn("operator_id", event)
            self.assertNotIn("operator_role", event)
        self.assertEqual(
            [(e["operator_id"], e["operator_role"]) for e in events[2:]],
            [("operations", "admin"), ("maintain-a", "maintainer"), ("maintain-a", "maintainer")],
        )
        self.assertNotIn(self.owner, json.dumps(events))
        self.assertEqual(gw.request("/admin/traces", key=gw.keys["admin"]).status, 200)

    def test_forbidden_writes_only_increment_denial_counter(self):
        gw = self.left
        initial = self.admin(gw, "viewer", "fleet-status")
        denied = 0
        for role in _ROLES:
            key = gw.keys[role]
            self.assertEqual(gw.request("/v1/models", key=key).status, 401)
            self.assertEqual(
                gw.request(
                    "/v1/chat/completions",
                    key=key,
                    body={
                        "model": "chat",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 1,
                    },
                ).status,
                401,
            )
            if role == "admin":
                continue
            for path in (
                "/admin/status",
                "/admin/fleet",
                "/metrics",
                "/admin/audit",
                "/admin/traces",
            ):
                expected = 403 if path in ("/admin/audit", "/admin/traces") else 200
                self.assertEqual(gw.request(path, key=key).status, expected)
                with closing(HTTPConnection(HOST, gw.port, timeout=3)) as http:
                    http.request("HEAD", path, headers={"Authorization": "Bearer " + key})
                    reply = http.getresponse()
                    self.assertEqual(reply.status, expected)
                    self.assertEqual(reply.read(), b"")
            pool = "a" if role == "viewer" else "b"
            for path in (
                "drain",
                "resume",
                "reload",
                f"pools/{pool}/drain",
                f"pools/{pool}/resume",
                f"fleet/pools/{pool}/drain",
                f"fleet/pools/{pool}/resume",
                "fleet/pools/a/replace",
            ):
                revision = (
                    initial["revision"] if path.startswith("fleet/") else gw.status()["revision"]
                )
                response = gw.request(
                    "/admin/" + path,
                    key=key,
                    body={"version": "v2"} if path.endswith("replace") else {},
                    headers={"If-Match": f'"{revision}"', "X-Drain-Owner": self.owner},
                )
                self.assertEqual(response.status, 403, (role, path))
                self.assertNotIn("x-infershuttle-audit-id", response.headers)
                denied += 1
        self.assertIn("403", self.admin(gw, "viewer", "drain", "--pool", "a", expected=1))
        response = gw.request("/admin/reload", key=gw.api_key, body={})
        self.assertEqual(response.status, 401)
        self.assertNotIn("x-infershuttle-audit-id", response.headers)
        self.assertEqual(self.admin(gw, "admin", "audit")["events"], [])
        self.assertEqual(gw.status()["observation"]["audit"]["results"]["denied"], denied + 2)
        self.assertEqual(self.admin(gw, "viewer", "fleet-status"), initial)
        self.assertFalse(gw.status()["draining"])
        self.assertTrue(all(p["ready"] for p in gw.status()["pools"].values()))

        # The exact same valid operation on pool b is forbidden to the scoped account
        # even via a different entry point. A named admin can drain and replace it.
        control = ("--pool", "b", "--owner", self.owner, "--revision")
        self.assertIn(
            "403",
            self.admin(
                self.right, "maintainer", "fleet-drain", *control, initial["revision"], expected=1
            ),
        )
        drained = self.admin(gw, "admin", "fleet-drain", *control, initial["revision"])
        changed = self.admin(
            gw, "admin", "fleet-replace", *control, drained["revision"], "--version", "v2"
        )
        self.assertEqual(changed["pools"]["b"]["version"], "v2")
        self.assertTrue(changed["pools"]["b"]["draining"])
        self.assertEqual(
            [(e["operation"], e["operator_id"], e["operator_role"]) for e in self.audited(gw)],
            [("replace", "operations", "admin"), ("drain", "operations", "admin")],
        )
