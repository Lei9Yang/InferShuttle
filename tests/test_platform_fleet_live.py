"""Coordinate real serving processes on isolated loopback Redis and OpenAI servers."""

import json
import os
import secrets
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, LocalGateway, wait_for
from tests.test_platform_quota_live import _SERVER, _isolated_redis, _stop


class Gateway(LocalGateway):
    def __init__(self, backends, version="v1"):
        super().__init__(backends)
        self.version = version

    def _config(self, folder):
        config = (
            super()
            ._config(folder)
            .replace(
                "[server]",
                """[server]
redis_url_env = "INFER_REDIS_URL"
redis_lease_s = 0.8
redis_timeout_s = 0.2
shared_pools = true""",
            )
        )
        config = config.replace(
            "[[pools]]", f'[[pools]]\ncontract="chat-v1"\nversion="{self.version}"'
        )
        return config + '[[models]]\nid="chat"\ncontract="chat-v1"\n'

    def _started(self):
        if self._proc.poll() is not None:
            raise RuntimeError("Gateway exited")
        try:
            state = self.status()
            # A joining replica must stay alive even with every pool in maintenance.
            return (
                state["shared_pools"]
                and state["fleet"]["error"] is None
                and all(pool["health"] == "ready" for pool in state["pools"].values())
            )
        except OSError:
            return False

    def admin(self, *args, expected=0):
        result = subprocess.run(
            ["./di", "admin", "--base-url", self.root_url, *args],
            env={**os.environ, "DI_PYTHON": sys.executable, "INFER_ADMIN_KEY": self.admin_key},
            cwd=ROOT,
            timeout=10,
            capture_output=True,
            text=True,
        )
        if result.returncode != expected:
            raise AssertionError(f"admin returned {result.returncode}: {result.stderr}")
        if self.admin_key in result.stdout + result.stderr:
            raise AssertionError("API key in operator output")
        return json.loads(result.stdout) if expected == 0 else result.stderr

    def chat(self):
        return self.request(
            "/v1/chat/completions",
            key=self.api_key,
            timeout=14,
            body={
                "model": "chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 3,
                "stream_options": {"include_usage": True},
            },
        )


@unittest.skipUnless(_SERVER, "Set INFERSHUTTLE_TEST_REDIS_SERVER to a test server binary")
class SharedPoolTests(unittest.TestCase):
    def test_resume_requires_healthy_local_path_and_keeps_drained_probes_running(self):
        class ProbingGateway(Gateway):
            def _config(self, folder):
                return (
                    super()
                    ._config(folder)
                    .replace("failure_threshold=2", "failure_threshold=100")
                )

            def _started(self):
                try:
                    state = self.status()
                    return (
                        not state["fleet"]["error"] and state["pools"]["a"]["health"] == "probing"
                    )
                except OSError:
                    return False

        owner = secrets.token_hex(12)
        control = ["--pool", "a", "--owner", owner, "--revision"]
        with (
            _isolated_redis(_SERVER) as (_, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("a") as reachable,
            LocalBackend("a") as broken,
            Gateway([reachable]) as primary,
        ):
            before = primary.admin("fleet-status")
            drained = primary.admin("fleet-drain", *control, before["revision"])
            revision = drained["revision"]
            broken.update(healthy=False)
            with ProbingGateway([broken]) as joining:

                def resume(tag, actor):
                    return joining.request(
                        "/admin/fleet/pools/a/resume",
                        key=joining.admin_key,
                        body={},
                        headers={"If-Match": f'"{tag}"', "X-Drain-Owner": actor},
                    )

                for tag, actor, status, code in (
                    (before["revision"], owner, 412, "stale_revision"),
                    (revision, "unrelated-maintainer", 409, "drain_owner_mismatch"),
                    (revision, owner, 409, "pool_unhealthy"),
                ):
                    reply = resume(tag, actor)
                    self.assertEqual(
                        (reply.status, reply.json()["error"]["code"]), (status, code)
                    )
                failed = joining.admin("fleet-resume", *control, revision, expected=1)
                self.assertIn("409 (pool_unhealthy)", failed)
                self.assertEqual(primary.admin("fleet-status"), drained)
                self.assertEqual(joining.status()["pools"]["a"]["probe_error"], "http_503")
                probes = broken.probes
                broken.update(healthy=True, metrics=False)
                wait_for(
                    lambda: (
                        broken.probes > probes
                        and joining.status()["pools"]["a"]["health"] == "ready"
                    ),
                    "model probes during global drain",
                )
                pool = joining.status()["pools"]["a"]
                self.assertEqual(pool["blocked"], "pool_draining")
                self.assertFalse(pool["ready"])
                self.assertFalse(pool["metrics_ok"])
                opened = joining.admin("fleet-resume", *control, revision)
                self.assertFalse(opened["pools"]["a"]["draining"])
                self.assertNotEqual(opened["revision"], revision)
                self.assertEqual(primary.admin("fleet-status"), opened)
                self.assertEqual((reachable.requests, broken.requests), (0, 0))

    def test_maintenance_survives_join_and_fences_previous_generation(self):
        owner = secrets.token_hex(12)
        control = ["--pool", "a", "--owner", owner, "--revision"]
        with (
            _isolated_redis(_SERVER) as (server, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("a", slots=1) as a,
            Gateway([a]) as left,
            Gateway([a]) as right,
            ThreadPoolExecutor(1) as clients,
        ):
            a.hold(after_first=True)
            stream = clients.submit(left.chat)
            try:
                wait_for(lambda: a.active == 1, "first SSE active")
                competing = right.chat()
                self.assertEqual(competing.status, 429)
                self.assertEqual(competing.json()["error"]["code"], "pool_full")
                self.assertEqual(a.requests, 1)
                before = right.admin("fleet-status")
                self.assertRegex(before["domain_id"], "^[0-9a-f]{24}$")
                self.assertNotEqual(left.status()["instance_id"], right.status()["instance_id"])
                self.assertEqual(left.status()["fleet"]["domain_id"], before["domain_id"])
                self.assertEqual(before["pools"]["a"]["in_flight"], 1)
                drain = right.admin("fleet-drain", *control, before["revision"])
                self.assertEqual(drain["domain_id"], before["domain_id"])
                self.assertTrue(drain["pools"]["a"]["draining"])
                stale = left.admin("fleet-resume", *control, before["revision"], expected=1)
                self.assertIn("412", stale)
                owner_conflict = left.admin(
                    "fleet-resume",
                    "--pool",
                    "a",
                    "--owner",
                    secrets.token_hex(16),
                    "--revision",
                    drain["revision"],
                    expected=1,
                )
                self.assertIn("409", owner_conflict)
                blocked = right.admin(
                    "fleet-replace",
                    *control,
                    drain["revision"],
                    "--version",
                    "v2",
                    expected=1,
                )
                self.assertIn("409", blocked)
                with Gateway([a]) as joining:
                    self.assertEqual(joining.request("/readyz").status, 503)
                    for gateway in (left, right, joining):
                        self.assertEqual(gateway.chat().status, 503)
                    self.assertEqual(joining.admin("fleet-status")["pools"]["a"]["in_flight"], 1)
                    self.assertEqual(a.requests, 1)
            finally:
                a.release()
            self.assertIn(b"[DONE]", stream.result().body)
            wait_for(lambda: left.status()["admission"]["active"] == 0, "drained")
            incompatible = right.admin(
                "fleet-replace",
                *control,
                drain["revision"],
                "--version",
                "v2",
                "--contract",
                "typo",
                expected=1,
            )
            self.assertIn("409", incompatible)
            self.assertEqual(right.admin("fleet-status")["revision"], drain["revision"])
            replaced = right.admin(
                "fleet-replace", *control, drain["revision"], "--version", "v2"
            )
            self.assertFalse(replaced["pools"]["a"]["compatible"])
            self.assertEqual(replaced["pools"]["a"]["in_flight"], 0)
            self.assertTrue(replaced["pools"]["a"]["draining"])
            with Gateway([a], "v2") as updated:
                denied = left.admin("fleet-resume", *control, replaced["revision"], expected=1)
                self.assertIn("409", denied)
                updated.admin("fleet-resume", *control, replaced["revision"])
                self.assertIn(b"[DONE]", updated.chat().body)
                for previous in (left, right):
                    self.assertEqual(previous.chat().status, 503)
                self.assertEqual(a.requests, 2)
                _stop(server)
                self.assertEqual(updated.chat().status, 503)
                self.assertEqual(a.requests, 2)
                wait_for(lambda: not updated.status()["ready"], "Redis loss")
                self.assertEqual(updated.request("/livez").status, 200)

    def test_distributed_slot_conflict_falls_back_before_dispatch_and_cli_drain_is_local(self):
        with (
            _isolated_redis(_SERVER) as (_, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("a", slots=1) as a,
            LocalBackend("b", slots=1) as b,
            Gateway([a, b]) as left,
            Gateway([a, b]) as right,
            ThreadPoolExecutor(1) as clients,
        ):
            left.admin("drain", "--pool", "b")
            b.update(queue=25)
            wait_for(lambda: right.status()["pools"]["b"]["metrics_ok"], "metrics")
            a.hold(after_first=True)
            stream = clients.submit(left.chat)
            try:
                wait_for(lambda: a.active == 1, "capacity reserved")
                second = right.chat()
                self.assertIn(b"[DONE]", second.body)
                self.assertEqual(second.headers["x-infershuttle-pool"], "b")
                self.assertEqual((a.requests, b.requests), (1, 1))
                wait_for(lambda: right.status()["admission"]["active"] == 0, "accounting")
                events = right.admin("traces", "--request-id", second.headers["x-request-id"])
                self.assertEqual([a["pool"] for a in events["traces"][0]["attempts"]], ["b"])
                self.assertFalse(right.admin("fleet-status")["pools"]["b"]["draining"])
            finally:
                a.release()
            self.assertIn(b"[DONE]", stream.result().body)
