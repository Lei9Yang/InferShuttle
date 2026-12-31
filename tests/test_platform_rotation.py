"""One tenant identity across overlapping credentials and rolling gateway restarts."""

import asyncio
import os
import secrets
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import wait_for
from infer.platform.config import load_config
from infer.platform.quota import policy_digest
from infer.platform.routing import Routes
from infer.platform.runtime import Runtime
from infer.platform.server import create_app
from tests.test_platform_fleet_live import Gateway
from tests.test_platform_quota_live import _MESSAGES, _RESERVED, _SERVER, _isolated_redis

_CHAT = "/v1/chat/completions"
_BODY = {"model": "chat", "messages": _MESSAGES, "max_tokens": 3}
_CONFIG = """
[server]
metrics_key_env = "DI_MONITOR"
max_queue = 1
[server.catalog_credentials]
DI_CATALOG = "http://archive.invalid/v1"

[[tenants]]
id = "alpha"
models = ["chat"]
key_env = "DI_OLD"
secondary_key_env = "DI_NEXT"
max_concurrency = 1
rpm = 2
[[tenants]]
id = "beta"
models = ["chat", "private"]
key_env = "DI_BETA"
secondary_key_env = "DI_BETA_NEXT"

[[pools]]
id = "east"
adapter = "litellm"
model = "chat"
upstream_model = "worker"
base_url = "http://east.invalid/v1"
api_key_env = "DI_UPSTREAM"
slots = 4
[[pools]]
id = "west"
model = "private"
upstream_model = "worker"
base_url = "http://west.invalid/v1"
"""


class RotationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        names = (
            "INFER_ADMIN_KEY",
            "DI_MONITOR",
            "DI_OLD",
            "DI_NEXT",
            "DI_BETA",
            "DI_BETA_NEXT",
            "DI_UPSTREAM",
            "DI_CATALOG",
        )
        self.env = {name: secrets.token_urlsafe(30) for name in names}
        self.enterContext(patch.dict(os.environ, self.env))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "gateway.toml"
        self.path.write_text(_CONFIG)

    def headers(self, name):
        return {"Authorization": "Bearer " + self.env[name]}

    def assert_redacted(self, text):
        self.assertFalse(any(key in text for key in self.env.values()), "Exposed credential")

    def test_keys_must_be_present_valid_and_distinct_across_roles(self):
        for name, secret in self.env.items():
            if name != "DI_NEXT":
                with self.subTest(role=name), patch.dict(os.environ, DI_NEXT=secret):
                    with self.assertRaises(ValueError) as error:
                        load_config(self.path)
                    self.assert_redacted(str(error.exception))
        for bad in ("", "a" * 23, "a" * 4097, " " * 24, "字" * 24):
            with patch.dict(os.environ, DI_NEXT=bad), self.assertRaises(ValueError):
                load_config(self.path)
        misplaced = "PRIVATE_" + secrets.token_hex(20)
        for field in (
            'secondary_key_env = "DI_OLD"',
            'secondary_key_env = "BAD-NAME"',
            'secondary_key_env = "' + misplaced + '"',
            'secondary_key = "' + misplaced + '"',
            "secondary_key_env = false",
        ):
            self.path.write_text(_CONFIG.replace('secondary_key_env = "DI_NEXT"', field))
            with self.assertRaises(ValueError) as error:
                load_config(self.path)
            self.assertNotIn(misplaced, str(error.exception))

    def test_only_identity_and_limits_are_part_of_the_shared_policy(self):
        overlap = load_config(self.path)
        self.assert_redacted(repr(overlap))
        for primary in ("DI_OLD", "DI_NEXT"):
            self.path.write_text(
                _CONFIG.replace('secondary_key_env = "DI_NEXT"', "").replace("DI_OLD", primary)
            )
            single = load_config(self.path)
            self.assertIsNone(single.tenants[0].secondary_key)
            self.assertNotEqual(overlap.tenants, single.tenants)
            self.assertEqual(policy_digest(single), policy_digest(overlap))

    async def gateway(self):
        self.calls = []
        self.arrived = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

        async def handle(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "worker"}]})
            self.calls.append(request)
            self.arrived.set()
            await self.release.wait()
            msg = {"role": "assistant", "content": "ok"}
            return httpx.Response(
                200, json={"choices": [{"message": msg, "finish_reason": "stop"}]}
            )

        backend = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        config = load_config(self.path)
        self.rt = Runtime(config, Routes(config), client=backend, probes=backend)
        app = create_app(config, runtime=self.rt)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local")
        )

    async def chat(self, name, model="chat"):
        body = {**_BODY, "model": model, "metadata": {"session_id": "one-session"}}
        return await self.client.post(_CHAT, headers=self.headers(name), json=body)

    async def test_same_permissions_separate_roles_and_restart_only_revocation(self):
        await self.gateway()
        for key in ("DI_OLD", "DI_NEXT"):
            reply = await self.client.get("/v1/models", headers=self.headers(key))
            self.assertEqual([r["id"] for r in reply.json()["data"]], ["chat"])
            self.assertEqual((await self.chat(key, "private")).status_code, 404)
            for path in ("/admin/status", "/metrics"):
                result = await self.client.get(path, headers=self.headers(key))
                self.assertEqual(result.status_code, 401)
        both = [("Authorization", "Bearer " + self.env[k]) for k in ("DI_OLD", "DI_NEXT")]
        for headers in (both, {}, {"Authorization": "Bearer "}):
            reply = await self.client.get("/v1/models", headers=headers)
            self.assertEqual(reply.status_code, 401)
        self.path.write_text(
            _CONFIG.replace('secondary_key_env = "DI_NEXT"', "").replace("DI_OLD", "DI_NEXT")
        )
        reply = await self.client.post("/admin/reload", headers=self.headers("INFER_ADMIN_KEY"))
        self.assertEqual(reply.status_code, 409)
        self.assert_redacted(reply.text)
        for key in ("DI_OLD", "DI_NEXT"):
            self.assertEqual((await self.chat(key)).status_code, 200)

    async def test_queue_limits_session_and_logs_do_not_split_by_credential(self):
        await self.gateway()
        self.release.clear()
        async with asyncio.TaskGroup() as group:
            first = group.create_task(self.chat("DI_OLD"))
            try:
                async with asyncio.timeout(2):
                    await self.arrived.wait()
                    second = group.create_task(self.chat("DI_NEXT"))
                    while not self.rt.admission.snapshot()["queued"]:
                        await asyncio.sleep(0)
                    self.assertEqual(len(self.calls), 1)
                    denied = await self.chat("DI_OLD")
                    self.assertEqual(denied.json()["error"]["code"], "concurrency_limit")
            finally:
                self.release.set()
        self.assertEqual([first.result().status_code, second.result().status_code], [200, 200])
        for name in ("DI_OLD", "DI_NEXT"):
            denied = await self.chat(name)
            self.assertEqual(denied.json()["error"]["code"], "rpm_limit")
        self.assertEqual((await self.chat("DI_BETA_NEXT")).status_code, 200)
        tags = [req.headers["x-litellm-session-id"] for req in self.calls]
        self.assertEqual(tags[0], tags[1])
        self.assertNotEqual(tags[0], tags[2])
        for req in self.calls:
            self.assertTrue(req.headers["authorization"] == "Bearer " + self.env["DI_UPSTREAM"])
        for path in ("/admin/status", "/admin/traces", "/admin/audit", "/metrics"):
            result = await self.client.get(path, headers=self.headers("INFER_ADMIN_KEY"))
            self.assertEqual(result.status_code, 200)
            self.assert_redacted(result.text)


class _RotatingGateway(Gateway):
    def __init__(self, backend, key, *, overlap=False):
        super().__init__([backend])
        self.api_key = key
        self.overlap = overlap

    def _config(self, folder):
        # Two completed fixture requests consume 7 tokens each, leaving exactly
        # one more conservative reservation for the final gateway.
        limits = f"max_concurrency=1\nrpm=3\ntpm={_RESERVED + 14}"
        if self.overlap:
            limits += '\nsecondary_key_env="DI_NEXT"'
        return super()._config(folder).replace("[[tenants]]", "[[tenants]]\n" + limits)

    def chat_as(self, key, **options):
        return self.request(_CHAT, key=key, body={**_BODY, **options})


@unittest.skipUnless(_SERVER, "Set INFERSHUTTLE_TEST_REDIS_SERVER for the process test")
class RollingRestartTests(unittest.TestCase):
    def test_overlap_and_revoke_preserve_stream_and_shared_quota(self):
        old, new = secrets.token_urlsafe(30), secrets.token_urlsafe(30)
        with (
            _isolated_redis(_SERVER) as (_, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("east", slots=4) as backend,
            ThreadPoolExecutor(1) as clients,
            ExitStack() as rollout,
        ):
            with _RotatingGateway(backend, old) as first:
                self.assertEqual(first.chat_as(new).status, 401)
                identity = first.admin("fleet-status")
                with patch.dict(os.environ, DI_NEXT=new):
                    both = rollout.enter_context(_RotatingGateway(backend, old, overlap=True))
                self.assertEqual(both.admin("fleet-status"), identity)
                for key in (old, new):
                    self.assertEqual(both.request("/v1/models", key=key).status, 200)

                backend.hold(after_first=True)
                stream = clients.submit(first.chat)
                try:
                    wait_for(lambda: backend.active == 1, "old-key stream")
                    first.admin("drain")
                    rejected = both.chat_as(new)
                    self.assertEqual(rejected.status, 429)
                    self.assertEqual(rejected.json()["error"]["code"], "concurrency_limit")
                    self.assertEqual(backend.requests, 1)
                finally:
                    backend.release()
                self.assertIn(b"[DONE]", stream.result().body)
                wait_for(lambda: first.status()["quota"]["active"] == 0, "old-key settlement")

            # The first request's 7 charged tokens put this larger reservation over TPM.
            over = both.chat_as(new, max_tokens=11)
            self.assertEqual(over.json()["error"]["code"], "tpm_limit")
            self.assertEqual(both.chat_as(new).status, 200)
            wait_for(lambda: both.status()["quota"]["active"] == 0, "new-key settlement")
            with _RotatingGateway(backend, new) as final:
                self.assertEqual(final.admin("fleet-status"), identity)
                both.admin("drain", "--wait", "5")
                rollout.close()
                self.assertEqual(final.chat_as(old).status, 401)
                self.assertEqual(final.chat_as(new).status, 200)
                wait_for(lambda: final.status()["quota"]["active"] == 0, "final settlement")
                exhausted = final.chat_as(new)
                self.assertEqual(exhausted.json()["error"]["code"], "rpm_limit")
                self.assertEqual(backend.requests, 3)
                self.assertFalse(backend.authorization_seen)
            for gateway in (first, both, final):
                for key in (old, new, gateway.admin_key):
                    self.assertFalse(key.encode() in gateway.logs, "Credential in process logs")
