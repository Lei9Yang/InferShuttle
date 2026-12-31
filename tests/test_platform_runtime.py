"""Serving contract checks across authentication, routing, lifecycle and streaming."""

import asyncio
import json
import os
import secrets
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from infer.platform import admin
from infer.platform.config import load_config
from infer.platform.routing import Routes
from infer.platform.runtime import Runtime
from infer.platform.server import create_app

SETTINGS = """
[server]
metrics_key_env="DI_READ"
strategy="token-aware"
max_body_bytes=1024
failure_threshold=2
probe_interval_s=10
request_timeout_s=2
first_token_timeout_s=0.04
[[tenants]]
id="alpha"
key_env="DI_ALPHA"
models=["team/chat"]
[[tenants]]
id="beta"
key_env="DI_BETA"
models=["team/other"]
[[models]]
id="team/chat"
contract="revision1"
default_output_tokens=20
[[pools]]
id="east"
api_key_env="DI_POOL"
model="team/chat"
upstream_model="worker"
base_url="http://east:8000/v1"
contract="revision1"
supports_tools=true
slots=1
[[pools]]
id="west"
model="team/chat"
upstream_model="worker"
base_url="http://west:8000/v1"
contract="revision1"
supports_tools=true
slots=1
[[pools]]
id="other"
model="team/other"
upstream_model="worker"
base_url="http://other:8000/v1"
slots=1
"""
CHAT = "/v1/chat/completions"
BODY = {"model": "team/chat", "messages": [{"role": "user", "content": "private-input"}]}
MESSAGE = {"role": "assistant", "content": "private-output"}
REPLY = {
    "model": "worker",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": MESSAGE, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 8, "completion_tokens": 3},
}


def chunk(text, reason=None):
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": reason}
    return b"data: " + json.dumps({"model": "worker", "choices": [choice]}).encode() + b"\n\n"


class Slow(httpx.AsyncByteStream):
    def __init__(self, visible=False):
        self.visible = visible
        self.closed = False

    async def __aiter__(self):
        yield chunk("first" if self.visible else "")
        await asyncio.sleep(5)

    async def aclose(self):
        self.closed = True


class Fixture:
    def setUp(self):
        self.env = {
            k: secrets.token_hex(20)
            for k in ("INFER_ADMIN_KEY", "DI_READ", "DI_ALPHA", "DI_BETA", "DI_POOL")
        }
        self.enterContext(patch.dict(os.environ, self.env))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "serve.toml"
        self.path.write_text(SETTINGS)

    def headers(self, key="DI_ALPHA"):
        return {"Authorization": "Bearer " + self.env[key]}


class AdminClientTests(unittest.TestCase):
    def test_show_only_recognized_control_errors(self):
        for reason in ("pool_probe_stale", "sensitive-marker", ["invalid"], None):
            response = httpx.Response(
                409, json={"error": {"code": reason, "message": "sensitive-marker"}}
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 409") as caught:
                admin._read(response)
            detail = str(caught.exception)
            self.assertNotIn("sensitive-marker", detail)
            self.assertEqual("pool_probe_stale" in detail, reason == "pool_probe_stale")
        with self.assertRaisesRegex(RuntimeError, "HTTP 502"):
            admin._read(httpx.Response(502, content=b"<html>"))


class ConfigTests(Fixture, unittest.TestCase):
    def test_initial_shared_manifest_requires_one_compatible_pool_per_alias(self):
        shared = SETTINGS.replace(
            "[server]", '[server]\nshared_pools=true\nredis_url_env="DI_REDIS"'
        ).replace("[[pools]]", '[[pools]]\nversion="v1"')
        with patch.dict(os.environ, DI_REDIS="redis://127.0.0.1:6379/0"):
            self.path.write_text(shared.replace('contract="revision1"', 'contract="future"', 1))
            with self.assertRaisesRegex(ValueError, "compatible shared pool"):
                load_config(self.path)
            self.path.write_text(
                shared.replace(
                    'contract="revision1"\nsupports_tools=true',
                    'contract="future"\nsupports_tools=true',
                    1,
                )
            )
            self.assertEqual(len(load_config(self.path).pools), 3)

    def test_credentials_never_in_repr_or_diagnostic(self):
        cfg = load_config(self.path)
        for secret in self.env.values():
            self.assertNotIn(secret, repr(cfg))
        self.assertNotIn("http://east", repr(cfg))
        self.path.write_text(SETTINGS + 'api_key="' + self.env["DI_POOL"] + '"')
        with self.assertRaises(ValueError) as ctx:
            load_config(self.path)
        self.assertNotIn(self.env["DI_POOL"], str(ctx.exception))
        self.path.write_text(SETTINGS)
        for name in self.env:
            if name == "DI_ALPHA":
                continue
            with (
                patch.dict(os.environ, {name: self.env["DI_ALPHA"]}),
                self.assertRaises(ValueError),
            ):
                load_config(self.path)

    def test_invalid_type_route_coverage_and_limits(self):
        for before, after in (
            ("[server]", "[server]\nrequest_timeot_s=1"),
            ("slots=1", "slots=true"),
            ("slots=1", "slots=-1"),
            ("probe_interval_s=10", "probe_interval_s=nan"),
            ("[server]", '[server]\nready_policy="ale"'),
            ("[server]", '[server]\nredis_registration="join"'),
            ("[server]", '[server]\nredis_registration="reset"'),
            ("first_token_timeout_s=0.04", "first_token_timeout_s=0"),
            ('id="west"', 'id="east"'),
            ('id="beta"', 'id="alpha"'),
            ('models=["team/other"]', 'models=["private"]'),
            ('"DI_POOL"', '"DI_POOL?x=1"'),
            ('"DI_POOL"', '"DI_UNCONFIGURED_KEY"'),
            ("http://other:8000", "https://secret@other:8000"),
            ('"http://east:8000/v1"', '"file:///etc/hosts"'),
            ("default_output_tokens=20", "default_output_tokens=8192"),
            ("[server]", "[server]\nshared_pools=true"),
            ("[server]", '[server]\nshared_pools=true\nredis_url_env="DI_REDIS"'),
            ("[server]", '[server]\nredis_url_env="DI_REDIS"'),
        ):
            with self.subTest(after=after):
                self.path.write_text(SETTINGS.replace(before, after))
                with patch.dict(os.environ, DI_REDIS="redis://localhost:6379/1?db=2"):
                    with self.assertRaises(ValueError):
                        load_config(self.path)


class GatewayTests(Fixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config = load_config(self.path)
        self.calls = []
        self.responses = []
        self.routes = Routes(self.config)
        self.rt = Runtime(
            self.config,
            self.routes,
            client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle), trust_env=False),
            probes=httpx.AsyncClient(transport=httpx.MockTransport(self.handle), trust_env=False),
        )
        app = create_app(self.config, runtime=self.rt)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )
        self.admin = self.headers("INFER_ADMIN_KEY")

    def handle(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "worker"}]})
        self.calls.append(request)
        if self.responses:
            return self.responses.pop(0)
        return httpx.Response(200, json=REPLY)

    async def post(self, fields=None, **kwargs):
        return await self.client.post(
            CHAT, json=BODY | (fields or {}), headers=self.headers() | kwargs
        )

    def idle(self):
        self.assertEqual(self.rt.admission.snapshot()["active"], 0)
        self.assertFalse(any(v["in_flight"] for v in self.rt.pools.status().values()))
        self.assertTrue(all(not p.pending for p in self.routes.policies.values()))

    async def test_readiness_is_per_alias_and_can_gate_a_rollout(self):
        self.rt.change(True, pool_id="other")
        self.assertEqual((await self.client.get("/readyz")).status_code, 200)
        self.rt.config = replace(
            self.config, server=replace(self.config.server, ready_policy="all")
        )
        self.assertEqual((await self.client.get("/readyz")).status_code, 503)
        self.assertEqual((await self.client.get("/livez")).status_code, 200)
        self.assertEqual(
            self.rt.status()["ready_by_model"], {"team/chat": True, "team/other": False}
        )
        self.rt.change(False, pool_id="other")
        self.assertEqual((await self.client.get("/readyz")).status_code, 200)

    async def test_mutations_are_audited_without_operator_or_untrusted_identifiers(self):
        async def audit(params=""):
            return await self.client.get("/admin/audit" + params, headers=self.admin)

        self.assertEqual((await audit()).json()["events"], [])
        for key in ("DI_ALPHA", "DI_READ"):
            self.assertEqual(
                (await self.client.get("/admin/audit", headers=self.headers(key))).status_code,
                401,
            )
        denied = await self.client.post("/admin/drain", headers=self.headers())
        self.assertEqual(denied.status_code, 401)
        self.assertNotIn("x-infershuttle-audit-id", denied.headers)
        self.assertEqual((await audit()).json()["events"], [])
        owner = secrets.token_hex(16)
        headers = self.admin | {"X-Drain-Owner": owner}
        changed = await self.client.post("/admin/pools/east/drain", headers=headers)
        self.assertEqual(changed.status_code, 200)
        request_id = changed.headers["X-InferShuttle-Audit-Id"]
        failed = await self.client.post("/admin/pools/untrusted/drain", headers=headers)
        self.assertEqual(failed.status_code, 404)
        result = await audit()
        self.assertEqual(len(result.json()["events"]), 2)
        self.assertIn(request_id, result.text)
        self.assertNotIn(owner, result.text)
        self.assertNotIn("untrusted", result.text)
        self.assertEqual(len((await audit("?limit=1")).json()["events"]), 1)
        self.assertEqual((await audit("?limit=257")).status_code, 400)

    async def test_scopes_headers_and_alias(self):
        for name in ("DI_READ", "DI_ALPHA", "DI_POOL"):
            response = await self.client.get("/admin/status", headers=self.headers(name))
            self.assertEqual(response.status_code, 401)
        for name in ("DI_READ", "INFER_ADMIN_KEY", "DI_POOL"):
            response = await self.client.get("/v1/models", headers=self.headers(name))
            self.assertEqual(response.status_code, 401)
        denied = await self.client.post(CHAT, json=BODY, headers=self.headers("DI_BETA"))
        self.assertEqual(denied.status_code, 404)
        dup = [("Authorization", h["Authorization"]) for h in (self.headers(), self.admin)]
        self.assertEqual((await self.client.get("/admin/status", headers=dup)).status_code, 401)
        self.assertEqual(len(self.calls), 0)
        self.rt.change(True, pool_id="west")
        result = await self.post({"metadata": {"session_id": "never-forward"}}, cookie="private")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["model"], "team/chat")
        request = self.calls[0]
        self.assertEqual(request.headers["authorization"], "Bearer " + self.env["DI_POOL"])
        self.assertNotIn("cookie", request.headers)
        self.assertNotIn("x-litellm-session-id", request.headers)
        self.assertNotIn("metadata", json.loads(request.content))
        self.assertEqual(json.loads(request.content)["max_tokens"], 20)
        self.assertEqual(json.loads(request.content)["model"], "worker")
        self.assertEqual(request.headers["traceparent"], result.headers["traceparent"])
        instance = self.rt.status()["instance_id"]
        self.assertRegex(instance, r"^[a-f0-9]{32}$")
        self.assertNotEqual(instance, self.rt.revision)
        for reply in (result, denied, await self.client.get("/v1/models")):
            self.assertEqual(reply.headers.get_list("X-InferShuttle-Instance"), [instance])
        self.assertNotIn("x-infershuttle-instance", request.headers)
        for url in ("/admin/status", "/admin/traces", "/metrics"):
            trace = await self.client.get(url, headers=self.admin)
            for text in [*self.env.values(), "private-input", "private-output", "never-forward"]:
                self.assertNotIn(text, trace.text)
        self.idle()

    async def test_one_retry_before_output_and_none_for_tools(self):
        self.responses = [httpx.Response(529, text="private upstream")]
        response = await self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len({r.url.host for r in self.calls}), 2)
        self.assertTrue(all(p["request_failures"] == 0 for p in self.rt.pools.status().values()))
        self.responses = [httpx.Response(503, text="private upstream")]
        failure = await self.post(
            {"tools": [{"type": "function", "function": {"name": "query"}}]}
        )
        self.assertEqual(failure.status_code, 502)
        self.assertNotIn("private upstream", failure.text)
        self.assertEqual(len(self.calls), 3)
        self.idle()

    async def test_blank_prelude_times_out_and_retries_on_another_pool(self):
        slow = Slow()
        self.responses = [
            httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=slow),
            httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=chunk("winner", "stop") + b"data: [DONE]\n\n",
            ),
        ]
        response = await self.post({"stream": True})
        self.assertIn("winner", response.text)
        self.assertEqual(response.text.count("[DONE]"), 1)
        self.assertTrue(slow.closed)
        self.assertEqual(len({c.url.host for c in self.calls}), 2)
        self.assertEqual(self.rt.observer.recent()[0]["outcome"], "ok")
        self.idle()

    async def test_active_stream_cancellation_and_cleanup(self):
        slow = Slow(visible=True)
        self.responses = [
            httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=slow)
        ]
        task = asyncio.create_task(self.post({"stream": True}))
        for _ in range(20):
            await asyncio.sleep(0.005)
            if self.calls:
                break
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(slow.closed)
        self.assertEqual(self.rt.observer.recent()[0]["outcome"], "cancelled")
        self.idle()

    async def test_roles_maintenance_revision_and_one_bad_reload(self):
        response = await self.client.get("/admin/status", headers=self.admin)
        state = response.json()
        self.assertEqual(state["effective_strategy"]["team/chat"], "load-aware")
        headers = self.admin | {"If-Match": response.headers["etag"]}
        self.assertEqual(
            (await self.client.post("/admin/drain", headers=headers)).status_code, 200
        )
        self.assertEqual(
            (await self.client.post("/admin/resume", headers=headers)).status_code, 412
        )
        self.assertEqual((await self.client.get("/readyz")).status_code, 503)
        self.assertEqual((await self.client.get("/livez")).status_code, 200)
        self.assertEqual((await self.post()).status_code, 503)
        self.assertEqual(
            (await self.client.post("/admin/resume", headers=self.admin)).status_code, 200
        )
        self.assertEqual(
            (await self.client.get("/admin/fleet", headers=self.admin)).status_code, 409
        )
        old = self.rt.revision
        self.path.write_text(
            SETTINGS.replace('contract="revision1"\nsupports', 'contract="bad"\nsupports')
        )
        bad = await self.client.post("/admin/reload", headers=self.admin)
        self.assertEqual(bad.status_code, 409)
        self.assertEqual(self.rt.revision, old)
        self.assertTrue(self.rt.reload_error)
        self.assertEqual((await self.post()).status_code, 200)
        self.path.write_text(SETTINGS.replace("slots=1", "slots=3"))
        self.assertEqual(
            (await self.client.post("/admin/reload", headers=self.admin)).status_code, 200
        )
        self.assertNotEqual(self.rt.revision, old)
        self.assertIsNone(self.rt.reload_error)
        self.assertEqual(self.rt.pools.capacity("team/chat")[0], 6)
        self.idle()

    async def test_errors_before_routing_do_not_touch_upstream(self):
        self.assertEqual((await self.post({"nvext": {"agent_kv": {}}})).status_code, 400)
        self.assertEqual((await self.post({"stream": "yes"})).status_code, 400)
        self.assertEqual((await self.post({"user": "x" * 1100})).status_code, 413)
        self.assertEqual((await self.post({"model": "private-model-id"})).status_code, 404)
        self.assertEqual(len(self.calls), 0)
        self.assertNotIn("private-model-id", self.rt.observer.render().decode())
        self.idle()
