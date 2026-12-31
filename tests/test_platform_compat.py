"""Declared model contracts, synthetic probes, and routing to mixed-capability pools."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from benchmarks.drill.backend import LocalBackend, _Handler
from benchmarks.drill.harness import ROOT, LocalGateway
from infer.platform import catalog, compat
from infer.platform.config import Model, load_config, parse_pool
from infer.platform.pools import PoolSpec
from infer.platform.routing import Routes
from infer.platform.runtime import Runtime
from infer.platform.server import create_app
from tests.test_platform_catalog import CatalogCase, pool

MODEL = Model("chat", contract="edition-2")
SPEC = PoolSpec(
    "east",
    MODEL.id,
    "org/upstream",
    "https://east.invalid/v1",
    contract=MODEL.contract,
    context_limit=4096,
    supports_tools=True,
    api_key="upstream-private-marker",
)
MODELS = {"data": [{"id": SPEC.upstream_model, "max_model_len": 8192}]}
TEXT = {"choices": [{"message": {"role": "assistant", "content": "private-marker"}}]}


def function_response(name="verify_pool", arguments="{}"):
    call = {"id": "fixed", "type": "function", "function": {"name": name, "arguments": arguments}}
    message = {"role": "assistant", "tool_calls": [call]}
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


class Contracts(CatalogCase, unittest.TestCase):
    def test_legacy_and_strict_aliases_and_limits(self):
        legacy = Model("chat")
        unverified = replace(SPEC, contract=None, supports_tools=None, context_limit=None)
        self.assertIsNone(compat.mismatch(legacy, unverified, tokens=100000, tools=True))
        self.assertEqual(compat.describe(legacy, unverified)["contract"], "not_required")
        self.assertEqual(compat.mismatch(MODEL, unverified), "contract_missing")
        self.assertEqual(
            compat.mismatch(MODEL, replace(SPEC, contract="old")), "contract_mismatch"
        )
        self.assertEqual(compat.mismatch(MODEL, replace(SPEC, model="other")), "model_mismatch")
        self.assertIsNone(compat.mismatch(MODEL, SPEC, tokens=4096, tools=True))
        self.assertEqual(compat.mismatch(MODEL, SPEC, tokens=4097), "context_limit")
        self.assertEqual(compat.mismatch(legacy, SPEC, tokens=4097), "context_limit")
        for capacity in (None, 65536):
            large = replace(SPEC, context_limit=capacity)
            self.assertEqual(compat.mismatch(MODEL, large, tokens=32769), "context_limit")
        no_tools = replace(SPEC, supports_tools=False)
        self.assertIsNone(compat.mismatch(MODEL, no_tools))
        self.assertEqual(compat.mismatch(legacy, no_tools, tools=True), "tools_unsupported")
        pending = replace(SPEC, supports_tools=None)
        self.assertEqual(compat.mismatch(MODEL, pending, tools=True), "tools_unknown")
        summary = compat.describe(MODEL, pending)
        self.assertEqual(summary["contract"], "matched")
        self.assertTrue(summary["eligible"])
        self.assertFalse(summary["tool_eligible"])
        self.assertIsNone(summary["supports_tools"])
        self.assertEqual(summary["evidence"], "declared")
        for text in (SPEC.contract, SPEC.api_key, SPEC.base_url):
            self.assertNotIn(text, json.dumps(summary))

    def test_tool_history_and_no_op_fields(self):
        for data in (
            {"tools": [{"type": "function"}]},
            {"tool_choice": "required"},
            {"tool_choice": {"type": "function"}},
            {"parallel_tool_calls": True},
            {"messages": [{"role": "assistant", "tool_calls": [{"id": "call"}]}]},
            {"messages": [{"role": "tool", "content": "result"}]},
        ):
            self.assertTrue(compat.needs_tools(data))
        self.assertFalse(
            compat.needs_tools(
                {
                    "tools": [],
                    "parallel_tool_calls": False,
                    "tool_choice": "none",
                    "messages": [{"role": "user", "content": "tool calls"}],
                }
            )
        )

    def test_catalog_keeps_false_separate_from_missing(self):
        self.source.write_text(
            pool("east")
            + 'contract="edition-2"\ncontext_limit=4096\nsupports_tools=false\nversion="deploy-7"\n'
            + pool("west", 8001)
        )
        revision = self.add()["revision"]
        east, west = map(parse_pool, catalog.read_pools(self.directory))
        self.assertEqual(east.contract, MODEL.contract)
        self.assertEqual(east.version, "deploy-7")
        self.assertEqual(east.context_limit, 4096)
        self.assertIs(east.supports_tools, False)
        self.assertIsNone(west.supports_tools)
        for invalid in (
            'contract="bad contract"',
            'supports_tools="yes"',
            "context_limit=true",
            "context_limit=0",
        ):
            self.source.write_text(pool("east") + invalid)
            self.run_cli(
                "replace", "local", "--file", self.source, "--revision", revision, fail=True
            )
        self.assertEqual(self.run_cli("list")["revision"], revision)


class Probe(unittest.IsolatedAsyncioTestCase):
    async def probe(self, handler, spec=SPEC, **kwargs):
        result = await compat.verify_pool(
            MODEL, spec, transport=httpx.MockTransport(handler), **kwargs
        )
        for private in ("private-marker", "east.invalid", MODEL.contract):
            self.assertNotIn(private, json.dumps(result))
        return result

    async def test_forced_tool_is_checked_without_executing_or_replaying_it(self):
        requests = []

        def handle(request):
            requests.append(request)
            self.assertNotIn("cookie", request.headers)
            self.assertEqual(request.headers["Authorization"], "Bearer " + SPEC.api_key)
            if request.method == "GET":
                self.assertEqual(request.url.path, "/v1/models")
                return httpx.Response(
                    200, json=MODELS, headers={"Set-Cookie": "token=private-marker"}
                )
            body = json.loads(request.content)
            self.assertEqual(body["model"], SPEC.upstream_model)
            self.assertFalse(body["stream"])
            self.assertNotIn(b"private-marker", request.content)
            if "tools" in body:
                self.assertEqual(body["tool_choice"]["function"]["name"], "verify_pool")
                return httpx.Response(200, json=function_response())
            return httpx.Response(200, json=TEXT)

        result = await self.probe(handle, tools=True)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(
            result["observed"],
            {
                "models": True,
                "text": True,
                "tools": True,
                "advertised_context_limit": 8192,
            },
        )
        self.assertEqual(len(requests), 3)
        self.assertEqual([json.loads(r.content)["max_tokens"] for r in requests[1:]], [16, 64])

    async def test_unverified_contract_cannot_trigger_any_network_traffic(self):
        for spec in (replace(SPEC, contract="wrong"), replace(SPEC, supports_tools=None)):
            result = await self.probe(lambda _: self.fail("unexpected I/O"), spec, tools=True)
            self.assertEqual(result["status"], "fail")
            self.assertIsNone(result["observed"]["models"])

    async def test_probe_uses_alias_window_even_when_legacy_routing_has_no_limit(self):
        model = Model("chat", max_model_len=2048, max_output_tokens=512)
        for pool_limit, advertised, required, passes in (
            (None, 256, 2048, False),
            (None, 2047, 2048, False),
            (None, 2048, 2048, True),
            (None, None, 2048, True),
            (256, 256, 256, True),
            (512, 256, 512, False),
            (4096, 2048, 2048, True),
        ):
            with self.subTest(pool_limit=pool_limit, advertised=advertised):
                spec = replace(SPEC, contract=None, context_limit=pool_limit)
                row = {"id": spec.upstream_model}
                if advertised is not None:
                    row["max_model_len"] = advertised
                calls = []

                def handle(req, row=row, calls=calls):
                    calls.append(req.method)
                    return httpx.Response(
                        200, json={"data": [row]} if req.method == "GET" else TEXT
                    )

                result = await compat.verify_pool(
                    model, spec, transport=httpx.MockTransport(handle)
                )
                self.assertEqual(result["required_context_limit"], required)
                self.assertEqual(result["observed"]["advertised_context_limit"], advertised)
                self.assertEqual(result["status"], "pass" if passes else "fail")
                self.assertEqual(calls, ["GET", "POST"] if passes else ["GET"])
                if not passes:
                    self.assertEqual(result["reason"], "advertised_context_too_small")
                    self.assertIn(f"context_limit = {advertised}", result["hint"])
                    self.assertFalse(result["observed"]["models"])
                    self.assertIsNone(result["observed"]["text"])
                if pool_limit is None:
                    self.assertIsNone(result["declarations"]["effective_context_limit"])
                    self.assertIsNone(compat.mismatch(model, spec, tokens=2049))

    async def test_negative_results_do_not_leak_or_retry(self):
        for response, reason in (
            (
                httpx.Response(302, headers={"Location": "https://private-marker.invalid/v1"}),
                "upstream_status",
            ),
            (httpx.Response(403, text="private-marker"), "upstream_auth"),
            (httpx.Response(529, text="private-marker"), "upstream_busy"),
            (httpx.Response(200, text="private-marker"), "unexpected_response_type"),
            (
                httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    content=b'{"data":[],"data":[{"id":"org/upstream"}]}',
                ),
                "invalid_response",
            ),
            (httpx.Response(200, json={"data": []}), "model_not_listed"),
            (
                httpx.Response(
                    200, json={"data": [{"id": SPEC.upstream_model, "max_model_len": 1024}]}
                ),
                "advertised_context_too_small",
            ),
            (httpx.Response(200, json={"data": "a" * (1 << 20)}), "response_too_large"),
        ):
            calls = []

            def handle(request, calls=calls, response=response):
                calls.append(request)
                return response

            result = await self.probe(handle)
            self.assertEqual(result["reason"], reason)
            self.assertEqual(len(calls), 1)
            self.assertIsNone(result["observed"]["text"])

    async def test_insufficient_tool_responses_and_timeout(self):
        for invalid in (
            TEXT,
            function_response("different"),
            function_response(arguments='{"side_effect":true}'),
            function_response(arguments="private-marker"),
        ):
            messages = iter([MODELS, TEXT, invalid])
            result = await self.probe(
                lambda _, messages=messages: httpx.Response(200, json=next(messages)), tools=True
            )
            self.assertEqual(result["status"], "fail")
            self.assertTrue(result["observed"]["text"])
            self.assertFalse(result["observed"]["tools"])

        async def stalled(_):
            await asyncio.Event().wait()

        result = await self.probe(stalled, timeout=0.02)
        self.assertEqual(result["reason"], "timeout")


class Admission(CatalogCase, unittest.IsolatedAsyncioTestCase):
    async def test_same_model_name_different_contract_context_and_tools(self):
        called = []

        def handle(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "local-chat"}]})
            called.append(request.url.port)
            return httpx.Response(200, json=TEXT)

        cfg = self.root / "serve.toml"
        cfg.write_text(
            """[[models]]
id="chat"
contract="edition-2"
[[tenants]]
id="demo"
models=["chat"]
key_env="INFER_CHAT_KEY"
"""
            + pool("east", 8000)
            + 'contract="edition-2"\nsupports_tools=true\ncontext_limit=1024\n'
            + pool("west", 8001)
            + 'contract="edition-2"\nsupports_tools=false\ncontext_limit=128\n'
            + pool("legacy", 8002)
            + 'contract="edition-1"\nsupports_tools=true\ncontext_limit=8192\n'
        )
        env = {"INFER_ADMIN_KEY": "a" * 32, "INFER_CHAT_KEY": "b" * 32}
        self.enterContext(patch.dict(os.environ, env))
        config = load_config(cfg)
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        runtime = Runtime(config, Routes(config), client=upstream, probes=upstream)
        app = create_app(config, runtime=runtime)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": "Bearer " + env["INFER_CHAT_KEY"]},
            )
        )
        status = runtime.status()["pools"]
        self.assertFalse(status["legacy"]["ready"])
        self.assertEqual(status["legacy"]["blocked"], "contract_mismatch")
        self.assertEqual(status["legacy"]["capabilities"]["contract"], "mismatch")
        self.assertTrue(status["west"]["ready"])
        self.assertFalse(status["west"]["capabilities"]["tool_eligible"])
        path = "/v1/chat/completions"
        short = {
            "model": "chat",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
        }
        long = {**short, "max_tokens": 256}
        tools = {**short, "tools": [{"type": "function", "function": {"name": "ping"}}]}
        self.assertEqual((await client.post(path, json=long)).status_code, 200)
        self.assertEqual((await client.post(path, json=tools)).status_code, 200)
        runtime.change(True, pool_id="east")
        self.assertEqual((await client.post(path, json=short)).status_code, 200)
        self.assertEqual((await client.post(path, json=long)).status_code, 503)
        self.assertEqual((await client.post(path, json=tools)).status_code, 503)
        impossible = await client.post(path, json={**short, "max_tokens": 2048})
        self.assertEqual(impossible.status_code, 422)
        self.assertEqual(impossible.json()["error"]["code"], "no_compatible_pool")
        self.assertEqual(called, [8000, 8000, 8001])


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for loopback HTTP")
class LiveProbe(unittest.TestCase):
    def test_short_pool_with_same_alias_requires_an_explicit_limit_before_failover(self):
        # Use the shipped model and tenant declarations, never its listening or backend ports.
        template = (ROOT / "configs/serve.single.toml").read_text()
        declarations = template[template.index("[[models]]") : template.index("[[pools]]")]
        model = "Qwen/Qwen3-0.6B"
        alias = "qwen3-0.6b"
        send = _Handler._send

        def advertise(handler, status, body, *args):
            if handler.path == "/v1/models" and status == 200:
                body["data"][0]["max_model_len"] = (
                    256 if handler.server.backend.name == "b" else 2048
                )
            return send(handler, status, body, *args)

        class Gateway(LocalGateway):
            def _config(self, folder):
                self.config_path = folder / "gateway.toml"
                return f"[server]\nport={self.port}\n" + path.read_text()

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(_Handler, "_send", advertise),
            LocalBackend("a", model=model) as a,
            LocalBackend("b", model=model) as b,
        ):
            path = Path(root) / "check.toml"
            pools = {
                backend.name: (
                    f'[[pools]]\nid="{backend.name}"\nmodel="{alias}"\n'
                    f'upstream_model="{model}"\nbase_url="{backend.base_url}"\n'
                )
                for backend in (a, b)
            }
            declarations += pools["a"] + pools["b"]
            env = {
                **os.environ,
                "DI_PYTHON": sys.executable,
                "INFER_ADMIN_KEY": "a" * 32,
                "INFER_API_KEY": "b" * 32,
            }
            for suffix, code in (("", 1), ("context_limit=256\n", 0)):
                path.write_text(declarations + suffix)
                probe = subprocess.run(
                    ["./di", "verify-pool", "--config", path, "--pool", "b"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(probe.returncode, code, probe.stderr)
                result = json.loads(probe.stdout)
                self.assertEqual(result["observed"]["advertised_context_limit"], 256)
                if code:
                    self.assertEqual(result["reason"], "advertised_context_too_small")
                    self.assertEqual(result["required_context_limit"], 2048)
                    self.assertIn("context_limit = 256", result["hint"])
                    self.assertEqual(b.requests, 0)
                else:
                    self.assertEqual(result["required_context_limit"], 256)
                    self.assertEqual(b.requests, 1)

            with Gateway([a, b]) as gateway:

                def chat(limit):
                    body = {
                        "model": alias,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": limit,
                    }
                    return gateway.request("/v1/chat/completions", key=gateway.api_key, body=body)

                before = chat(512)
                self.assertEqual(before.status, 200)
                self.assertEqual(before.headers["x-infershuttle-pool"], "a")
                drained = gateway.request("/admin/pools/a/drain", key=gateway.admin_key, body={})
                self.assertEqual(drained.status, 200)
                self.assertEqual(chat(512).status, 503)
                self.assertEqual(b.requests, 1)  # Only the short preflight request reached B.
                short = chat(16)
                self.assertEqual(short.status, 200)
                self.assertEqual(short.headers["x-infershuttle-pool"], "b")
                # A is now removed altogether, so the long request can never fit.
                saved = gateway.config_path.read_text()
                gateway.config_path.write_text(saved.replace(pools["a"], ""))
                reload_result = gateway.request("/admin/reload", key=gateway.admin_key, body={})
                self.assertEqual(reload_result.status, 200)
                result = chat(512)
                self.assertEqual(result.status, 422)
                self.assertEqual(result.json()["error"]["code"], "no_compatible_pool")
                self.assertEqual(b.requests, 2)

    def test_di_verify_pool_uses_only_synthetic_requests(self):
        with (
            tempfile.TemporaryDirectory() as root,
            LocalBackend("east", model="org/upstream") as backend,
        ):
            path = Path(root) / "staging.toml"
            path.write_text(f"""[[tenants]]
id="demo"
models=["chat"]
key_env="INFER_CHAT_KEY"
[[pools]]
id="east"
model="chat"
upstream_model="org/upstream"
base_url="{backend.base_url}"
supports_tools=true
""")
            env = {
                **os.environ,
                "DI_PYTHON": sys.executable,
                "INFER_ADMIN_KEY": "a" * 32,
                "INFER_CHAT_KEY": "b" * 32,
            }
            command = ["./di", "verify-pool", "--config", path, "--pool", "east"]
            for extra, code in (([], 0), (["--tools"], 1), (["--timeout", "nan"], 2)):
                result = subprocess.run(
                    command + extra,
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, code)
                output = result.stdout + result.stderr
                for value in (backend.base_url, env["INFER_ADMIN_KEY"], env["INFER_CHAT_KEY"]):
                    self.assertNotIn(value, output)
                if code < 2:
                    body = json.loads(result.stdout)
                    self.assertTrue(body["observed"]["text"])
                    self.assertIs(body["observed"]["tools"], None if not extra else False)
            # The backend ignores the requested function. A text-only 200 must fail --tools.
            self.assertEqual(backend.requests, 3)
            self.assertFalse(backend.authorization_seen)
