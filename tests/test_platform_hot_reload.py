"""An old SSE must not consume the only healthy slot on a newly discovered peer."""

import asyncio
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import httpx

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, LocalGateway, wait_for
from infer.platform.config import load_config
from infer.platform.routing import Routes
from infer.platform.runtime import ControlError, Runtime
from infer.platform.server import create_app
from tests.test_platform_catalog import CatalogCase, pool

ALIAS = "Qwen/Qwen3-8B"
PROMPT = {"model": ALIAS, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 300}
CHAT = "/v1/chat/completions"


def source(name, port, *, slots=1, upstream="local-chat"):
    # A single call can fit in each pool but two cannot share either token budget.
    spec = pool(name, port, model=ALIAS, upstream=upstream, slots=slots)
    return spec + "token_capacity = 512\n"


def settings(port):
    return f"""[server]
port = {port}
catalog_dir = "pools.d"
reload_interval_s = 0.05
probe_interval_s = 0.1
queue_timeout_s = 0.3
[[tenants]]
id = "demo"
models = ["{ALIAS}"]
key_env = "INFER_API_KEY"
"""


class HeldStream(httpx.AsyncByteStream):
    def __init__(self):
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
        self.started.set()
        await self.resume.wait()
        yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


class HotReloadTests(CatalogCase, unittest.IsolatedAsyncioTestCase):
    async def test_protects_active_generation_and_owned_maintenance(self):
        self.source.write_text(source("east", 8000))
        self.add()
        self.source.write_text(source("west", 8001))
        current = self.run_cli("add", "west", "--file", self.source)
        cfg = self.root / "serve.toml"
        cfg.write_text(settings(14000))
        env = {"INFER_ADMIN_KEY": "a" * 32, "INFER_API_KEY": "b" * 32}
        self.enterContext(patch.dict(os.environ, env))
        config = load_config(cfg)
        transport = httpx.MockTransport(
            lambda _: httpx.Response(200, json={"data": [{"id": "local-chat"}]})
        )
        client = httpx.AsyncClient(transport=transport)
        runtime = Runtime(config, Routes(config), client=client, probes=client)
        self.addAsyncCleanup(runtime.close)
        # Drive reload explicitly so each rejected generation can be inspected.
        await runtime.pools.probe_once()
        ticket = runtime.pools.reserve("east", 300)
        generation = runtime.status()["pools"]["east"]["generation"]
        try:
            self.source.write_text(source("east", 8002))
            updated = self.run_cli(
                "replace", "local", "--file", self.source, "--revision", current["revision"]
            )
            with self.assertRaises(ControlError):
                await runtime.reload()
            state = runtime.status()["pools"]["east"]
            self.assertEqual(state["generation"], generation)
            self.assertEqual(state["in_flight_tokens"], 300)
        finally:
            ticket.release()
        await runtime.reload()
        await runtime.pools.probe_once()
        self.assertGreater(runtime.status()["pools"]["east"]["generation"], generation)
        runtime.change(True, pool_id="east", owner="maintenance-owner")
        self.run_cli("remove", "local", "--revision", updated["revision"])
        with self.assertRaises(ControlError):
            await runtime.reload()
        with self.assertRaises(ControlError):
            runtime.change(False, pool_id="east", owner="wrong-maintainer")
        self.assertEqual(runtime.status()["pools"]["east"]["drain_owner"], "maintenance-owner")
        runtime.change(False, pool_id="east", owner="maintenance-owner")
        await runtime.reload()
        self.assertEqual(set(runtime.status()["pools"]), {"west"})

    async def test_bad_source_repair_then_drain_with_last_slot_free(self):
        self.source.write_text(source("east", 8000))
        self.add()
        cfg = self.root / "serve.toml"
        cfg.write_text(settings(14000))
        stream = HeldStream()
        calls = []

        def backend(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "local-chat"}]})
            calls.append(request.url.port)
            if request.url.port == 8000:
                return httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, stream=stream
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "west"}}]})

        async def until(predicate):
            async with asyncio.timeout(4):
                while not predicate():
                    await asyncio.sleep(0.01)

        env = {"INFER_ADMIN_KEY": "a" * 32, "INFER_API_KEY": "b" * 32}
        self.enterContext(patch.dict(os.environ, env))
        config = load_config(cfg)
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        runtime = Runtime(config, Routes(config), client=upstream, probes=upstream)
        app = create_app(config, runtime=runtime)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )
        admin = {"Authorization": "Bearer " + env["INFER_ADMIN_KEY"]}
        tenant = {"Authorization": "Bearer " + env["INFER_API_KEY"]}
        original = runtime.revision
        call = asyncio.create_task(
            client.post(CHAT, json={**PROMPT, "stream": True}, headers=tenant)
        )
        try:
            await asyncio.wait_for(stream.started.wait(), 3)
            broken = self.directory / "west.toml"
            broken.write_text("[[pools]]\nid = 'private-marker")
            broken.chmod(0o600)
            await until(lambda: runtime.reload_failures > 0)
            self.assertTrue(runtime.ready)
            self.assertEqual(runtime.revision, original)
            self.assertNotIn("private-marker", json.dumps(runtime.status()))
            revision = self.run_cli("list", fail=True).split("current revision ")[1].split(")")[0]
            self.source.write_text(source("west", 8001))
            updated = self.run_cli(
                "replace", "west", "--file", self.source, "--revision", revision
            )
            await until(lambda: "west" in runtime.pools.available(ALIAS))
            self.assertIsNone(runtime.reload_error)
            self.assertNotEqual(runtime.revision, original)
            drained = await client.post("/admin/pools/east/drain", headers=admin)
            self.assertEqual(drained.status_code, 200)
            fresh = await client.post(CHAT, json=PROMPT, headers=tenant)
            self.assertEqual(fresh.status_code, 200)
            self.assertEqual(fresh.headers["x-infershuttle-pool"], "west")
            self.assertEqual(fresh.json()["model"], ALIAS)
            self.run_cli("remove", "local", "--revision", updated["revision"])
            self.assertEqual((await client.post("/admin/reload", headers=admin)).status_code, 409)
            self.assertEqual(runtime.status()["pools"]["east"]["in_flight"], 1)
        finally:
            stream.resume.set()
            complete = await asyncio.wait_for(call, 3)
        self.assertIn(b"data: [DONE]", complete.content)
        await until(lambda: set(runtime.status()["pools"]) == {"west"})
        self.assertTrue(runtime.ready)
        self.assertIsNone(runtime.reload_error)
        self.assertEqual(runtime.status()["admission"]["active"], 0)
        self.assertEqual(calls, [8000, 8001])


class CatalogGateway(LocalGateway):
    """Use the public catalog command before and after the server starts."""

    def _config(self, folder):
        self.directory = folder / "pools.d"
        self.staging = folder / "incoming.toml"
        self.publish(self.backends[0])
        return settings(self.port)

    def catalog(self, *args):
        result = subprocess.run(
            ["./di", "catalog", "--directory", self.directory, *args],
            cwd=ROOT,
            env={**os.environ, "DI_PYTHON": sys.executable},
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        self.revision = json.loads(result.stdout)["revision"]

    def publish(self, backend, *, resize=False):
        port = httpx.URL(backend.base_url).port
        self.staging.write_text(
            source(backend.name, port, slots=2 if resize else 1, upstream=backend.model)
        )
        if resize:
            self.catalog(
                "replace", backend.name, "--file", self.staging, "--revision", self.revision
            )
        else:
            self.catalog("add", backend.name, "--file", self.staging)


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for loopback HTTP")
class LiveHotReload(unittest.TestCase):
    def test_single_peer_takes_traffic_before_original_stream_finishes(self):
        with (
            LocalBackend("east", model="upstream/east") as east,
            LocalBackend("west", model="upstream/west") as west,
            CatalogGateway([east]) as gateway,
            httpx.Client(base_url=gateway.root_url, trust_env=False, timeout=10) as client,
        ):
            tenant = {"Authorization": "Bearer " + gateway.api_key}
            admin = {"Authorization": "Bearer " + gateway.admin_key}
            east.hold(after_first=True)
            first = gateway.status()["pools"]["east"]
            with client.stream(
                "POST", CHAT, headers=tenant, json={**PROMPT, "stream": True}
            ) as stream:
                lines = stream.iter_lines()
                try:
                    self.assertIn("east", next(lines))
                    gateway.publish(west)
                    wait_for(
                        lambda: gateway.status()["pools"].get("west", {}).get("ready"), "peer"
                    )
                    gateway.publish(east, resize=True)
                    wait_for(
                        lambda: gateway.status()["pools"]["east"]["configured_slots"] == 2,
                        "resize",
                    )
                    state = client.post("/admin/pools/east/drain", headers=admin).json()["pools"]
                    self.assertEqual(state["east"]["generation"], first["generation"])
                    self.assertEqual(state["east"]["in_flight"], 1)
                    self.assertEqual(state["west"]["available_slots"], 1)
                    fresh = client.post(CHAT, headers=tenant, json=PROMPT)
                    self.assertEqual(fresh.status_code, 200)
                    self.assertEqual(fresh.headers["x-infershuttle-pool"], "west")
                    self.assertEqual(fresh.json()["model"], ALIAS)
                finally:
                    east.release()
                self.assertIn("data: [DONE]", list(lines))
            gateway.catalog("remove", "east", "--revision", gateway.revision)
            wait_for(lambda: set(gateway.status()["pools"]) == {"west"}, "retirement")
            self.assertEqual(gateway.status()["admission"]["active"], 0)
            self.assertEqual((east.requests, west.requests), (1, 1))
