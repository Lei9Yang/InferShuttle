"""Bounded smoke probes and a single client across a live pool replacement."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import httpx

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, wait_for
from infer.platform import smoke
from tests.test_platform_hot_reload import ALIAS, CatalogGateway

KEY = "example-key-not-for-output"
TEXT = "private-model-reply"
FINAL = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
DONE = b"data: [DONE]\n\n"
DELTA = ('data: {"choices":[{"delta":{"content":"' + TEXT + '"}}]}\n\n').encode()


def answer(request, *, events=DELTA + FINAL + DONE, headers=None):
    assert request.headers["authorization"] == "Bearer " + KEY
    if request.url.path == "/v1/models":
        return httpx.Response(200, json={"data": [{"id": "chat"}]}, headers={"Set-Cookie": "a=1"})
    assert "cookie" not in request.headers
    assert request.url.path == "/v1/chat/completions"
    body = json.loads(request.content)
    assert body["model"] == "chat" and body["max_tokens"] <= 32
    if body["stream"]:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream", **(headers or {})}, content=events
        )
    return httpx.Response(
        200,
        headers=headers,
        json={"choices": [{"message": {"content": TEXT}, "finish_reason": "stop"}]},
    )


class SmokeChecks(unittest.IsolatedAsyncioTestCase):
    async def run_probe(self, handler):
        return await smoke.run(
            smoke.DEFAULT_URL, "chat", KEY, transport=httpx.MockTransport(handler)
        )

    async def test_compatible_chat_without_trace_headers_or_usage(self):
        result = await self.run_probe(answer)
        self.assertTrue(result["model_listed"])
        self.assertEqual(result["stream"]["text_events"], 1)
        self.assertTrue(result["stream"]["done"])
        self.assertIsNone(result["non_stream"]["trace_id"])
        self.assertNotIn(KEY, json.dumps(result))
        self.assertNotIn(TEXT, json.dumps(result))

    async def test_refuses_unsafe_urls_before_sending_anything(self):
        calls = []
        for bad in (
            "http://example.com/v1",
            "http://localhost/v1",
            "http://127.0.0.1:0/v1",
            "http://127.0.0.1:65536/v1",
            "http://127.0.0.1:1234/",
            "http://127.0.0.1@other.example/v1",
            "http://[::1]other.example/v1",
            "https://user:secret@example.com/v1",
            "https://example.com/v1?api_key=secret",
            "https://example.com/v1#fragment",
            "https://example.com/../v1",
            "https://example.com\\secret/v1",
        ):
            with self.assertRaises(smoke.SmokeError) as failure:
                await smoke.run(bad, "chat", KEY, transport=httpx.MockTransport(calls.append))
            self.assertNotIn("secret", str(failure.exception))
        self.assertFalse(calls)
        for url in ("http://[::1]:1234/v1/", "https://api.example.org/org/v1/"):
            self.assertEqual(smoke._endpoint(url), url[:-1])

    async def test_no_redirect_or_error_body_disclosure(self):
        for status in (302, 401, 503):
            calls = []

            def reject(request, status=status, calls=calls):
                calls.append(request.url.path)
                return httpx.Response(
                    status, text=TEXT, headers={"Location": "https://elsewhere.invalid/v1/" + KEY}
                )

            with self.assertRaises(smoke.SmokeError) as failure:
                await self.run_probe(reject)
            self.assertEqual(calls, ["/v1/models"])
            self.assertEqual(str(failure.exception), f"models - HTTP {status}")

    async def test_no_chat_if_model_list_is_invalid_missing_or_too_large(self):
        for data in ({"data": []}, {"data": "chat"}, {"data": [{"id": "x" * smoke.MAX_BYTES}]}):

            def respond(request, data=data):
                self.assertEqual(request.method, "GET")
                return httpx.Response(200, json=data)

            with self.assertRaisesRegex(smoke.SmokeError, "^models"):
                await self.run_probe(respond)

    async def test_interrupted_empty_and_malformed_sse_fail_closed(self):
        for body in (
            DELTA + FINAL,
            DELTA + DONE,
            FINAL + DONE,
            DELTA + FINAL + DELTA + DONE,
            DELTA + b'data: {"error":{"message":"secret"}}\n\n' + DONE,
            b"data: malformed\n\n" + FINAL + DONE,
            DELTA + FINAL.replace(b"stop", b"error") + DONE,
            DELTA + FINAL + DONE.rstrip(),
        ):
            with self.assertRaisesRegex(smoke.SmokeError, "^stream") as failure:
                await self.run_probe(lambda request, body=body: answer(request, events=body))
            self.assertNotIn(TEXT, str(failure.exception))
            self.assertNotIn("secret", str(failure.exception))

    async def test_invalid_trace_or_missing_gateway_headers(self):
        for h in (
            {"x-infershuttle-pool": "east"},
            {"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"},
            {"x-request-id": "bad value"},
        ):
            with self.assertRaisesRegex(smoke.SmokeError, "^non_stream"):
                await self.run_probe(lambda request, h=h: answer(request, headers=h))


class SmokeCli(unittest.TestCase):
    def test_unknown_key_option_not_repeated_in_usage(self):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            smoke.main(["--model", "chat", "--api-key", KEY])
        self.assertNotIn(KEY, err.getvalue())

    def test_no_credential_or_endpoint_in_error(self):
        for args in ([], ["--base-url", f"https://user:{KEY}@unit.invalid/v1"]):
            err = io.StringIO()
            with patch.dict(os.environ, {"INFER_API_KEY": ""}), redirect_stderr(err):
                self.assertEqual(smoke.main(["--model", "chat", *args]), 1)
            self.assertFalse(json.loads(err.getvalue())["ok"])
            self.assertNotIn(KEY, err.getvalue())


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for loopback CLI tests")
class LiveSmoke(unittest.TestCase):
    def probe(self, base_url, model, key, *, success=True):
        env = {
            **os.environ,
            "DI_PYTHON": sys.executable,
            "DI_SMOKE_TEST_KEY": key,
            "NO_PROXY": "",
            "no_proxy": "",
            "HTTP_PROXY": "http://127.0.0.1:1",
            "http_proxy": "http://127.0.0.1:1",
        }
        cmd = [
            "./di",
            "smoke",
            "--model",
            model,
            "--base-url",
            base_url,
            "--key-env",
            "DI_SMOKE_TEST_KEY",
        ]
        proc = subprocess.run(cmd, env=env, cwd=ROOT, timeout=15, capture_output=True, text=True)
        self.assertFalse(key in proc.stdout + proc.stderr)
        self.assertNotIn(" says hello", proc.stdout + proc.stderr)
        self.assertEqual(proc.returncode, 0 if success else 1, proc.stderr)
        result = json.loads(proc.stdout if success else proc.stderr)
        self.assertEqual(result["ok"], success)
        return result

    def test_one_client_from_first_pool_through_drain_and_removal(self):
        with (
            LocalBackend("east", model="upstream/east") as east,
            LocalBackend("west", model="upstream/west") as west,
            CatalogGateway([east]) as gateway,
        ):

            def check():
                result = self.probe(gateway.base_url, ALIAS, gateway.api_key)
                self.assertTrue(result["stream"]["done"])
                for kind in ("non_stream", "stream"):
                    self.assertTrue(result[kind]["request_id_present"])
                    trace = result[kind]["trace_id"]
                    self.assertRegex(trace, r"^[a-f0-9]{32}$")
                    rows = gateway.request(
                        f"/admin/traces?trace_id={trace}", key=gateway.admin_key
                    )
                    self.assertEqual(len(rows.json()["traces"]), 1)

            self.assertIn("401", self.probe(gateway.base_url, ALIAS, KEY, success=False)["error"])
            self.assertEqual(east.requests, 0)
            check()
            self.assertEqual(east.requests, 2)
            gateway.publish(west)
            wait_for(lambda: gateway.status()["pools"].get("west", {}).get("ready"), "new pool")
            check()
            subprocess.run(
                [
                    "./di",
                    "admin",
                    "--base-url",
                    gateway.root_url,
                    "drain",
                    "--pool",
                    "east",
                    "--wait",
                    "3",
                ],
                cwd=ROOT,
                timeout=10,
                check=True,
                capture_output=True,
                env={
                    **os.environ,
                    "DI_PYTHON": sys.executable,
                    "INFER_ADMIN_KEY": gateway.admin_key,
                },
            )
            before = east.requests
            check()
            gateway.catalog("remove", "east", "--revision", gateway.revision)
            wait_for(lambda: set(gateway.status()["pools"]) == {"west"}, "retirement")
            check()
            self.assertEqual(east.requests, before)
            self.assertEqual(east.requests + west.requests, 8)
            self.assertFalse(east.authorization_seen or west.authorization_seen)

    def test_direct_server_and_broken_stream(self):
        with LocalBackend("west") as server:
            result = self.probe(server.base_url, server.model, KEY)
            self.assertIsNone(result["stream"]["trace_id"])
            self.assertTrue(server.authorization_seen)
            server.update(interrupt=True)
            result = self.probe(server.base_url, server.model, KEY, success=False)
            self.assertIn("stream", result["error"])
