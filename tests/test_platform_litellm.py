"""OpenAI client -> ./di serve -> ./di gateway (real LiteLLM) -> local backends."""

import json
import os
import secrets
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.drill.harness import HOST, LocalGateway, wait_for
from tests.test_tunnel_recovery import LocalLiteLLM


class FrontDoor(LocalGateway):
    """An outer single-pool gateway. Only the inner gateway selects a GPU host."""

    def __init__(self, port, alias):
        super().__init__([SimpleNamespace(name="legacy")])
        self.upstream_port = port
        self.upstream_alias = alias

    def _config(self, folder):
        return f"""
[server]
host = "{HOST}"
port = {self.port}
strategy = "baseline"
log_dir = {json.dumps(str(folder / "logs"))}
probe_interval_s = 0.5
probe_timeout_s = 2

[[tenants]]
id = "one"
key_env = "INFER_API_KEY"
models = ["chat"]

[[tenants]]
id = "two"
key_env = "DI_TEST_SECOND_TENANT"
models = ["chat"]

[[pools]]
id = "legacy"
adapter = "litellm"
model = "chat"
upstream_model = {json.dumps(self.upstream_alias)}
base_url = "http://{HOST}:{self.upstream_port}/v1"
api_key_env = "DI_TEST_INNER_KEY"
slots = 4
"""


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for the LiteLLM bridge")
class LiveBridge(LocalLiteLLM, unittest.TestCase):
    def test_two_gateways_auth_alias_affinity_stream_and_failover(self):
        self.start_gateway("load-aware", trace=True)
        second = secrets.token_urlsafe(32)
        session = secrets.token_hex(16)
        prompt = secrets.token_hex(24)
        decisions = self.folder / "decisions.jsonl"
        env = {"DI_TEST_INNER_KEY": self.key, "DI_TEST_SECOND_TENANT": second}
        with patch.dict(os.environ, env), FrontDoor(self.port, self.alias) as gateway:
            self.assertEqual(gateway.request("/readyz").status, 200)
            self.assertEqual(gateway.request("/v1/models", key=self.key).status, 401)
            response = gateway.request("/v1/models", key=gateway.api_key)
            self.assertEqual([m["id"] for m in response.json()["data"]], ["chat"])
            self.assertEqual(gateway.status()["pools"]["legacy"]["adapter"], "litellm")

            def send(key, target, *, stream=False):
                body = {
                    "model": "chat",
                    "metadata": {"session_id": session},
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 16,
                    "stream": stream,
                }
                if stream:
                    body["stream_options"] = {"include_usage": True}
                reply = gateway.request(
                    "/v1/chat/completions",
                    key=key,
                    body=body,
                    # Untrusted session headers cannot override the tenant boundary.
                    headers={"x-litellm-session-id": "client-supplied"},
                )
                self.assertEqual(reply.status, 200)
                self.assertEqual(reply.headers["x-infershuttle-pool"], "legacy")
                if stream:
                    data = [
                        s[5:].strip() for s in reply.body.splitlines() if s.startswith(b"data:")
                    ]
                    self.assertEqual(data[-1], b"[DONE]")
                    events = [json.loads(s) for s in data[:-1]]
                    self.assertTrue(all(event["model"] == "chat" for event in events))
                    content = "".join(
                        choice["delta"].get("content") or ""
                        for event in events
                        for choice in event["choices"]
                    )
                    self.assertEqual(events[-1]["usage"]["completion_tokens"], 7)
                else:
                    result = reply.json()
                    self.assertEqual(result["model"], "chat")
                    self.assertEqual(result["usage"]["completion_tokens"], 1)
                    content = result["choices"][0]["message"]["content"]
                self.assertEqual(content, "cluster-" + target)
                rid = reply.headers["x-request-id"]
                traces = wait_for(
                    lambda: gateway.request(
                        f"/admin/traces?request_id={rid}", key=gateway.admin_key
                    ).json()["traces"],
                    "request trace",
                )
                self.assertEqual(len(traces), 1)
                self.assertEqual(
                    traces[0]["trace_id"], reply.headers["traceparent"].split("-")[1]
                )
                self.assertEqual([a["pool"] for a in traces[0]["attempts"]], ["legacy"])

            send(gateway.api_key, "a")
            send(gateway.api_key, "a", stream=True)
            send(second, "a")
            send(second, "a", stream=True)
            reasons = [json.loads(line)["reason"] for line in decisions.read_text().splitlines()]
            self.assertEqual(reasons, ["load", "affinity", "load", "affinity"])

            (self.root / "offline-b").unlink()
            self.status("b", "ready")
            self.disconnect("a")
            time.sleep(0.15)
            send(gateway.api_key, "b", stream=True)
            self.assertEqual(
                (self.root / "calls").read_text().splitlines(), ["cluster-a"] * 4 + ["cluster-b"]
            )
            metrics = gateway.request("/metrics", key=gateway.admin_key)
            self.assertIn(b"infershuttle_tokens_total", metrics.body)
            self.assertIn(b"infershuttle_ttft_seconds_count", metrics.body)
        # Check the gateway config, traces, metrics and routing decisions together.
        evidence = gateway.logs + metrics.body + decisions.read_bytes()
        for marker in (prompt, session, self.key, gateway.api_key, second, gateway.admin_key):
            self.assertFalse(marker.encode() in evidence, "private input leaked to diagnostics")
