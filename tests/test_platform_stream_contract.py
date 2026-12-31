"""Exercise response framing and local settlement through a real loopback ./di serve."""

import json
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from benchmarks.drill.backend import LocalBackend, _Handler
from benchmarks.drill.harness import LocalGateway, wait_for

CHAT = "/v1/chat/completions"


def _scripted_reply(handler, _backend, body, _settings):
    """Only replace the two disposable HTTP fixtures, never the gateway transport."""
    mode = body["messages"][0]["content"]
    if mode == "missing-message-fields":
        return handler._send(200, {"choices": [{"message": {}}]})
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()

    def token(content=None, finish=None):
        delta = {} if content is None else {"content": content}
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        handler._event(json.dumps({"choices": [choice]}))

    token("first")
    if mode == "inflated-usage":
        time.sleep(0.16)  # Exceeds the 100 ms TPOT target for two actual output tokens.
    if mode == "after-finish":
        token(finish="stop")
    token("second")
    if mode != "after-finish":
        token(finish="stop")
    count = 100 if mode == "inflated-usage" else 2
    usage = {"prompt_tokens": 4, "completion_tokens": count, "total_tokens": 4 + count}
    handler._event(json.dumps({"choices": [], "usage": usage}))
    handler._event("[DONE]")
    if mode == "missing-http-end":
        handler.close_connection = True
        return
    if mode == "after-done":
        token("extra")
    tail = {
        "keepalive": b": keepalive\r\n\r\n",
        "whitespace": b"  ",
        "bare-error": b"upstream disconnected\r\n\r\n",
        "error-event": b"event: error\r\n\r\n",
    }.get(mode)
    if tail:
        handler.wfile.write(f"{len(tail):X}\r\n".encode() + tail + b"\r\n")
    handler.wfile.write(b"0\r\n\r\n")


class _Gateway(LocalGateway):
    def _config(self, folder):
        # Repeated protocol faults should not hide the next case behind an open circuit.
        return super()._config(folder).replace("failure_threshold=2", "failure_threshold=20")


class _QuotaGateway(LocalGateway):
    def _config(self, folder):
        return (
            super()
            ._config(folder)
            .replace('id="default"', 'id="default"\nrpm=2')
            .replace('id="a"', 'id="a"\nsupports_tools=true')
            .replace('id="b"', 'id="b"\nsupports_tools=false')
        )


class _TwoConnections(LocalGateway):
    def _config(self, folder):
        return super()._config(folder).replace("[server]", "[server]\nmax_connections=2")


@unittest.skipUnless(os.getenv("DI_LIVE") == "1", "set DI_LIVE=1 for local HTTP")
class StreamContract(unittest.TestCase):
    def setUp(self):
        self.a = self.enterContext(LocalBackend("a"))
        self.b = self.enterContext(LocalBackend("b"))

    def chat(self, mode, *, cap="max_tokens", tools=False, stream=True):
        body = {
            "model": "chat",
            "messages": [{"role": "user", "content": mode}],
            cap: 2,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
        return self.gateway.request(CHAT, key=self.gateway.api_key, body=body)

    def trace(self, reply):
        rid = reply.headers["x-request-id"]

        def lookup():
            path = f"/admin/traces?request_id={rid}"
            return self.gateway.request(path, key=self.gateway.admin_key).json()["traces"]

        return wait_for(lookup, "settled trace")[0]

    def test_only_clean_streams_commit_done(self):
        self.enterContext(patch.object(_Handler, "_chat", _scripted_reply))
        self.gateway = self.enterContext(_Gateway([self.a, self.b]))
        for mode, cap in (
            ("keepalive", "max_tokens"),
            ("whitespace", "max_tokens"),
            ("bare-error", "max_tokens"),
            ("error-event", "max_tokens"),
            ("inflated-usage", "max_tokens"),
            ("inflated-usage", "max_completion_tokens"),
            ("after-finish", "max_tokens"),
            ("after-done", "max_tokens"),
            ("missing-http-end", "max_tokens"),
        ):
            with self.subTest(mode=mode, cap=cap):
                before = self.a.requests + self.b.requests
                reply = self.chat(mode, cap=cap)
                trace = self.trace(reply)
                self.assertEqual(reply.status, 200)
                self.assertIn(b'"first"', reply.body)
                self.assertEqual(self.a.requests + self.b.requests - before, 1)
                self.assertEqual(len(trace["attempts"]), 1)
                if mode in ("keepalive", "whitespace"):
                    self.assertEqual(trace["outcome"], "ok")
                    self.assertEqual(reply.body.count(b"[DONE]"), 1)
                    self.assertEqual(trace["completion_tokens"], 2)
                    continue
                self.assertNotIn(b"[DONE]", reply.body)
                self.assertNotIn(b'"extra"', reply.body)
                if mode == "after-finish":
                    self.assertNotIn(b'"second"', reply.body)
                self.assertIn(b"stream_interrupted", reply.body)
                self.assertEqual(trace["outcome"], "interrupted")
                self.assertNotEqual(trace["slo"], "met")
                self.assertLessEqual(trace["completion_tokens"], 2)

    def test_empty_nonstream_message_is_not_success(self):
        self.enterContext(patch.object(_Handler, "_chat", _scripted_reply))
        self.gateway = self.enterContext(_Gateway([self.a, self.b]))
        reply = self.chat("missing-message-fields", stream=False)
        self.assertEqual(reply.status, 502)
        self.assertEqual(self.trace(reply)["outcome"], "error")

    def test_busy_chat_keeps_health_and_management_available(self):
        self.gateway = self.enterContext(_TwoConnections([self.a, self.b]))
        instance = self.gateway.status()["instance_id"]
        for pool in (self.a, self.b):
            pool.hold(after_first=True)
        with ThreadPoolExecutor(2) as executor:
            pending = [executor.submit(self.chat, str(i)) for i in range(2)]
            try:
                wait_for(lambda: self.a.active + self.b.active == 2, "two streams", timeout=2)
                for path in ("/livez", "/readyz"):
                    self.assertEqual(self.gateway.request(path).status, 200)
                self.assertEqual(self.gateway.status()["admission"]["active"], 2)
                admin = self.gateway.admin_key
                self.assertEqual(self.gateway.request("/metrics", key=admin).status, 200)
                reply = self.chat("overload")
                self.assertEqual(reply.status, 429)
                self.assertEqual(reply.json()["error"]["code"], "gateway_busy")
                self.assertGreater(int(reply.headers["retry-after"]), 0)
                self.assertEqual(reply.headers["x-infershuttle-instance"], instance)
                self.assertEqual((self.a.requests, self.b.requests), (1, 1))
                admission = self.gateway.status()["admission"]
                self.assertEqual(admission["chat_connections"], 2)
                self.assertEqual(admission["rejected"]["gateway_busy"], 1)
                for action in ("drain", "resume"):
                    path = f"/admin/pools/a/{action}"
                    self.assertEqual(self.gateway.request(path, key=admin, body={}).status, 200)
                    self.assertEqual(
                        self.gateway.status()["pools"]["a"]["draining"], action == "drain"
                    )
            finally:
                self.a.release()
                self.b.release()
            for task in pending:
                self.assertIn(b"[DONE]", task.result().body)
        wait_for(
            lambda: self.gateway.status()["admission"]["chat_connections"] == 0,
            "returned connection slots",
        )
        self.assertEqual(self.chat("capacity restored").status, 200)

    def test_no_dispatch_rolls_back_rpm(self):
        self.gateway = self.enterContext(_QuotaGateway([self.a, self.b]))
        self.a.hold()
        with ThreadPoolExecutor(1) as executor:
            first = executor.submit(self.chat, "first", tools=True)
            try:
                wait_for(lambda: self.a.active == 1, "occupied tool-capable pool")
                blocked = self.chat("blocked", tools=True)
                self.assertEqual(blocked.status, 429)
                self.assertEqual(self.trace(blocked)["attempts"], [])
                second = self.chat("plain")
                self.assertEqual(second.status, 200)
                self.assertEqual(second.headers["x-infershuttle-pool"], "b")
                exhausted = self.chat("no more quota")
                self.assertEqual(exhausted.status, 429)
                self.assertEqual(exhausted.json()["error"]["code"], "rpm_limit")
            finally:
                self.a.release()
            self.assertEqual(first.result().status, 200)
        self.assertEqual((self.a.requests, self.b.requests), (1, 1))
