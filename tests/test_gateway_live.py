"""Two synthetic backends behind a real LiteLLM Proxy. No external LLM calls."""

import json
import os
import socket
import threading
import time
import unittest
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from uuid import uuid4

from infer.children import Services
from infer.client import chat, request, wait_ready
from infer.config import LOOPBACK, load
from infer.gateway import local_key, proxy_command
from infer.scheduler.telemetry import Collector
from tests.test_scheduler import gauges
from tests.test_token_scheduler import make_codec


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        data = gauges(namespace="di-" + self.server.tag[-1], model=self.server.model)
        data = data.replace(" 1.0", f" {self.server.queue}.0").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or body["model"] != self.server.model:
            self.send_error(400)
            return
        base = {
            "id": "chatcmpl-" + uuid4().hex,
            "created": int(time.time()),
            "model": body["model"],
        }
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, reason in [
                ({"role": "assistant"}, None),
                ({"content": self.server.tag}, None),
                ({}, "stop"),
            ]:
                event = {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            if (body.get("stream_options") or {}).get("include_usage"):
                metered = {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
                }
                self.wfile.write(b"data: " + json.dumps(metered).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            msg = {"role": "assistant", "content": self.server.tag}
            result = {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
            self.wfile.write(json.dumps(result).encode())


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 in a gateway environment")
class LiveGateway(unittest.TestCase):
    def start_gateway(self, stack, strategy="baseline"):
        cfg = load()
        servers = {}
        for key in ("a", "b"):
            server = stack.enter_context(ThreadingHTTPServer((LOOPBACK, 0), Stub))
            servers[key] = server
            server.tag = "cluster-" + key
            server.model = cfg["model"]["name"]
            server.queue = 5 if key == "a" else 0
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
            cfg["clusters"][key]["local_port"] = server.server_port
            cfg["clusters"][key]["metrics_port"] = server.server_port
        with socket.socket() as s:
            s.bind((LOOPBACK, 0))
            port = cfg["gateway"]["port"] = s.getsockname()[1]
        procs = stack.enter_context(Services("test-proxy"))
        token = local_key(root=procs.run, create=True)
        collector = None
        if strategy != "baseline":
            cfg["scheduler"].update(poll_seconds=0.08, timeout_seconds=0.4, stale_seconds=0.8)
            collector = stack.enter_context(Collector(cfg, ["a", "b"], procs.run))
            collector.wait(procs)
        if strategy == "token-aware":
            cfg["model"]["tokenizer_file"] = str(make_codec(procs.run / "tiny.json"))
        cmd = proxy_command(
            cfg, ["a", "b"], procs.run, token, checks=False, strategy=strategy, trace=True
        )
        procs.add("litellm", *cmd)
        model = cfg["model"]["alias"]
        wait_ready(procs, port, model, 100, token=token)
        return port, model, token, servers, collector, procs.run

    def test_sticky_streams(self):
        with ExitStack() as stack:
            port, model, token, *_ = self.start_gateway(stack)
            with self.assertRaisesRegex(RuntimeError, "HTTP (401|403)"):
                chat(port, model, uuid4().hex)
            seen = set()
            for i in range(32):
                session = uuid4().hex
                first = chat(port, model, session, token=token)["text"]
                self.assertIn(first, {"cluster-a", "cluster-b"})
                follow = chat(port, model, session, stream=True, token=token)
                self.assertEqual(follow["text"], first)
                self.assertEqual(follow.get("deployment"), first)
                seen.add(first)
                if len(seen) == 2 and i >= 9:
                    break
            self.assertEqual(seen, {"cluster-a", "cluster-b"})

    def test_token_tracker_in_real_litellm(self):
        clean = patch.dict(os.environ, {"DI_TOKENIZER_FILE": ""})
        clean.start()
        self.addCleanup(clean.stop)
        with ExitStack() as stack:
            port, model, token, _, _, folder = self.start_gateway(stack, "token-aware")
            sid = uuid4().hex
            for stream in (True, False, True):
                self.assertEqual(
                    chat(port, model, sid, token=token, stream=stream)["text"], "cluster-b"
                )
            trace = (folder / "token-decisions.jsonl").read_text()
            choices = [json.loads(s) for s in trace.splitlines()]
            self.assertEqual([x["reason"] for x in choices], ["load", "affinity", "affinity"])
            self.assertTrue(
                all(x["prompt_estimate"] > 0 and x["output_budget"] == 48 for x in choices)
            )
            self.assertTrue(all(sum(x["in_flight"].values()) == 1 for x in choices))
            self.assertTrue(all(sum(x["remaining_work"].values()) == 49 for x in choices))
            self.assertGreater(choices[1]["streamed_tokens"], 0)
            for value in (sid, token, "Say hello"):
                self.assertNotIn(value, trace)

            # Independent cap bucket, including the very first forecast with four
            # completed metered streams. Use the final SSE usage, not chunk counts.
            for _ in range(5):
                result = request(
                    port,
                    "/v1/chat/completions",
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": "Short reply."}],
                        "max_tokens": 128,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    token=token,
                    stream=True,
                )
                self.assertEqual(result["completion_tokens"], 7)
            final = (folder / "token-decisions.jsonl").read_text()
            forecasts = [json.loads(s) for s in final.splitlines()[-5:]]
            self.assertEqual([x["output_estimate"] for x in forecasts], [128] * 4 + [7])
            self.assertTrue(forecasts[-1]["from_history"])
            self.assertTrue(all(sum(x["in_flight"].values()) == 1 for x in forecasts))
            self.assertNotIn("Short reply", final)

    def test_switch_on_live_gauges_then_fallback_when_all_expire(self):
        with ExitStack() as stack:
            port, model, token, servers, collector, folder = self.start_gateway(
                stack, "load-aware"
            )
            sid = uuid4().hex
            trace = folder / "decisions.jsonl"

            def send(stream=True):
                return chat(port, model, sid, token=token, stream=stream)["text"]

            self.assertEqual(send(False), "cluster-b")
            self.assertEqual(send(), "cluster-b")
            servers["a"].queue, servers["b"].queue = 0, 6
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                state = collector.current()
                if len(state) == 2 and all(
                    state["cluster-" + k]["ranks"][0]["waiting"] == server.queue
                    for k, server in servers.items()
                ):
                    break
                time.sleep(0.02)
            else:
                self.fail("No updated worker telemetry")
            time.sleep(0.12)  # allow the proxy to import the updated view
            self.assertEqual(send(), "cluster-a")
            self.assertEqual(send(), "cluster-a")
            collector.stop.set()
            time.sleep(1.1)
            self.assertIn(send(), {"cluster-a", "cluster-b"})
            decisions = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(
                [d["reason"] for d in decisions],
                ["load", "affinity", "switch", "affinity", "fallback"],
            )
            self.assertEqual([sum(d["in_flight"].values()) for d in decisions], [1, 1, 1, 1, 0])
            self.assertNotIn(sid, trace.read_text())
            self.assertNotIn(token, trace.read_text())
