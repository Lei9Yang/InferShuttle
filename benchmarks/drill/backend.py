"""Loopback OpenAI backend with independent health, metrics and data-plane faults."""

import json
import socket
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4


@dataclass(frozen=True)
class _Scenario:
    healthy: bool = True
    metrics: bool = True
    delay_s: float = 0.0
    chunk_delay_s: float = 0.0
    interrupt: bool = False
    status: int = 200
    queue: int = 0


class LocalBackend:
    """Use as a context manager. An update affects new requests, never in-flight work."""

    def __init__(self, name, model="demo", slots=1, *, track=False):
        self.name = name
        self.namespace = f"di-{name}"
        self.model = model
        self.slots = slots
        self.requests = self.active = self.probes = 0
        self.authorization_seen = False
        self.attempts = Counter() if track else None
        self._streams = {}
        self._lock = threading.Lock()
        self._scenario = _Scenario()
        self._release = threading.Event()
        self._stream_release = threading.Event()
        self.release()

    def update(self, **changes):
        with self._lock:
            self._scenario = replace(self._scenario, **changes)

    def cut_streams(self):
        """Trip this fixture after content delivery. Never touch listening or probe sockets."""
        with self._lock:
            now = time.monotonic()
            if not self._streams or any(
                now - first < 0.015 for _, first in self._streams.values()
            ):
                return None
            self._scenario = replace(self._scenario, healthy=False)
            for connection in self._streams:
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
            return now, {rid for rid, _ in self._streams.values()}

    def hold(self, *, after_first=False):
        """Keep requests in flight until release() or the fixture's safety timeout."""
        gate = self._stream_release if after_first else self._release
        gate.clear()

    def release(self):
        self._release.set()
        self._stream_release.set()

    def __enter__(self):
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._http.backend = self
        root = f"http://127.0.0.1:{self._http.server_port}"
        self.base_url = root + "/v1"
        self.metrics_url = root + "/metrics"
        self._thread = threading.Thread(
            target=self._http.serve_forever, args=(0.05,), daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.release()
        self._http.shutdown()
        self._http.server_close()
        self._thread.join()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10

    def handle(self):
        # A probe can close its keepalive connection as soon as it sees a 503.
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def log_message(self, *args):
        pass  # Never persist headers, prompts or request URLs.

    def _send(self, status, body, mime="application/json"):
        data = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        backend = self.server.backend
        with backend._lock:
            scenario = backend._scenario
            backend.authorization_seen |= "Authorization" in self.headers
            if self.path == "/v1/models":
                backend.probes += 1
        if not scenario.healthy or (self.path == "/metrics" and not scenario.metrics):
            return self._send(503, {"error": {"message": "injected probe failure"}})
        if self.path == "/v1/models":
            model = {"id": backend.model, "object": "model", "created": 0, "owned_by": "drill"}
            return self._send(200, {"object": "list", "data": [model]})
        if self.path == "/metrics":
            labels = (
                f'engine="0",model_name="{backend.model}",'
                f'dynamo_namespace="{backend.namespace}",worker_id="0"'
            )
            values = {
                "num_requests_running": backend.active,
                "num_requests_waiting": scenario.queue,
                "kv_cache_usage_perc": 0.25,
            }
            text = "".join(f"vllm:{k}{{{labels}}} {v}\n" for k, v in values.items())
            return self._send(200, text, "text/plain; version=0.0.4")
        self._send(404, {})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.close_connection = True
            return self._send(404, {})
        backend = self.server.backend
        with backend._lock:
            scenario = backend._scenario
            backend.authorization_seen |= "Authorization" in self.headers
            backend.requests += 1
            backend.active += 1
            if backend.attempts is not None:
                backend.attempts[self.headers.get("X-Request-Id")] += 1
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024 * 1024:
                self.close_connection = True
                return self._send(400, {})
            body = json.loads(self.rfile.read(size))
            if body.get("model") != backend.model:
                return self._send(400, {"error": {"message": "unknown upstream model"}})
            if not scenario.healthy or scenario.status != 200:
                code = scenario.status if scenario.healthy else 503
                return self._send(code, {"error": {"message": "injected backend failure"}})
            if not backend._release.wait(10):
                return self._send(504, {"error": {"message": "drill gate timed out"}})
            time.sleep(scenario.delay_s)
            self._chat(backend, body, scenario)
        finally:
            with backend._lock:
                backend._streams.pop(self.connection, None)
                backend.active -= 1

    def _chat(self, backend, body, scenario):
        base = {
            "id": "chatcmpl-" + uuid4().hex,
            "created": int(time.time()),
            "model": backend.model,
        }
        limit = body.get("max_completion_tokens") or body.get("max_tokens") or 3
        tokens = [backend.name, " says", " hello"][:limit]
        usage = {
            "prompt_tokens": 4,
            "completion_tokens": len(tokens),
            "total_tokens": 4 + len(tokens),
        }
        if not body.get("stream"):
            msg = {"role": "assistant", "content": "".join(tokens)}
            result = {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": usage,
            }
            return self._send(200, result)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        base["object"] = "chat.completion.chunk"
        for i, content in enumerate(tokens):
            delta = {"content": content}
            if not i:
                delta["role"] = "assistant"
            else:
                if not backend._stream_release.wait(10):
                    self.close_connection = True
                    return
                time.sleep(scenario.chunk_delay_s)
            choice = {"index": 0, "delta": delta, "finish_reason": None}
            self._event(json.dumps({**base, "choices": [choice]}))
            if not i and backend.attempts is not None:
                with backend._lock:
                    rid = self.headers.get("X-Request-Id")
                    backend._streams[self.connection] = (rid, time.monotonic())
            if scenario.interrupt:
                # Missing terminating chunk simulates a transport break, not a clean EOF.
                time.sleep(scenario.chunk_delay_s)
                self.close_connection = True
                return
        with backend._lock:
            backend._streams.pop(self.connection, None)
        stop = {"index": 0, "delta": {}, "finish_reason": "stop"}
        self._event(json.dumps({**base, "choices": [stop]}))
        self._event(json.dumps({**base, "choices": [], "usage": usage}))
        self._event("[DONE]")
        self.wfile.write(b"0\r\n\r\n")

    def _event(self, value):
        data = f"data: {value}\n\n".encode()
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()
