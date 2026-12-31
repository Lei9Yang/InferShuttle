"""Two actual ./di serve processes against a disposable, loopback-only Redis."""

import json
import os
import secrets
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import patch

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.coordinator import isolated_redis
from benchmarks.drill.harness import HOST, LocalGateway, wait_for
from benchmarks.drill.harness import stop_child as _stop

_SERVER = os.getenv("INFERSHUTTLE_TEST_REDIS_SERVER")
_MESSAGES = [{"role": "user", "content": "hi"}]
_PROMPT = json.dumps({"messages": _MESSAGES}, separators=(",", ":"))
_RESERVED = len(_PROMPT.encode()) + 3


# Restart tests reconnect to a fresh daemon on the same port with the same credentials.
_isolated_redis = partial(isolated_redis, password=secrets.token_hex(24))


class _SharedGateway(LocalGateway):
    def _config(self, folder):
        (backend,) = self.backends
        return f"""
[server]
host = "{HOST}"
port = {self.port}
probe_interval_s = 0.2
recovery_threshold = 1
redis_url_env = "INFER_REDIS_URL"
redis_namespace = "infershuttle"
redis_lease_s = 1
redis_timeout_s = 0.2

[[tenants]]
id = "parallel"
key_env = "INFER_API_KEY"
models = ["chat"]
max_concurrency = 1

[[tenants]]
id = "requests"
key_env = "TEST_RPM_KEY"
models = ["chat"]
rpm = 1

[[tenants]]
id = "tokens"
key_env = "TEST_TPM_KEY"
models = ["chat"]
tpm = {_RESERVED + 7}

[[pools]]
id = "{backend.name}"
model = "chat"
upstream_model = "{backend.model}"
base_url = "{backend.base_url}"
metrics_url = "{backend.metrics_url}"
namespace = "{backend.namespace}"
slots = 4
"""

    def chat(self, key=None, stream=False):
        return self.request(
            "/v1/chat/completions",
            key=key or self.api_key,
            body={"model": "chat", "messages": _MESSAGES, "max_tokens": 3, "stream": stream},
        )


@unittest.skipUnless(_SERVER, "Set INFERSHUTTLE_TEST_REDIS_SERVER to run the process test")
class SharedQuotaLiveTests(unittest.TestCase):
    def denied(self, reply, reason, status=429):
        self.assertEqual(reply.status, status)
        self.assertEqual(reply.json()["error"]["code"], reason)
        self.assertGreaterEqual(int(reply.headers["retry-after"]), 1)

    def test_two_gateways_and_redis_failure(self):
        rpm_key, tpm_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        with _isolated_redis(_SERVER) as (server, url), LocalBackend("alpha") as backend:
            env = {"INFER_REDIS_URL": url, "TEST_RPM_KEY": rpm_key, "TEST_TPM_KEY": tpm_key}
            left, right = _SharedGateway([backend]), _SharedGateway([backend])
            right.api_key = left.api_key
            with patch.dict(os.environ, env), left, right, ThreadPoolExecutor(1) as clients:
                # An SSE stream keeps its slot until the final chunk.
                backend.hold(after_first=True)
                work = clients.submit(left.chat, stream=True)
                try:
                    wait_for(lambda: backend.active == 1, "stream in progress")
                    self.denied(right.chat(), "concurrency_limit")
                    self.assertEqual(backend.requests, 1)
                finally:
                    backend.release()
                self.assertIn(b"[DONE]", work.result(timeout=5).body)
                self.assertEqual(left.chat(rpm_key).status, 200)
                self.denied(right.chat(rpm_key), "rpm_limit")

                # Each successful fixture response actually uses seven tokens.
                # Two fit after the first refund, a third reservation cannot fit.
                first = left.chat(tpm_key)
                self.assertEqual(first.json()["usage"]["total_tokens"], 7)
                second = wait_for(
                    lambda: _settled_reply(right, tpm_key), "cross-gateway usage settlement"
                )
                self.assertEqual(second.status, 200)
                self.denied(left.chat(tpm_key), "tpm_limit")
                self.assertEqual(backend.requests, 4)

                # Losing the coordinator rejects new work and aborts a request
                # that can no longer confirm its lease before producing output.
                backend.hold()
                work = clients.submit(left.chat)
                try:
                    wait_for(lambda: backend.active == 1, "request before Redis shutdown")
                    _stop(server)
                    self.denied(right.chat(), "quota_unavailable", 503)
                    interrupted = work.result(timeout=5)
                    self.assertEqual(interrupted.status, 503)
                    self.assertEqual(interrupted.json()["error"]["code"], "quota_expired")
                    self.assertEqual(backend.requests, 5)
                finally:
                    backend.release()
                for gateway in (left, right):
                    status = gateway.status()
                    self.assertEqual(status["admission"]["active"], 0)
                    self.assertEqual(status["quota"]["active"], 0)
                    self.assertGreaterEqual(status["quota"]["failures"], 1)
                    self.assertFalse(status["quota"]["available"])
                    self.assertNotIn(url, json.dumps(status))


def _settled_reply(gateway, key):
    # A response can reach the client before the gateway's release completes.
    reply = gateway.chat(key)
    if reply.status == 429 and reply.json()["error"]["code"] == "tpm_limit":
        return None
    return reply
