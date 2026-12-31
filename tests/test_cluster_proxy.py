"""Real LiteLLM -> recording HTTP stub, with the same ticket fields as the DP replay."""

import io
import json
import os
import secrets
import socket
import threading
import time
import unittest
from contextlib import ExitStack
from http.server import ThreadingHTTPServer

from agent_kv.cluster import Ticket
from agent_kv.cluster.directory import Directory
from agent_kv.cluster.worker import ClusterReceiver
from benchmarks.cluster_kv.measure import Endpoint
from benchmarks.pressure.serve import profile
from infer.children import Services
from infer.client import wait_ready
from infer.config import LOOPBACK
from infer.gateway import proxy_command
from tests.test_gateway_live import Stub


class Recording(Stub):
    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((json.loads(data), dict(self.headers.items())))
        original = self.rfile
        self.rfile = io.BytesIO(data)
        try:
            super().do_POST()
        finally:
            self.rfile = original


@unittest.skipUnless(
    os.environ.get("DI_LIVE") == "1", "requires an installed LiteLLM and loopback"
)
class LiveTicket(unittest.TestCase):
    def test_proxy_forwards_ticket_salt_and_pinning(self):
        cfg = profile()
        with ExitStack() as stack:
            server = stack.enter_context(ThreadingHTTPServer((LOOPBACK, 0), Recording))
            server.received = []
            server.tag = "cluster-a"
            server.model = cfg["model"]["name"]
            cfg["clusters"]["a"]["local_port"] = server.server_port
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
            with socket.socket() as sock:
                sock.bind((LOOPBACK, 0))
                port = cfg["gateway"]["port"] = sock.getsockname()[1]
            group = stack.enter_context(Services("test-agent-cluster-proxy"))
            token = "sk-" + secrets.token_hex(32)
            cmd, env = proxy_command(cfg, ["a"], group.run, token, checks=False)
            group.add("litellm", cmd, env)
            alias = cfg["model"]["alias"]
            wait_ready(group, port, alias, 100, token=token)
            endpoint = Endpoint.__new__(Endpoint)
            endpoint.worker = "12345"
            endpoint.proxy = dict(port=port, model=alias, token=token, deployment="cluster-a")
            key = secrets.token_bytes(32)
            d = Directory(2, None, key)
            opened = d.open("tenant", "work")
            ticket = Ticket(**d.begin(opened["handle"], "", expect_tool=True))
            row = endpoint.send(
                ticket, 1, [dict(role="user", content="Hello")], 16, time.monotonic()
            )
            self.assertEqual(row["deployment"], "cluster-a")
            self.assertEqual(len(server.received), 1)
            body, headers = server.received[0]
            headers = {k.lower(): v for k, v in headers.items()}
            self.assertEqual(headers.get("x-dynamo-dp-rank"), "1")
            self.assertEqual(headers.get("x-dynamo-worker-instance-id"), endpoint.worker)
            self.assertEqual(headers.get("x-dynamo-session-id"), opened["sid"])
            self.assertNotIn("extra_headers", body)
            self.assertNotIn(token, json.dumps([headers, body]))
            self.assertNotIn(key.hex(), json.dumps([headers, body]))
            turn = ClusterReceiver(key).extract(dict(sampling_options=body, nvext=body["nvext"]))
            self.assertEqual(turn.request_id, ticket.request)
            self.assertTrue(turn.retain)

            from benchmarks.cluster_kv.natural import issue

            for observed in (ticket, None):
                issue(
                    endpoint,
                    observed,
                    "tenant",
                    [dict(role="user", content="Hello")],
                    16,
                    time.monotonic(),
                )
                forwarded, header = server.received[-1]
                self.assertFalse(
                    {
                        "x-dynamo-dp-rank",
                        "x-dynamo-worker-instance-id",
                        "x-dynamo-session-id",
                        "x-litellm-session-id",
                    }
                    & {k.lower() for k in header}
                )
                self.assertNotIn("extra_headers", forwarded)
                self.assertEqual(forwarded["nvext"]["cache_salt"], turn.cache_salt)
                self.assertEqual("vllm_xargs" in forwarded, observed is not None)
