"""A real HAProxy must never redispatch a generation after delivery to a gateway."""

import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from collections import Counter
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "deploy/edge/haproxy.cfg"
BINARY = os.environ.get("INFERSHUTTLE_TEST_HAPROXY")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.server.label)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.attempts[body] += 1
        if body == b"disconnect":
            self.close_connection = True
            return
        if body == b"interrupt":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "500")
            self.end_headers()
            self.wfile.write(b"data: partial\n\n")
            self.close_connection = True
            return
        self.send_response(503 if body == b"overload" else 200)
        self.end_headers()
        self.wfile.write(self.server.label)


@unittest.skipUnless(os.getenv("DI_LIVE") == "1" and BINARY, "needs a local HAProxy binary")
class ActiveFrontend(unittest.TestCase):
    def start(self, flag):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.servers = []
        config = CONFIG.read_text()
        for i in range(2):
            server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
            server.label = str(i).encode()
            server.attempts = Counter()
            thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            self.servers.append(server)
            self.assertEqual(config.count(f"127.0.0.1:1400{i} check"), 1)
            config = config.replace(f":1400{i} check", f":{server.server_port} check")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        path = Path(tmp) / "test.cfg"
        self.assertEqual(config.count("bind 127.0.0.1:14800"), 1)
        path.write_text(config.replace(":14800", f":{self.port}"))
        proc = subprocess.Popen(
            [BINARY, "-db", "-f", str(path)],
            env={"PATH": os.environ["PATH"], "DI_CONNECT_FALLBACK": str(flag)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def stop():
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(3)

        self.addCleanup(stop)
        for _ in range(80):
            self.assertIsNone(proc.poll(), "HAProxy did not start")
            if {self.call() for _ in range(4)} == {(200, b"0"), (200, b"1")}:
                return
            time.sleep(0.05)
        self.fail("both gateways must be reachable")

    def call(self, path="/v1/models", body=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=2)) as conn:
            try:
                conn.request("POST" if body else "GET", path, body)
                with conn.getresponse() as resp:
                    return resp.status, resp.read()
            except (OSError, HTTPException):
                return None, None

    def test_no_replay_on_error_after_receiving_post(self):
        self.start(1)
        for path in ("/admin/status", "/livez", "/readyz", "/metrics", "/v1/models/other"):
            self.assertEqual(self.call(path)[0], 404)
        for body in (b"overload", b"disconnect", b"interrupt"):
            status, data = self.call("/v1/chat/completions", body)
            if body == b"overload":
                self.assertEqual(status, 503)
            else:
                self.assertNotIn(data, (b"0", b"1"))
            self.assertEqual(sum(s.attempts[body] for s in self.servers), 1)

    def test_peer_allowed_on_connect_failure_only(self):
        self.start(1)
        self.servers[1].shutdown()
        self.servers[1].server_close()
        for i in range(8):
            body = f"turn-{i}".encode()
            self.assertEqual(self.call("/v1/chat/completions", body), (200, b"0"))
            self.assertEqual(self.servers[0].attempts[body], 1)

    def test_default_health_checks_remove_an_offline_origin(self):
        self.start(0)
        self.servers[1].shutdown()
        self.servers[1].server_close()
        for _ in range(60):
            if {self.call() for _ in range(8)} == {(200, b"0")}:
                return
            time.sleep(0.05)
        self.fail("offline gateway remained in rotation")
