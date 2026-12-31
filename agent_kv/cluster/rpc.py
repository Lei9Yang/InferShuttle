"""Loopback controller and rank-local protected Unix sockets. No model API on this port."""

import hmac
import json
import socket
import socketserver
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from infer.config import LOOPBACK

MAX_BYTES = 65536
ACTIONS = {"open", "begin", "candidate", "finish", "abort", "cancel", "inspect", "health"}


def packet(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def rank_path(root, rank):
    return Path(root) / f"agent-rank-{int(rank)}.sock"


class RankEndpoint:
    """Single-host DP only. The enclosing temp directory must be private."""

    def __init__(self, root, rank, handler):
        path = rank_path(root, rank)
        if path.parent.stat().st_mode & 0o077:
            raise ValueError("Rank sockets need a private directory")

        class Handler(socketserver.StreamRequestHandler):
            timeout = 1.5

            def handle(self):
                try:
                    msg = json.loads(self.rfile.readline(MAX_BYTES))
                    result = handler(**msg)
                    data = packet(result)
                except (TypeError, ValueError, KeyError, OSError):
                    data = packet({"error": "rank not ready"})
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

        self.socket = socketserver.UnixStreamServer(str(path), Handler)
        self.path = path
        self.thread = threading.Thread(
            target=self.socket.serve_forever, args=(0.05,), name=f"di-lease-{rank}", daemon=True
        )
        self.thread.start()

    def close(self):
        self.socket.shutdown()
        self.socket.server_close()
        self.thread.join(2)
        self.path.unlink(missing_ok=True)


def rank_rpc(root, *, timeout=1.2):
    def call(rank, action, **payload):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(rank_path(root, rank)))
            sock.sendall(packet(dict(action=action, **payload)))
            with sock.makefile("rb") as stream:
                response = stream.readline(MAX_BYTES)
            if not response or not response.endswith(b"\n"):
                raise OSError("Incomplete rank response")
            result = json.loads(response)
            if "error" in result:
                raise OSError(result["error"])
            return result

    return call


@contextmanager
def controller(directory, port, token):
    """Only trusted local executors (or an explicit SSH tunnel) may reach this service."""
    if not isinstance(token, str) or not token.isascii() or len(token) < 32:
        raise ValueError("A fresh control token is required")

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass

        def reply(self, code, body):
            data = packet(body)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            auth = self.headers.get("Authorization", "")
            if not auth.isascii() or not hmac.compare_digest(auth, "Bearer " + token):
                return self.reply(401, {"error": "invalid executor credential"})
            action = self.path.removeprefix("/agent/")
            if action not in ACTIONS or self.path != "/agent/" + action:
                return self.reply(404, {"error": "unknown operation"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("invalid size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("object required")
                outcome = getattr(directory, action)(**payload)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                reason = str(exc) if type(exc) is ValueError else "malformed control"
                return self.reply(409, {"error": reason[:150]})
            except OSError:
                return self.reply(503, {"error": "rank unavailable"})
            self.reply(200, outcome)

    service = ThreadingHTTPServer((LOOPBACK, port), Handler)
    stop = threading.Event()

    def tick():
        while not stop.wait(0.1):
            directory.sweep()

    ticker = threading.Thread(target=tick, daemon=True, name="di-lease-reaper")
    thread = threading.Thread(target=service.serve_forever, args=(0.1,), daemon=True)
    ticker.start()
    thread.start()
    try:
        yield service.server_port
    finally:
        stop.set()
        service.shutdown()
        service.server_close()
        thread.join(2)
        ticker.join(2)
