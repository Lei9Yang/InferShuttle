"""Run the actual ./di serve command with isolated credentials and loopback endpoints."""

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
STALE_S = 0.8
QUEUE_TIMEOUT_S = 0.3


class HarnessError(RuntimeError):
    """Only include fixed, non-sensitive diagnostics here."""


def stop_child(process):
    """Stop only a child process owned by this invocation."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes
    elapsed_ms: float

    def json(self):
        return json.loads(self.body)


def wait_for(check, description, timeout=6):
    """Sample the control plane until the expected transition, with a fixed deadline."""
    deadline = time.monotonic() + timeout
    while True:
        result = check()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise HarnessError(f"timed out waiting for {description}")
        time.sleep(0.025)


class LocalGateway:
    """Use inside already started LocalBackend contexts. Exposes model alias 'chat'."""

    def __init__(self, backends, *, extra_env=None):
        self.backends = tuple(backends)
        self._extra_env = extra_env or {}
        self.api_key = secrets.token_urlsafe(32)
        self.admin_key = secrets.token_urlsafe(32)
        self.logs = b""
        self.request_log = b""
        self._proc = None

    def _config(self, folder, *, server_options=(), pool_options=()):
        lines = [
            "[server]",
            f'host="{HOST}"',
            f"port={self.port}",
            'admin_key_env="INFER_ADMIN_KEY"',
            'strategy="load-aware"',
            f"log_dir={json.dumps(str(folder / 'logs'))}",
            "probe_interval_s=0.2",
            "probe_timeout_s=0.15",
            "failure_threshold=2",
            "recovery_threshold=2",
            "cooldown_s=0.5",
            f"stale_s={STALE_S}",
            "max_queue=1",
            f"queue_timeout_s={QUEUE_TIMEOUT_S}",
            "request_timeout_s=10",
            "first_token_timeout_s=3",
            "ttft_slo_ms=500",
            "tpot_slo_ms=100",
            *server_options,
            "[[tenants]]",
            'id="default"',
            'key_env="INFER_API_KEY"',
            'models=["chat"]',
        ]
        for backend in self.backends:
            lines.extend(
                [
                    "[[pools]]",
                    f"id={json.dumps(backend.name)}",
                    'model="chat"',
                    f"upstream_model={json.dumps(backend.model)}",
                    f"base_url={json.dumps(backend.base_url)}",
                    f"metrics_url={json.dumps(backend.metrics_url)}",
                    f"namespace={json.dumps(backend.namespace)}",
                    f"slots={backend.slots}",
                    *pool_options,
                ]
            )
        return "\n".join(lines) + "\n"

    def __enter__(self):
        with socket.socket() as port:
            port.bind((HOST, 0))
            self.port = port.getsockname()[1]
        self.root_url = f"http://{HOST}:{self.port}"
        self.base_url = self.root_url + "/v1"
        self._tmp = tempfile.TemporaryDirectory(prefix="di-drill-")
        self._folder = Path(self._tmp.name)
        try:
            path = self._folder / "gateway.toml"
            path.write_text(self._config(self._folder), encoding="utf-8")
            env = {
                k: v
                for k, v in os.environ.items()
                if not (k.upper().endswith("_PROXY") or k.upper().startswith("OTEL_"))
            }
            env.update(self._extra_env)
            env.update(
                DI_PYTHON=sys.executable,
                INFER_ADMIN_KEY=self.admin_key,
                INFER_API_KEY=self.api_key,
                NO_PROXY=HOST,
            )
            with (self._folder / "gateway.log").open("wb") as log:
                self._proc = subprocess.Popen(
                    ["./di", "serve", "--config", str(path)],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            wait_for(self._started, "gateway startup", timeout=20)
            return self
        except BaseException:
            self.close()
            raise

    def _started(self):
        if self._proc.poll() is not None:
            raise HarnessError(
                f"./di serve exited with code {self._proc.returncode}, check platform dependencies"
            )
        try:
            if self.request("/livez", timeout=1).status != 200:
                return False
            pools = self.status()["pools"]
            return set(pools) == {b.name for b in self.backends} and all(
                state["ready"] for state in pools.values()
            )
        except OSError:
            return False

    def request(self, path, *, key=None, body=None, timeout=6, headers=None, cancel=False):
        """Single HTTP attempt without retries, redirects, proxies or implicit auth."""
        client = HTTPConnection(HOST, self.port, timeout=timeout)
        outgoing = dict(headers or {})
        if key:
            outgoing["Authorization"] = f"Bearer {key}"
        if body is not None:
            outgoing["Content-Type"] = "application/json"
        start = time.monotonic()
        try:
            client.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body).encode(),
                outgoing,
            )
            with client.getresponse() as response:
                incoming = {name.lower(): value for name, value in response.getheaders()}
                try:
                    data = response.readline() if cancel else response.read()
                except IncompleteRead as error:
                    if not incoming.get("content-type", "").startswith("text/event-stream"):
                        raise
                    data = error.partial
                return Reply(response.status, incoming, data, (time.monotonic() - start) * 1000)
        finally:
            client.close()

    def status(self):
        response = self.request("/admin/status", key=self.admin_key)
        if response.status != 200:
            raise HarnessError(f"/admin/status returned HTTP {response.status}")
        return response.json()

    def close(self):
        try:
            if self._proc is not None:
                stop_child(self._proc)
            requests = self._folder / "logs" / "requests.jsonl"
            if requests.is_file():
                self.request_log = requests.read_bytes()
            self.logs = b"".join(p.read_bytes() for p in self._folder.rglob("*") if p.is_file())
        finally:
            self._tmp.cleanup()

    def __exit__(self, *exc):
        self.close()
