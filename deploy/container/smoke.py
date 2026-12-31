"""Exercise the packaged entrypoint with an isolated, authenticated loopback pool.

Run from the repository root. The image build excludes this file. Docker runs
the probe over stdin, after starting the image with its real ENTRYPOINT and CMD.
"""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KEYS = ["INFER_ADMIN_KEY", "INFER_API_KEY", "INFER_METRICS_KEY", "INFER_POOL_A_KEY"]
MODEL = "delivery-test"
CONFIG = "/etc/infershuttle/serve.toml"


def render() -> str:
    import yaml  # Host only. No Helm or YAML parser required in the image.

    gateway = {
        "server": {"probe_interval_s": 0.1, "cooldown_s": 0.2},
        "pools": [
            {
                "id": "smoke",
                "model": "chat",
                "upstream_model": MODEL,
                "api_key_env": "INFER_POOL_A_KEY",
                "base_url": "http://127.0.0.1:18000/v1",
            }
        ],
    }
    result = subprocess.run(
        [
            "helm",
            "template",
            "infershuttle",
            "deploy/helm/infershuttle",
            "--show-only",
            "templates/configmap.yaml",
            "--values",
            "-",
        ],
        input=json.dumps({"gateway": gateway}),
        capture_output=True,
        check=True,
        text=True,
    )
    return yaml.safe_load(result.stdout)["data"]["serve.toml"]


class LoopbackPool(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, body, *, stream=False):
        if self.headers.get("Authorization") != "Bearer " + os.environ["INFER_POOL_A_KEY"]:
            self.send_error(401)
            return
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"start"}}]}\n\n')
            self.wfile.flush()
            if self.server.finish_stream.wait(timeout=15):
                self.wfile.write(
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                )
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.respond({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or body["model"] != MODEL:
            self.send_error(400)
            return
        self.respond(
            {
                "id": "chatcmpl-delivery",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "delivered"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
            stream=body.get("stream", False),
        )


@contextmanager
def exchange(path, key=None, payload=None):
    conn = HTTPConnection("127.0.0.1", 14000, timeout=3)
    headers = {"Authorization": "Bearer " + os.environ[key]} if key else {}
    try:
        if payload:
            headers["Content-Type"] = "application/json"
            conn.request("POST", path, body=json.dumps(payload), headers=headers)
        else:
            conn.request("GET", path, headers=headers)
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def request(path, **kwargs):
    with exchange(path, **kwargs) as response:
        return response.status, response.read()


def expect(path, status, **kwargs):
    code, data = request(path, **kwargs)
    if code != status:
        raise RuntimeError(f"{path} returned {code}, expected {status}")
    return data


def wait_ok(path):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            if request(path)[0] == 200:
                return
        except (HTTPException, OSError):
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {path}")


def exercise(lifecycle):
    wait_ok("/livez")
    subprocess.run([sys.executable, lifecycle, "live"], check=True)
    expect("/readyz", 503)
    with ThreadingHTTPServer(("127.0.0.1", 18000), LoopbackPool) as pool:
        pool.finish_stream = threading.Event()
        threading.Thread(target=pool.serve_forever, daemon=True).start()
        try:
            wait_ok("/readyz")
            expect("/metrics", 401, key="INFER_API_KEY")
            expect("/admin/status", 401, key="INFER_METRICS_KEY")
            expect("/v1/models", 401, key="INFER_ADMIN_KEY")
            expect("/metrics", 200, key="INFER_METRICS_KEY")
            expect("/v1/models", 200, key="INFER_API_KEY")
            path = "/v1/chat/completions"
            payload = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
            result = expect(path, 200, key="INFER_API_KEY", payload=payload)
            if json.loads(result)["choices"][0]["message"]["content"] != "delivered":
                raise RuntimeError("Unexpected upstream reply")
            # Keep a real SSE request in flight while the exact preStop command runs.
            with exchange(path, key="INFER_API_KEY", payload={**payload, "stream": True}) as sse:
                if sse.status != 200 or b'"start"' not in sse.readline():
                    raise RuntimeError("Stream did not start")
                subprocess.run([sys.executable, lifecycle, "drain"], check=True, timeout=10)
                expect("/readyz", 503)
                expect("/livez", 200)
                expect(path, 503, key="INFER_API_KEY", payload=payload)
                pool.finish_stream.set()
                remaining = sse.read()
                if b'"stop"' not in remaining or not remaining.endswith(b"data: [DONE]\n\n"):
                    raise RuntimeError("Drain interrupted an in-flight stream")
        finally:
            pool.finish_stream.set()
            pool.shutdown()


def local_smoke(config, env):
    # Do not bind the local smoke test to the host's external interfaces.
    config.write_text(config.read_text().replace('"0.0.0.0"', '"127.0.0.1"'))
    for port in (14000, 18000):
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind(("127.0.0.1", port))
    cmd = ["./di", "serve", "--config", config]
    env["DI_PYTHON"] = sys.executable
    subprocess.run([*cmd, "--check"], check=True, env=env)
    with subprocess.Popen(cmd, env=env) as server:
        try:
            exercise("deploy/container/lifecycle.py")
        finally:
            server.terminate()
            try:
                server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                server.kill()
                raise
    if server.returncode not in (0, -15):
        raise RuntimeError(f"Gateway exited with {server.returncode}")


def container_smoke(config, env, image):
    config.chmod(0o444)
    cmd = [
        "docker",
        "run",
        "--pull=never",
        "--detach",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
        "--mount",
        f"type=bind,src={config},dst={CONFIG},readonly",
    ]
    for key in KEYS:
        cmd.extend(["--env", key])
    cid = subprocess.check_output([*cmd, image], env=env, text=True).strip()
    try:
        subprocess.run(
            ["docker", "exec", "-i", cid, "python", "-B", "-", "--inside"],
            input=Path(__file__).read_bytes(),
            check=True,
            timeout=75,
        )
        subprocess.run(["docker", "stop", "-t", "45", cid], check=True)
        code = subprocess.check_output(
            ["docker", "inspect", "--format", "{{.State.ExitCode}}", cid], text=True
        ).strip()
        if code not in ("0", "143"):
            raise RuntimeError(f"Container exited with {code}")
    finally:
        subprocess.run(["docker", "rm", "--force", cid], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="locally built Docker image tag")
    group.add_argument("--local", action="store_true", help="exercise ./di directly")
    group.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        root = Path("/srv/infershuttle")
        files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        expected = {"LICENSE", "di", "configs/lab.toml", "lifecycle.py"}
        modules = {
            "infer/__main__.py",
            "infer/operators/push.py",
            "infer/platform/server.py",
            "infer/scheduler/policy.py",
        }
        if not (expected | modules) <= files or any(
            not name.startswith("infer/") or not name.endswith(".py") for name in files - expected
        ):
            raise RuntimeError("Unexpected files or missing gateway modules in runtime image")
        if (root / "di").stat().st_mode & 0o777 != 0o555:
            raise RuntimeError("Expected a read-only executable entrypoint")
        if not Path(CONFIG).is_file() or MODEL not in Path(CONFIG).read_text():
            raise RuntimeError("Expected the generated smoke configuration")
        if os.getuid() != 10001 or not os.statvfs("/").f_flag & os.ST_RDONLY:
            raise RuntimeError("Expected non-root and read-only root filesystem")
        exercise("lifecycle.py")
        return
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp).resolve() / "serve.toml"
        config.write_text(render())
        os.environ.update({key: secrets.token_hex(32) for key in KEYS})
        if args.local:
            local_smoke(config, os.environ.copy())
        else:
            container_smoke(config, os.environ.copy(), args.image)
    print("Gateway startup, authenticated chat, readiness and in-flight SSE drain passed.")


if __name__ == "__main__":
    main()
