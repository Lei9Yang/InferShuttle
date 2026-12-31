"""In-cluster client and fixture. Only used by the disposable Kubernetes test."""

import json
import os
import re
import secrets
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from http.client import HTTPConnection, HTTPSConnection
from http.server import ThreadingHTTPServer


def serve(name, model="demo"):
    from backend import LocalBackend, _Handler

    class Handler(_Handler):
        def _chat(self, backend, body, scenario):
            if body["messages"][0]["content"] == "hold":
                scenario = replace(scenario, chunk_delay_s=4)
            return super()._chat(backend, body, scenario)

    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.backend = LocalBackend(name, model=model)
    server.serve_forever()


def check_route(host, context):
    # Only the tenant key may leave this client on the test edge path.
    auth = {"Authorization": "Bearer " + os.environ["INFER_API_KEY"]}
    for path, status, headers in (
        ("/v1/models", 401, {}),
        ("/v1/models", 200, auth),
        ("/v1/models/other", 404, {}),
        ("/admin/status", 404, {}),
        ("/admin/fleet", 404, {}),
        ("/metrics", 404, {}),
        ("/readyz", 404, {}),
        ("/livez", 404, {}),
    ):
        conn = HTTPSConnection(host, timeout=5, context=context)
        try:
            conn.request("GET", path, headers=headers)
            with conn.getresponse() as response:
                if response.status != status:
                    raise RuntimeError(f"unexpected edge status {response.status} on {path}")
                if status == 200 and json.load(response)["data"][0]["id"] != "chat":
                    raise RuntimeError("unexpected model alias via HTTPS")
        finally:
            conn.close()


def check_operators(left, right):
    """Exercise both scopes in one client invocation. Audit rings are Pod-local."""
    viewer, maintainer, admin = "INFER_VIEWER_KEY", "INFER_MAINTAINER_KEY", "INFER_ADMIN_KEY"
    owner = secrets.token_hex(16)
    receipts = {left: {}, right: {}}

    def call(conn, key, path, revision=None, *, denied=False):
        headers = {"Authorization": "Bearer " + os.environ[key]}
        body = None
        if revision is not None:
            headers.update({"If-Match": f'"{revision}"', "Content-Type": "application/json"})
            if "/pools/" in path:
                headers["X-Drain-Owner"] = owner
            body = json.dumps({"version": "gen-2"} if path.endswith("/replace") else {})
        conn.request("POST" if body else "GET", path, body, headers)
        with conn.getresponse() as response:
            raw = response.read()
            if response.status != (403 if denied else 200):
                raise RuntimeError(f"unexpected operator status {response.status} on {path}")
            if key != admin and owner.encode() in raw:
                raise RuntimeError("operator saw the private drain owner")
            if path == "/metrics":
                if b"infershuttle_" not in raw:
                    raise RuntimeError("viewer metrics missing")
                return
            data = json.loads(raw)
            if denied:
                if data["error"]["code"] != "insufficient_permissions":
                    raise RuntimeError("unexpected permission denial")
            elif body:
                receipt = response.getheader("X-InferShuttle-Audit-Id")
                if not receipt or receipt in receipts[conn]:
                    raise RuntimeError("missing or duplicate audit receipt")
                scope = "fleet" if path.startswith("/admin/fleet/") else "local"
                receipts[conn][receipt] = (scope, path.rsplit("/", 1)[1])
            return data

    call(left, viewer, "/metrics")
    for base, read, peer in (
        ("/admin", "/admin/status", left),
        ("/admin/fleet", "/admin/fleet", right),
    ):
        revision = call(left, viewer, read)["revision"]
        for key, pool in ((viewer, "a"), (maintainer, "b")):
            for action in ("drain", "resume"):
                call(left, key, f"{base}/pools/{pool}/{action}", revision, denied=True)
            if peer is left:
                for path in ("/admin/audit", "/admin/traces"):
                    call(left, key, path, denied=True)
                for action in ("drain", "resume", "reload"):
                    call(left, key, "/admin/" + action, revision, denied=True)
            else:
                call(left, key, base + "/pools/a/replace", revision, denied=True)

        # A local drain must be resumed on its Pod. A shared drain must work across Pods.
        drained = call(left, maintainer, base + "/pools/a/drain", revision)
        masked = drained["pools"]["a"]["drain_owner"]
        limited = call(peer, viewer, read)["pools"]["a"]
        full = call(peer, admin, read)["pools"]["a"]
        if not (
            limited["draining"]
            and full["draining"]
            and re.fullmatch(r"ref:[0-9a-f]{32}", masked or "")
            and limited["drain_owner"] == masked
            and full["drain_owner"] == owner
        ):
            raise RuntimeError("wrong drain state or owner visibility")
        restored = call(peer, maintainer, base + "/pools/a/resume", drained["revision"])
        if restored["pools"]["a"]["draining"] or restored["pools"]["a"]["drain_owner"]:
            raise RuntimeError("maintainer did not restore pool a")
        # Refresh the first Pod's cached view before the following shared-slot drill.
        if peer is right and call(left, viewer, read)["revision"] != restored["revision"]:
            raise RuntimeError("gateways disagree after restoring pool a")

    for conn, expected in receipts.items():
        events = call(conn, admin, "/admin/audit")["events"]
        actual = {
            event["audit_id"]: (event["scope"], event["operation"])
            for event in events
            if event.get("operator_id") == "oncall-a"
            and event.get("operator_role") == "maintainer"
            and event["pool_id"] == "a"
            and event["result"] == "success"
        }
        if expected != actual:
            raise RuntimeError("operator audit does not match successful writes")
    return {"verified": True}


def request(host, op, *args):
    path, key, payload, extra = "/admin/fleet", "INFER_ADMIN_KEY", None, {}
    edge = op == "edge"
    if op == "operators":
        with (
            closing(HTTPConnection(host, 14000, timeout=5)) as left,
            closing(HTTPConnection(args[0], 14000, timeout=5)) as right,
        ):
            return check_operators(left, right)
    if edge:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cafile="/fixture/edge-ca.pem")
        check_route(host, context)
        op = "hold"
    if op == "outside":
        # No credentials in this client. An unreachable control is not a pass.
        conn = HTTPConnection(args[0], 8000, timeout=3)
        try:
            conn.request("GET", "/v1/models")
            with conn.getresponse() as resp:
                if resp.status != 200 or json.load(resp)["data"][0]["id"] != "demo":
                    raise RuntimeError("control pool unavailable")
        finally:
            conn.close()
        conn = HTTPConnection(host, 14000, timeout=2)
        try:
            conn.connect()
        except (ConnectionRefusedError, TimeoutError):
            return {"isolated": True}
        finally:
            conn.close()
        return {"isolated": False}
    if op == "traffic":
        # Deliberately query only a test Service and cap both rate and duration.
        if host != "shuttle":
            raise ValueError("not the fixture Service")

        def send_queries(_):
            deadline = time.monotonic() + 12
            count = 0
            auth = {"Authorization": "Bearer " + os.environ["INFER_API_KEY"]}
            while time.monotonic() < deadline:
                conn = HTTPConnection(host, 14000, timeout=2)
                try:
                    conn.request("GET", "/v1/models", headers=auth)
                    with conn.getresponse() as resp:
                        if resp.status != 200 or json.load(resp)["data"][0]["id"] != "chat":
                            raise ValueError("HPA discovery request failed")
                        count += 1
                finally:
                    conn.close()
                time.sleep(0.01)
            return count

        with ThreadPoolExecutor(3) as workers:
            return {"requests": sum(workers.map(send_queries, range(3)))}
    elif op in {"chat", "hold"}:
        path, key = "/v1/chat/completions", "INFER_API_KEY"
        if args in (("INFER_PILOT_OLD",), ("INFER_PILOT_NEXT",)):
            key = args[0]
        payload = {
            "model": "chat",
            "messages": [{"role": "user", "content": op}],
            "stream": True,
            "max_tokens": 3,
            "stream_options": {"include_usage": True},
        }
    elif op in {"drain", "resume", "replace"}:
        pool, revision = args
        extra = {"If-Match": f'"{revision}"', "X-Drain-Owner": "integration-maintenance"}
        path += f"/pools/{pool}/{op}"
        payload = {"version": "gen-2"} if op == "replace" else {}
    elif op == "metrics":
        path, key = "/metrics", "INFER_METRICS_KEY"
    elif op == "no-admin":
        path, key = "/admin/status", "INFER_API_KEY"
    elif op == "local":
        path = "/admin/status"
    elif op in {"live", "ready"}:
        path = "/" + op + "z"
    elif op != "status":
        raise ValueError("Unknown probe")
    headers = {"Authorization": "Bearer " + os.environ[key], "Content-Type": "application/json"}
    conn = (
        HTTPSConnection(host, context=context, timeout=25)
        if edge
        else HTTPConnection(host, 14000, timeout=25)
    )
    try:
        conn.request(
            "GET" if payload is None else "POST",
            path,
            body=None if payload is None else json.dumps(payload),
            headers=headers | extra,
        )
        with conn.getresponse() as response:
            if response.status == 429 and key == "INFER_PILOT_NEXT":
                return {"status": 429, "code": json.load(response)["error"]["code"]}
            if response.status == 409 and op == "resume":
                return {"status": 409, "code": json.load(response)["error"]["code"]}
            if response.status != 200:
                return {"status": response.status}
            if op in {"chat", "hold"}:
                events = (line[5:].strip() for line in response if line.startswith(b"data:"))
                text, finished, done = [], False, False
                first = None
                for event in events:
                    if event == b"[DONE]":
                        done = True
                        continue
                    if done:
                        raise ValueError("unexpected event after completion")
                    item = json.loads(event)
                    if item.get("model") != "chat" or item.get("error"):
                        raise ValueError("invalid completion")
                    for choice in item["choices"]:
                        if choice["delta"].get("content") and first is None:
                            first = time.monotonic()
                        text.append(choice["delta"].get("content") or "")
                        finished |= choice.get("finish_reason") == "stop"
                pool = response.getheader("X-InferShuttle-Pool")
                return {
                    "status": 200,
                    "pool": pool,
                    "complete": done and finished and "".join(text) == f"{pool} says hello",
                    "streamed": first is not None and time.monotonic() - first > 2.0,
                }
            if op == "metrics":
                return {"status": 200, "prometheus": b"infershuttle_" in response.read()}
            state = json.load(response)
            if op in {"live", "ready"}:
                return {"status": 200, **state}
            if op == "local":
                return {
                    "status": 200,
                    "draining": state["draining"],
                    "error": state["fleet"]["error"],
                    "healthy": [
                        k
                        for k, p in state["pools"].items()
                        if p["health"] == "ready" and p["probe_fresh"] and not p["probe_error"]
                    ],
                }
            return {"status": 200, "revision": state["revision"], "pools": state["pools"]}
    finally:
        conn.close()


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        serve(*sys.argv[2:])
    else:
        print(json.dumps(request(*sys.argv[1:])))
