"""In-cluster client for node_loss.py. Only talks to the disposable test fixtures."""

import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from http.client import HTTPConnection, HTTPException
from http.server import ThreadingHTTPServer


def pool(name):
    from backend import LocalBackend, _Handler

    counts = Counter()

    class Handler(_Handler):
        def do_GET(self):
            if self.path == "/attempts":
                with self.server.backend._lock:
                    snapshot = dict(counts)
                self._send(200, snapshot)
            else:
                super().do_GET()

        def _chat(self, backend, body, scenario):
            # Count the logical request, even if a retry gets a new upstream trace ID.
            label = body["messages"][0]["content"]
            with backend._lock:
                counts[label] += 1
            if label == "held":
                scenario = replace(scenario, chunk_delay_s=18)
            return super()._chat(backend, body, scenario)

    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.backend = LocalBackend(name, model="demo")
    server.serve_forever()


def send(host, label, *, first=None, port=14000):
    body = {
        "model": "chat",
        "messages": [{"role": "user", "content": label}],
        "stream": True,
        "max_tokens": 3,
    }
    headers = {
        "Authorization": "Bearer " + os.environ["INFER_API_KEY"],
        "Content-Type": "application/json",
    }
    outcome, step, instance = "incomplete", "connect", None
    started = time.monotonic()
    try:
        with closing(HTTPConnection(host, port, timeout=25 if first else 1)) as conn:
            conn.connect()
            step = "headers"
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            with conn.getresponse() as response:
                step = "body"
                instance = response.getheader("X-InferShuttle-Instance")
                if response.status != 200:
                    outcome = f"http_{response.status}"
                else:
                    text, stop, done = "", False, False
                    for line in response:
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if done:
                            raise ValueError("data after DONE")
                        if data == b"[DONE]":
                            if first:
                                raise ValueError("unexpected terminal event on held connection")
                            done = True
                            continue
                        for choice in json.loads(data)["choices"]:
                            text += choice["delta"].get("content") or ""
                            stop |= choice.get("finish_reason") == "stop"
                            if first and text:
                                if not text.startswith("a"):
                                    raise ValueError("held stream used a different pool")
                                first.set()
                    expected = "a" if first else "b"
                    if done and stop and text == expected + " says hello":
                        outcome = "ok"
    except TimeoutError:
        outcome = "timeout_" + step
    except (OSError, HTTPException):
        outcome = "transport_" + step
    return (started, time.monotonic(), label, instance, outcome)


def identify(host, port=14000, *, check_private=False):
    with closing(HTTPConnection(host, port, timeout=1)) as conn:
        auth = {"Authorization": "Bearer " + os.environ["INFER_API_KEY"]}
        if check_private:
            for path in ("/admin/status", "/readyz", "/metrics", "/v1/models/other"):
                conn.request("GET", path)
                with conn.getresponse() as resp:
                    resp.read()
                    if resp.status != 404:
                        raise RuntimeError("private or unmatched paths published by proxy")
        conn.request("GET", "/v1/models", headers=auth)
        with conn.getresponse() as resp:
            if resp.status != 200 or json.load(resp)["data"][0]["id"] != "chat":
                raise RuntimeError("expected authenticated models")
            instance = resp.getheader("X-InferShuttle-Instance")
            if not instance:
                raise RuntimeError("missing gateway receipt")
            return instance


def first_unreachable(worker, start):
    for _ in range(40):
        try:
            identify(worker)
        except (OSError, HTTPException):
            return round(time.monotonic() - start, 3)
        time.sleep(0.25)
    raise RuntimeError("worker did not disappear promptly")


def run(survivor, worker, service, proxy=""):
    from threading import Event

    from probe import request

    identities = {identify(survivor): "survivor", identify(worker): "worker"}
    if len(identities) != 2:
        raise RuntimeError("non-distinct gateways")
    if proxy:
        # Pod startup precedes HAProxy's second successful health check.
        for _ in range(20):
            try:
                origins = {identify(proxy, 14800) for _ in range(6)}
                if origins == set(identities):
                    break
            except (OSError, HTTPException, RuntimeError):
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("proxy did not initially reach both gateways")
        identify(proxy, 14800, check_private=True)
    # Only A receives the held call. Its lease remains observable after draining A.
    initial = request(survivor, "status")
    result = request(survivor, "drain", "b", initial["revision"])
    first = Event()
    with ThreadPoolExecutor(10) as executor:
        held = executor.submit(send, worker, "held", first=first)
        if not first.wait(8):
            raise RuntimeError("never received first content from the remote gateway")
        result = request(survivor, "resume", "b", result["revision"])
        result = request(survivor, "drain", "a", result["revision"])
        if result["pools"]["a"]["in_flight"] != 1 or not result["pools"]["a"]["tokens"]:
            raise RuntimeError("missing initial lease")
        if send(survivor, "control")[-1] != "ok" or send(worker, "worker")[-1] != "ok":
            raise RuntimeError("both gateways must serve B before stopping the worker")
        if held.done():
            raise RuntimeError("held stream already closed")
        start = time.monotonic()
        print("ARMED", time.time(), flush=True)
        unavailable = executor.submit(first_unreachable, worker, start)
        jobs, released = [], None
        for index in range(160):
            time.sleep(max(0, start + index / 2 - time.monotonic()))
            jobs.append(executor.submit(send, service, f"service-{index}"))
            state = request(survivor, "status")
            a = state["pools"]["a"]
            if not a["draining"] or state["revision"] != result["revision"]:
                raise RuntimeError("unexpected change of maintenance state")
            if not a["in_flight"] and released is None:
                released = time.monotonic() - start
            if released is not None and (a["in_flight"] or a["tokens"]):
                raise RuntimeError("reused the drained pool")
            if index % 4 == 0:
                time.sleep(max(0, start + index / 2 + 0.125 - time.monotonic()))
                jobs.append(executor.submit(send, survivor, f"direct-{index // 4}"))
            if proxy:
                time.sleep(max(0, start + index / 2 + 0.25 - time.monotonic()))
                jobs.append(executor.submit(send, proxy, f"proxy-{index}", port=14800))
        rows = [job.result() for job in jobs]
        attempts = {}
        for name in ("a", "b"):
            with closing(HTTPConnection(f"pool-{name}", 8000, timeout=2)) as conn:
                conn.request("GET", "/attempts")
                attempts[name] = json.load(conn.getresponse())
        print(
            json.dumps(
                {
                    "rows": [
                        [
                            round(t - start, 3),
                            round(end - start, 3),
                            key,
                            identities.get(who),
                            status,
                        ]
                        for t, end, key, who, status in rows
                    ],
                    "held": held.result()[-1],
                    "held_end": round(held.result()[1] - start, 3),
                    "unreachable": unavailable.result(),
                    "released": released,
                    "attempts": attempts,
                    "revision": result["revision"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        pool(sys.argv[2])
    elif sys.argv[1] == "placement":
        service, survivor, worker = sys.argv[2:]
        identities = {identify(survivor): "survivor", identify(worker): "worker"}
        print(json.dumps(Counter(identities[identify(service)] for _ in range(12))))
    else:
        run(*sys.argv[1:])
