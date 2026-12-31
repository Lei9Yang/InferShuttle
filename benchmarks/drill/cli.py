"""Exercise one or two real ./di serve gateways against disposable loopback backends."""

import argparse
import json
import secrets
import signal
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .backend import LocalBackend
from .harness import QUEUE_TIMEOUT_S, STALE_S, HarnessError, LocalGateway, wait_for

CHAT = "/v1/chat/completions"
REJECTION_LIMIT_MS = 1500


class CheckFailed(HarnessError):
    """Only fixed diagnostic messages are safe to include in a public report."""


def check(condition, message):
    if not condition:
        raise CheckFailed(message)


def stream_events(reply):
    check(reply.status == 200, "stream did not start")
    check(reply.headers.get("content-type", "").startswith("text/event-stream"), "expected SSE")
    return [line[5:].strip() for line in reply.body.splitlines() if line.startswith(b"data:")]


def milliseconds(start):
    return round(1000 * (time.monotonic() - start), 2)


class Drill:
    def __init__(self):
        self.a, self.b = LocalBackend("a", slots=2), LocalBackend("b", slots=2)
        self.backends = (self.a, self.b)
        self.gateway = LocalGateway(self.backends)
        self.marker = "prompt-" + secrets.token_hex(12)
        self.responses = []
        self.steps = []

    @contextmanager
    def phase(self, name):
        start = time.monotonic()
        offset = len(self.responses)
        before = {p.name: p.requests for p in self.backends}
        row = {"name": name, "ok": False}
        self.steps.append(row)
        try:
            yield row
            row["ok"] = True
        finally:
            row.update(
                duration_ms=milliseconds(start),
                http_status=dict(Counter(self.responses[offset:])),
                upstream_attempts={p.name: p.requests - before[p.name] for p in self.backends},
            )
            label = "PASS" if row["ok"] else "FAIL"
            print(
                f"{label}  {name:24} {row['duration_ms']:>9.2f} ms  "
                f"chat={len(self.responses) - offset}  upstream={row['upstream_attempts']}",
                flush=True,
            )

    def chat(self, stream=False, headers=None, cancel=False):
        body = {
            "model": "chat",
            "messages": [{"role": "user", "content": self.marker}],
            "max_tokens": 8,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        reply = self.gateway.request(
            CHAT, key=self.gateway.api_key, body=body, headers=headers, cancel=cancel
        )
        self.responses.append(str(reply.status))
        return reply

    def success(self, reply, expected=None):
        check(reply.status == 200, "expected HTTP 200 from chat")
        pool = reply.headers.get("x-infershuttle-pool")
        check(pool in {"a", "b"} and (not expected or pool == expected), "wrong pool")
        result = reply.json()
        check(result["model"] == "chat", "upstream model leaked in reply")
        content = result["choices"][0]["message"]["content"]
        check(content == f"{pool} says hello", "reply does not match serving pool")
        check(result["usage"]["completion_tokens"] == 3, "missing non-stream usage")

    def trace(self, reply):
        rid = reply.headers.get("x-request-id")
        parent = reply.headers.get("traceparent", "").split("-")
        check(rid and len(parent) == 4, "missing trace response headers")

        def lookup():
            result = self.gateway.request(
                f"/admin/traces?request_id={rid}", key=self.gateway.admin_key
            )
            return result.json()["traces"]

        traces = wait_for(lookup, "request trace")
        check(len(traces) == 1 and traces[0]["request_id"] == rid, "request lookup mismatch")
        check(traces[0]["trace_id"] == parent[1], "traceparent mismatch")
        return traces[0]

    def pools(self):
        return self.gateway.status()["pools"]

    def idle(self):
        def released():
            status = self.gateway.status()
            admission = status["admission"]
            return (
                not status["observation"]["in_flight"]
                and not (admission["active"] or admission["queued"] or admission["tokens"])
                and not any(
                    pool["in_flight"] or pool["in_flight_tokens"]
                    for pool in status["pools"].values()
                )
            )

        wait_for(released, "lease release")

    def ready_metrics(self):
        wait_for(lambda: all(p["metrics_ok"] for p in self.pools().values()), "fresh metrics")

    def service(self):
        g = self.gateway
        check(g.request("/readyz").status == 200, "gateway is not ready")
        models = g.request("/v1/models", key=g.api_key).json()["data"]
        check([m["id"] for m in models] == ["chat"], "model discovery mismatch")
        self.ready_metrics()
        self.success(self.chat(), "a")  # Pool B advertises a queue before startup.
        self.a.update(status=502)
        reply = self.chat()
        self.a.update(status=200)
        self.success(reply, "b")
        attempts = self.trace(reply)["attempts"]
        check([a["pool"] for a in attempts] == ["a", "b"], "unsafe pre-output retry")
        self.success(self.chat(), "a")
        self.b.update(queue=0)
        trace_id, parent_id = secrets.token_hex(16), secrets.token_hex(8)
        reply = self.chat(stream=True, headers={"traceparent": f"00-{trace_id}-{parent_id}-01"})
        events = stream_events(reply)
        check(events and events[-1] == b"[DONE]", "missing SSE terminator")
        parsed = [json.loads(event) for event in events[:-1]]
        check(all(event["model"] == "chat" for event in parsed), "upstream model leaked in SSE")
        check(parsed[-1]["usage"]["completion_tokens"] == 3, "missing SSE usage")
        trace = self.trace(reply)
        check(
            trace["trace_id"] == trace_id and trace["parent_span_id"] == parent_id,
            "caller trace context lost",
        )
        check(trace["outcome"] == "ok" and trace["ttft_ms"] is not None, "bad stream trace")

    def telemetry(self):
        for backend in self.backends:
            backend.update(metrics=False)

        def stale():
            pools = self.pools()
            return (
                pools
                if all(
                    p["ready"]
                    and not p["metrics_ok"]
                    and not p["metrics_fresh"]
                    and (p["metrics_age_s"] or 0) > STALE_S
                    for p in pools.values()
                )
                else None
            )

        pools = wait_for(stale, "telemetry expiry with healthy models")
        reply = self.chat()
        self.success(reply)
        reason = self.trace(reply)["attempts"][0]["reason"]
        check(reason == "fallback", "expired metrics used for routing")
        for backend in self.backends:
            backend.update(metrics=True)
        self.ready_metrics()
        return round(min(p["metrics_age_s"] for p in pools.values()), 3)

    def isolate(self):
        self.a.update(healthy=False)
        wait_for(lambda: self.pools()["a"]["state"] == "open", "automatic isolation")
        check(self.gateway.request("/readyz").status == 200, "healthy pool lost readiness")
        before = self.a.requests
        for _ in range(3):
            self.success(self.chat(), "b")
        check(self.a.requests == before, "request sent to isolated pool")

    def recovery(self, row):
        state = self.pools()["a"]
        check(state["cooldown_remaining_s"] > 0, "missing circuit cooldown")
        probes = self.a.probes
        self.a.update(healthy=True)
        start = time.monotonic()

        def warm():
            current = self.pools()["a"]
            return current if current["state"] == "recovering" else None

        first = wait_for(warm, "limited recovery")
        row["first_slot_ms"] = milliseconds(start)
        row["recovery_probes"] = self.a.probes - probes
        check(row["recovery_probes"] >= 2 and first["slots"] == 1, "premature full recovery")
        check(row["first_slot_ms"] >= state["cooldown_remaining_s"] * 1000, "cooldown skipped")
        wait_for(lambda: self.pools()["a"]["state"] == "ready", "full capacity")
        check(self.pools()["a"]["slots"] == self.a.slots, "capacity did not recover")

    @contextmanager
    def occupied(self, workers):
        # Deterministic holds avoid racing fixed sleeps against the scheduler.
        self.idle()
        for backend in self.backends:
            backend.hold()
        with ThreadPoolExecutor(max_workers=workers + 1) as executor:
            try:
                pending = [executor.submit(self.chat) for _ in range(workers)]
                wait_for(lambda: self.a.active + self.b.active == workers, "in-flight work")
                yield executor
            finally:
                for backend in self.backends:
                    backend.release()
            for task in pending:
                self.success(task.result())
        self.idle()

    def saturation(self, row):
        slots = self.a.slots + self.b.slots
        with self.occupied(slots) as executor:
            before = self.a.requests + self.b.requests
            queued = executor.submit(self.chat)
            wait_for(lambda: self.gateway.status()["admission"]["queued"] == 1, "queue fill")
            excess = self.chat()
            timed_out = queued.result()
            for label, reply in (("queue_full", excess), ("queue_timeout", timed_out)):
                check(reply.status == 429, "admission did not shed overload with HTTP 429")
                check(reply.json()["error"]["code"] == label, "wrong overload rejection reason")
                check(int(reply.headers.get("retry-after", 0)) > 0, "missing Retry-After")
                check(reply.elapsed_ms < REJECTION_LIMIT_MS, "overload response exceeded bound")
                row[label] = {"status": reply.status, "ms": round(reply.elapsed_ms, 2)}
            check(timed_out.elapsed_ms >= QUEUE_TIMEOUT_S * 1000, "queue expired prematurely")
            check(self.a.requests + self.b.requests == before, "rejected work hit a backend")

    def control(self, backend, action):
        result = self.gateway.request(
            f"/admin/pools/{backend.name}/{action}", key=self.gateway.admin_key, body={}
        )
        check(result.status in (200, 202, 204), "pool control failed")

    def drain(self):
        with self.occupied(1):
            busy, free = (self.a, self.b) if self.a.active else (self.b, self.a)
            free.release()
            self.control(busy, "drain")
            pool = self.pools()[busy.name]
            check(pool["draining"] and pool["in_flight"] == 1, "drain lost in-flight work")
            before = busy.requests
            self.success(self.chat(), free.name)
            check(before == busy.requests, "new request entered draining pool")
        self.control(busy, "resume")
        wait_for(lambda: self.pools()[busy.name]["ready"], "pool resume")

    def interrupted(self):
        for backend in self.backends:
            backend.update(interrupt=True, chunk_delay_s=0.05)
        before = self.a.requests + self.b.requests
        reply = self.chat(stream=True)
        for backend in self.backends:
            backend.update(interrupt=False, chunk_delay_s=0)
        events = stream_events(reply)
        check(events and b"[DONE]" not in events, "bad interrupted SSE termination")
        token = json.loads(events[0])["choices"][0]["delta"]["content"]
        check(token == reply.headers.get("x-infershuttle-pool"), "partial output lost")
        trace = self.trace(reply)
        check(trace["outcome"] == "interrupted", "broken stream counted as success")
        check(
            len(trace["attempts"]) == 1 and self.a.requests + self.b.requests == before + 1,
            "stream replayed after first output",
        )
        self.idle()

    def client_cancel(self):
        # Ensure the upstream cannot complete before the gateway observes the disconnect.
        for backend in self.backends:
            backend.hold(after_first=True)
        try:
            reply = self.chat(stream=True, cancel=True)
            check(stream_events(reply), "cancelled before the first event")
            trace = self.trace(reply)
            check(trace["outcome"] == "cancelled", "client cancellation misclassified")
            check(len(trace["attempts"]) == 1, "cancelled request replayed")
            self.idle()
        finally:
            for backend in self.backends:
                backend.release()
        wait_for(lambda: self.a.active + self.b.active == 0, "cancelled stream cleanup")

    def unavailable(self, row):
        for backend in self.backends:
            backend.update(healthy=False)
        wait_for(lambda: all(p["state"] == "open" for p in self.pools().values()), "full outage")
        g = self.gateway
        check(g.request("/livez").status == 200, "gateway lost liveness")
        check(g.request("/readyz").status == 503, "empty gateway reported ready")
        before = self.a.requests + self.b.requests
        reply = self.chat()
        check(
            reply.status == 503 and reply.elapsed_ms < REJECTION_LIMIT_MS,
            "expected bounded HTTP 503",
        )
        check(self.a.requests + self.b.requests == before, "outage dispatched work")
        row["rejection_ms"] = round(reply.elapsed_ms, 2)
        self.idle()

    def redacted(self, data):
        for secret in (self.marker, self.gateway.api_key, self.gateway.admin_key):
            check(secret.encode() not in data, "prompt or credential disclosed")

    def audit(self, row):
        from prometheus_client.parser import text_string_to_metric_families

        g = self.gateway
        protected = {}
        check(g.request("/v1/models").status in (401, 403), "public model listing")
        for path in ("/admin/status", "/admin/traces", "/metrics"):
            for key in (None, g.api_key):
                check(g.request(path, key=key).status in (401, 403), "admin access allowed")
            response = g.request(path, key=g.admin_key)
            check(response.status == 200, "admin access denied")
            self.redacted(response.body)
            protected[path] = response
        check(not any(b.authorization_seen for b in self.backends), "credential forwarded")
        traces = protected["/admin/traces"].json()["traces"]
        ids = Counter(t["request_id"] for t in traces)
        check(len(traces) == len(ids) == len(self.responses), "missing or duplicate traces")
        attempts = Counter(a["pool"] for t in traces for a in t["attempts"])
        check(attempts == {b.name: b.requests for b in self.backends}, "dispatch counts disagree")
        outcomes = Counter(t["outcome"] for t in traces)
        status = protected["/admin/status"].json()["observation"]
        metrics = Counter()
        for family in text_string_to_metric_families(protected["/metrics"].body.decode()):
            for sample in family.samples:
                if sample.name == "infershuttle_requests_total":
                    metrics[sample.labels["outcome"]] += sample.value
        check(outcomes == Counter(status["outcomes"]) == metrics, "gateway counts disagree")
        row["outcomes"] = dict(outcomes)
        return ids

    def run(self):
        start = time.monotonic()
        report = {"schema": 1, "ok": False, "steps": self.steps}
        try:
            with ExitStack() as stack:
                with self.phase("startup"):
                    self.b.update(queue=100)
                    for backend in self.backends:
                        stack.enter_context(backend)
                    stack.enter_context(self.gateway)
                with self.phase("service-and-retry"):
                    self.service()
                with self.phase("expired-telemetry") as row:
                    row["min_age_s"] = self.telemetry()
                with self.phase("isolate"):
                    self.isolate()
                with self.phase("recover") as row:
                    self.recovery(row)
                with self.phase("bounded-queue") as row:
                    self.saturation(row)
                with self.phase("drain-and-resume"):
                    self.drain()
                with self.phase("client-cancellation"):
                    self.client_cancel()
                with self.phase("interrupted-stream"):
                    self.interrupted()
                with self.phase("all-unavailable") as row:
                    self.unavailable(row)
                with self.phase("access-and-telemetry") as row:
                    ids = self.audit(row)
                with self.phase("log-redaction"):
                    stack.close()  # Flush the gateway's asynchronous log writer first.
                    self.redacted(self.gateway.logs)
                    rows = self.gateway.request_log.splitlines()
                    logged = Counter(json.loads(line)["request_id"] for line in rows)
                    check(logged == ids, "request log and trace IDs disagree")
            report["ok"] = True
        except Exception as exc:
            # Never echo HTTP bodies, headers, process logs or vendor exceptions.
            report["error"] = str(exc) if isinstance(exc, HarnessError) else type(exc).__name__
        report.update(
            duration_ms=milliseconds(start),
            chat_responses=len(self.responses),
            upstream_attempts={p.name: p.requests for p in self.backends},
        )
        return report


def save_report(folder, report, name="report.json"):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / name
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        path.replace(folder / path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./di drill", description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "mode",
        nargs="?",
        choices=["transition", "fleet"],
        help="measure a fault during SSE traffic or rehearse two-gateway pool maintenance",
    )
    parser.add_argument(
        "--server",
        help="fleet only: absolute path to valkey-server or redis-server (default: PATH)",
    )
    parser.add_argument(
        "--replay", type=Path, help="transition only: analyze a saved samples.json offline"
    )
    parser.add_argument(
        "--out", type=Path, help="save report.json and, for live transition runs, samples.json"
    )
    args, extra = parser.parse_known_args(argv)
    if extra:
        # Unknown options can include a pasted database URL. Do not echo their values.
        parser.error("unsupported option, see ./di drill --help")
    if args.replay and args.mode != "transition":
        parser.error("--replay requires transition")
    if args.server is not None and args.mode != "fleet":
        parser.error("--server requires fleet")
    # Let regular service termination unwind the same contexts as Ctrl-C.
    on_main = threading.current_thread() is threading.main_thread()
    if on_main:
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        if args.mode == "transition":
            from .transition import execute

            return execute(args, save_report)
        if args.mode == "fleet":
            from .fleet import execute

            return execute(args)
        report = Drill().run()
    except KeyboardInterrupt:
        return 130
    finally:
        if on_main:
            signal.signal(signal.SIGTERM, previous)
    if args.out:
        save_report(args.out, report)
    if not report["ok"]:
        print(f"Drill failed: {report['error']}")
        return 1
    print(f"Passed {len(report['steps'])} checks in {report['duration_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
