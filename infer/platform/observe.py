"""Per-gateway latency, goodput and request tracing. No payloads or headers are retained."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import secrets
import stat
import threading
from collections import Counter, deque
from collections.abc import Iterable
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from queue import Full, Queue
from time import monotonic, time_ns
from urllib.parse import urlsplit

from .audit import AuditTrail

# Externally supplied values must never become free-form labels or event names.
_STAGES = {
    "validation",
    "admission",
    "routing",
    "upstream_headers",
    "upstream_first",
    "stream",
    "total",
}
_REASONS = {"load", "affinity", "switch", "fallback", "baseline", "retry"}
_OUTCOMES = {"ok", "error", "rejected", "cancelled", "interrupted", "timeout"}
_REJECTIONS = (
    "closed",
    "gateway_busy",
    "policy_mismatch",
    "domain_uninitialized",
    "domain_incomplete",
    "domain_changed",
    "fleet_mismatch",
    "fleet_unavailable",
    "pool_full",
    "pool_draining",
    "no_capacity",
    "tpm_limit",
    "rpm_limit",
    "token_budget",
    "queue_full",
    "concurrency_limit",
    "queue_timeout",
    "quota_unavailable",
    "quota_expired",
)
_BLOCKS = {
    "policy_starting",
    "policy_mismatch",
    "quota_unavailable",
    "fleet_starting",
    "fleet_mismatch",
    "fleet_unavailable",
    "domain_uninitialized",
    "domain_incomplete",
    "domain_changed",
    "pool_draining",
    "contract_missing",
    "contract_mismatch",
    "model_mismatch",
}
_FAILURE_CODES = (
    set(_REJECTIONS)
    | _BLOCKS
    | {
        "context_length_exceeded",
        "exceeds_pool_budget",
        "no_compatible_pool",
        "pool_lease_expired",
        "request_timeout",
        "upstream_timeout",
        "upstream_transport",
        "upstream_busy",
        "upstream_unavailable",
        "upstream_rejected_input",
        "upstream_response_too_large",
        "upstream_generation_failed",
        "invalid_upstream_response",
        "invalid_upstream_usage",
        "unexpected_stream_tail",
        "truncated_stream",
        "oversized_stream_prelude",
        "client_disconnect",
    }
)
_BAD_INPUT = {
    "unsupported_parameter",
    "unsupported_metadata",
    "invalid_session",
    "invalid_messages",
    "invalid_message",
    "text_content_only",
    "invalid_message_content",
    "invalid_tool_calls",
    "function_tools_only",
    "only_n_1_supported",
    "duplicate_output_limit",
    "invalid_output_limit",
    "invalid_stream",
    "invalid_stream_options",
}
_RESULTS = ("met", "missed", "unknown")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,127}")
_PARENT = re.compile(r"00-([a-f0-9]{32})-([a-f0-9]{16})-([a-f0-9]{2})")
_SECONDS = (
    0.001,
    0.005,
    0.01,
    0.015,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
    5,
    10,
    20,
    30,
    60,
    120,
)
_SLOTS = ("slots", "active", "tokens", "token_limit", "queued")
_POOL = (
    "ready",
    "draining",
    "slots",
    "available_slots",
    "in_flight",
    "token_capacity",
    "in_flight_tokens",
    "metrics_enabled",
    "metrics_ok",
    "metrics_fresh",
    "probe_age_s",
    "metrics_age_s",
    "cooldown_remaining_s",
)


def _name(value):
    if (
        isinstance(value, str)
        and _NAME.fullmatch(value)
        and "://" not in value
        and not value.lower().startswith(("sk-", "bearer."))
    ):
        return value
    return "unknown"


def _parent(header):
    match = _PARENT.fullmatch(header) if isinstance(header, str) else None
    if match and int(match[1], 16) and int(match[2], 16):
        return match.groups()
    return None


def _count(tokens):
    return tokens if type(tokens) is int and 0 <= tokens < 2**63 else 0


class _Log:
    """One process per log directory. All disk I/O is off the gateway event loop."""

    max_bytes = 8 * 1024 * 1024
    backups = 3

    def __init__(self, folder, dropped, *, audit=False):
        self.path = Path(folder) / ("audit.jsonl" if audit else "requests.jsonl")
        self._limit = min(self.max_bytes, 1024 * 1024) if audit else self.max_bytes
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.path.parent.is_symlink():
            raise ValueError("Use a dedicated request log directory without symlinks")
        self.dropped = dropped
        self.queue = Queue(maxsize=128 if audit else 512)
        self.worker = threading.Thread(
            target=self._run, name=self.path.stem + "-log", daemon=True
        )
        # Pin the directory. Even a later symlink swap cannot redirect writes or rotation.
        self._dir = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            self.worker.start()
        except RuntimeError:
            os.close(self._dir)
            raise

    def submit(self, event):
        try:
            self.queue.put_nowait(event)
        except Full:
            self.dropped.inc()

    def _size(self, name):
        try:
            target = os.stat(name, dir_fd=self._dir, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(target.st_mode) or target.st_nlink != 1:
            raise ValueError("Unsafe log target")
        return target.st_size

    def _run(self):
        name = self.path.name
        while (event := self.queue.get()) is not None:
            try:
                line = (json.dumps(event, separators=(",", ":")) + "\n").encode()
                if (self._size(name) or 0) + len(line) > self._limit:
                    for index in range(self.backups, 0, -1):
                        source = name if index == 1 else f"{name}.{index - 1}"
                        if self._size(source) is not None:
                            destination = f"{name}.{index}"
                            self._size(destination)
                            os.replace(
                                source, destination, src_dir_fd=self._dir, dst_dir_fd=self._dir
                            )
                flags = os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
                fd = os.open(name, flags, 0o600, dir_fd=self._dir)
                with os.fdopen(fd, "ab") as log:
                    target = os.fstat(fd)
                    if not stat.S_ISREG(target.st_mode) or target.st_nlink != 1:
                        raise ValueError("Unsafe log target")
                    os.fchmod(log.fileno(), 0o600)
                    log.write(line)
            except (OSError, ValueError):
                self.dropped.inc()

    def close(self):
        self.queue.put(None)
        self.worker.join()
        os.close(self._dir)


def _otel(endpoint):
    """Isolated provider. No process-wide OpenTelemetry changes or implicit exporters."""
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Expected an OTLP HTTP endpoint without credentials or query")
    if parsed.path in ("", "/"):
        endpoint = endpoint.rstrip("/") + "/v1/traces"
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased
    except ImportError as error:
        raise ValueError("OTLP requires opentelemetry-sdk and OTLP HTTP exporter") from error

    provider = TracerProvider(
        resource=Resource({"service.name": "infershuttle"}),
        sampler=ParentBased(ALWAYS_ON),
        shutdown_on_exit=False,
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint, timeout=2),
            schedule_delay_millis=1000,
            max_queue_size=256,
            max_export_batch_size=128,
        )
    )
    return provider


class Observer:
    """One instance per server. All request methods are synchronous on its event loop."""

    def __init__(self, *, log_dir: Path | None = None, otlp_endpoint: str | None = None):
        from prometheus_client import CollectorRegistry, Gauge, Histogram
        from prometheus_client import Counter as PromCounter

        self._registry = CollectorRegistry()
        self._closed = False
        self._start = monotonic()
        self._history = deque(maxlen=256)
        self._totals = Counter()
        self._slo = Counter()
        self._live = 0
        self._models = set()
        self._pools = set()
        self._previous = Counter()
        self._cumulative = Counter()
        self._control = {}

        def counter(name, help_text, *labels):
            return PromCounter("infershuttle_" + name, help_text, labels, registry=self._registry)

        def gauge(name, help_text, *labels):
            return Gauge("infershuttle_" + name, help_text, labels, registry=self._registry)

        def elapsed(name, help_text, label="model"):
            return Histogram(
                "infershuttle_" + name + "_seconds",
                help_text,
                [label],
                buckets=_SECONDS,
                registry=self._registry,
            )

        self._begun = gauge("in_flight", "Logical requests not yet terminated.", "model")
        self._requests = counter(
            "requests", "Finished logical requests, including failures.", "model", "outcome"
        )
        self._failed_requests = counter(
            "request_failures",
            "Terminal failures, one per unsuccessful request.",
            "model",
            "reason",
        )
        self._results = counter(
            "slo_requests", "SLO outcome of each finished request.", "model", "result"
        )
        self._attempts = counter("attempts", "Dispatch attempts by pool.", "pool", "reason")
        self._usage = counter("tokens", "Verified upstream usage.", "model", "direction")
        self._duration = elapsed("request_duration", "Gateway latency of completed requests.")
        self._ttft = elapsed("ttft", "Time to first content event in successful streams.")
        self._tpot = elapsed("tpot", "Average output token interval in successful streams.")
        self._gap = elapsed("max_gap", "Longest inter-event gap in successful streams.")
        self._stages = elapsed("stage", "Measured gateway stage duration.", "stage")
        self._admission = {
            key: gauge("admission_" + key, f"Admission {key} by model.", "model")
            for key in _SLOTS
        }
        self._rejections = counter("admission_rejected", "Admission denials.", "reason")
        self._model_ready = gauge("model_ready", "Model has a serving pool.", "model")
        self._blocked = gauge("pool_blocked", "Active pool exclusion.", "model", "pool", "reason")
        for reason in _REJECTIONS:
            self._rejections.labels(reason)
        self._health = {
            key: gauge(
                "pool_" + (key[:-2] + "_seconds" if key.endswith("_s") else key),
                f"Pool {key} by model.",
                "model",
                "pool",
            )
            for key in _POOL
        }
        self._dropped = counter("log_dropped", "Local request records dropped.")
        self._audit = AuditTrail(counter)
        audit_dropped = counter("audit_log_dropped", "Local admin write records dropped.")
        self._signals = {
            "ready": gauge("ready", "Gateway is accepting model traffic."),
            "draining": gauge("draining", "Operator initiated gateway drain."),
            "catalog_enabled": gauge("catalog_enabled", "Pool directory watcher enabled."),
            "reload_error": gauge("reload_error", "Latest configuration reload failed."),
            "stale_pools": gauge("stale_pools", "Ready pools missing configured load metrics."),
            "quota_enabled": gauge("quota_enabled", "Global quota configured."),
            "chat_connections": gauge("chat_connections", "Active chat handlers."),
            "fleet_enabled": gauge("fleet_enabled", "Shared pool coordination configured."),
            "fleet_error": gauge("fleet_error", "Shared pool control state unavailable."),
            "policy_mismatch": gauge(
                "policy_mismatch", "Gateway policy differs from shared policy."
            ),
            "domain_uninitialized": gauge("domain_uninitialized", "Shared domain has no state."),
            "domain_incomplete": gauge("domain_incomplete", "Shared domain state is incomplete."),
            "domain_changed": gauge(
                "domain_changed", "Shared domain changed under a running gateway."
            ),
            "quota_active": gauge("quota_active", "Global quota leases held by this gateway."),
            "quota_available": gauge(
                "quota_available", "Last Redis call succeeded. NaN until observed."
            ),
        }
        self._failures = {
            "reload_failures": counter("reload_failures", "Rejected configuration reloads."),
            "quota_failures": counter("quota_failures", "Failed calls to global quota storage."),
            "quota_lost": counter("quota_lost", "Global leases lost after grant."),
        }
        self.snapshot(admission={}, pools={})
        self._provider = _otel(otlp_endpoint) if otlp_endpoint else None
        self._tracer = self._provider.get_tracer("infershuttle") if self._provider else None
        self._writer = self._audit_writer = None
        try:
            if log_dir:
                self._writer = _Log(log_dir, self._dropped)
                self._audit_writer = _Log(log_dir, audit_dropped, audit=True)
        except (OSError, ValueError, RuntimeError):
            if self._writer:
                self._writer.close()
            if self._provider:
                self._provider.shutdown()
            raise

    @staticmethod
    def _label(field, seen, max_values):
        name = _name(field)
        if name not in seen and len(seen) >= max_values:
            return "other"
        seen.add(name)
        return name

    def _model(self, name):
        # Expose zero counters at the first scrape, including for an idle service.
        if name not in self._models:
            key = self._label(name, self._models, 128)
            for result in _RESULTS:
                self._results.labels(key, result)
            for outcome in sorted(_OUTCOMES):
                self._requests.labels(key, outcome)
            self._begun.labels(key)
            return key
        return name

    def begin(self, model: str, tenant: str, traceparent: str | None = None) -> Trace:
        if self._closed:
            raise RuntimeError("Observer is closed")
        key = self._model(model)
        trace = Trace(self, key, _name(tenant), traceparent)
        self._live += 1
        self._begun.labels(key).inc()
        return trace

    def audit(
        self,
        *,
        scope: str,
        operation: str,
        status: int,
        instance_id: str,
        pool_id: str | None = None,
        pool_ids: Iterable[str] = (),
        operator=None,
    ) -> str | None:
        """Use configured pool IDs and the server's process ID, never client metadata."""
        if self._closed:
            return None
        event = self._audit.record(
            scope=scope,
            operation=operation,
            status=status,
            instance_id=instance_id,
            pool_id=pool_id,
            pool_ids=pool_ids,
            operator=operator,
        )
        if event is None:
            return None
        if self._audit_writer:
            self._audit_writer.submit(event)
        return event["audit_id"]

    def audits(self, *, limit: int = 50) -> list[dict]:
        return self._audit.recent(limit)

    def _sync_count(self, key, metric, value):
        # Controllers can be replaced. Advance each exported counter only by the delta.
        previous = self._previous[key]
        delta = value - previous if value >= previous else value
        metric.inc(delta)
        self._previous[key] = value
        self._cumulative[key] += delta
        return self._cumulative[key]

    def snapshot(
        self,
        *,
        admission: dict,
        pools: dict,
        ready: bool | None = None,
        draining: bool = False,
        catalog_enabled: bool = False,
        reload_failures: int = 0,
        reload_error: str | None = None,
        quota: dict | None = None,
        ready_by_model: dict[str, bool] | None = None,
        fleet: dict | None = None,
    ):
        """Replace all gauges so drained/deleted pools do not survive later scrapes."""
        for gauge in (*self._health.values(), *self._admission.values()):
            gauge.clear()
        self._model_ready.clear()
        self._blocked.clear()
        for model, value in (ready_by_model or {}).items():
            self._model_ready.labels(self._model(model)).set(bool(value))
        for name, fields in admission.get("models", {}).items():
            model = self._model(name)
            for key, gauge in self._admission.items():
                gauge.labels(model).set(fields.get(key, 0))
        for reason in _REJECTIONS:
            value = _count(admission.get("rejected", {}).get(reason, 0))
            self._sync_count(reason, self._rejections.labels(reason), value)
        stale = 0
        limits = quota or {}
        fleet_error = (fleet or {}).get("error")
        faults = {limits.get("policy_error"), fleet_error}
        for pool, fields in pools.items():
            model = self._model(fields["model"])
            name = _name(pool)
            if reason := fields.get("blocked"):
                code = reason if reason in _BLOCKS else "other"
                faults.add(code)
                self._blocked.labels(model, name, code).set(1)
            if (
                fields.get("ready")
                and fields.get("metrics_enabled")
                and not fields.get("metrics_fresh")
            ):
                stale += 1
            for key, gauge in self._health.items():
                if (value := fields.get(key)) is not None:
                    gauge.labels(model, name).set(value)
        available = limits.get("available")
        self._control = {
            "ready": ready,
            "draining": bool(draining),
            "catalog_enabled": bool(catalog_enabled),
            "reload_error": bool(reload_error),
            "reload_failures": _count(reload_failures),
            "stale_pools": stale,
            "quota_enabled": quota is not None,
            "chat_connections": _count(admission.get("chat_connections")),
            "fleet_enabled": fleet is not None,
            "fleet_error": bool(fleet_error),
            "policy_mismatch": "policy_mismatch" in faults,
            "domain_uninitialized": "domain_uninitialized" in faults,
            "domain_incomplete": "domain_incomplete" in faults,
            "domain_changed": "domain_changed" in faults,
            "quota_available": available if type(available) is bool else None,
            "quota_active": _count(limits.get("active")),
            "quota_failures": _count(limits.get("failures")),
            "quota_lost": _count(limits.get("lost")),
        }
        for name, metric in self._signals.items():
            signal = self._control[name]
            metric.set(math.nan if signal is None else signal)
        for name, metric in self._failures.items():
            self._control[name] = self._sync_count(name, metric, self._control[name])

    def render(self) -> bytes:
        from prometheus_client import generate_latest

        return generate_latest(self._registry)

    def summary(self) -> dict:
        elapsed = max(0, monotonic() - self._start)
        return {
            "uptime_s": round(elapsed, 3),
            "requests": sum(self._totals.values()),
            "in_flight": self._live,
            "outcomes": {key: self._totals[key] for key in sorted(_OUTCOMES)},
            "slo": {key: self._slo[key] for key in _RESULTS},
            "control": self._control.copy(),
            "audit": self._audit.summary(),
            "goodput_rps": round(self._slo["met"] / elapsed, 6) if elapsed else 0,
        }

    def recent(self, *, trace_id=None, request_id=None, limit=50) -> list[dict]:
        """The most recent completed requests, newest first. No request bodies or keys."""
        if limit < 1:
            return []
        found = []
        for event in reversed(self._history):
            if trace_id is not None and event["trace_id"] != trace_id:
                continue
            if request_id is not None and event["request_id"] != request_id:
                continue
            found.append(deepcopy(event))
            if len(found) == limit:
                break
        return found

    async def close(self):
        if self._closed:
            return
        self._closed = True
        if self._writer:
            await asyncio.to_thread(self._writer.close)
        if self._audit_writer:
            await asyncio.to_thread(self._audit_writer.close)
        if self._provider:
            await asyncio.to_thread(self._provider.shutdown)

    def _record(self, event):
        model = event["model"]
        outcome = event["outcome"]
        slo = event["slo"]
        self._live -= 1
        self._begun.labels(model).dec()
        self._totals[outcome] += 1
        self._slo[slo] += 1
        self._requests.labels(model, outcome).inc()
        if event["failure_reason"] is not None:
            self._failed_requests.labels(model, event["failure_reason"]).inc()
        self._results.labels(model, slo).inc()
        self._duration.labels(model).observe(event["total_ms"] / 1000)
        if outcome == "ok":
            for field, metric in (
                ("ttft_ms", self._ttft),
                ("tpot_ms", self._tpot),
                ("max_gap_ms", self._gap),
            ):
                if event[field] is not None:
                    metric.labels(model).observe(event[field] / 1000)
        for field, direction in (
            ("prompt_tokens", "prompt"),
            ("completion_tokens", "completion"),
        ):
            if event[field]:
                self._usage.labels(model, direction).inc(event[field])
        self._history.append(event)
        if self._writer and not self._closed:
            self._writer.submit(event)


class Trace:
    """A logical request. Retries add events, not extra goodput samples."""

    def __init__(self, observer: Observer, model: str, tenant: str, header: str | None):
        self._observer = observer
        self._model = model
        self._tenant = tenant
        self._start = monotonic()
        self._wall = time_ns()
        self._finished = False
        self._first = self._last = self._max_gap = None
        self._stages = Counter()
        self._attempts = []
        self.request_id = secrets.token_hex(16)
        parent = _parent(header)
        self._parent_id = parent[1] if parent else None
        self._span = None
        if observer._tracer is not None:
            from opentelemetry.context import Context
            from opentelemetry.trace import SpanKind
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

            propagator = TraceContextTextMapPropagator()
            context = (
                propagator.extract({"traceparent": header}, context=Context())
                if parent
                else Context()
            )
            self._span = observer._tracer.start_span(
                "infershuttle.request",
                context=context,
                kind=SpanKind.SERVER,
                start_time=self._wall,
                attributes={
                    "infershuttle.request_id": self.request_id,
                    "gen_ai.request.model": model,
                },
            )
        if self._span and (span := self._span.get_span_context()).is_valid:
            self.trace_id = f"{span.trace_id:032x}"
            self.span_id = f"{span.span_id:016x}"
            flags = int(span.trace_flags)
        else:
            self.trace_id = parent[0] if parent else secrets.token_hex(16)
            self.span_id = secrets.token_hex(8)
            flags = int(parent[2], 16) if parent else 1
        self.traceparent = f"00-{self.trace_id}-{self.span_id}-{flags:02x}"

    def _elapsed(self):
        return max(0, monotonic() - self._start)

    def stage(self, name: str, duration_s: float):
        if (
            self._finished
            or name not in _STAGES
            or duration_s < 0
            or not math.isfinite(duration_s)
        ):
            return
        self._observer._stages.labels(name).observe(duration_s)
        self._stages[name] += duration_s
        if self._span:
            self._span.add_event("gateway." + name, {"duration_ms": duration_s * 1000})

    def attempt(self, pool: str, reason: str):
        if self._finished:
            return
        key = self._observer._label(pool, self._observer._pools, 256)
        reason = reason if reason in _REASONS else "other"
        self._observer._attempts.labels(key, reason).inc()
        if len(self._attempts) < 16:
            self._attempts.append(
                {"pool": key, "reason": reason, "at_ms": round(self._elapsed() * 1000, 3)}
            )
        if self._span:
            self._span.add_event("gateway.dispatch", {"pool": key, "reason": reason})

    def first_token(self):
        if not self._finished and self._first is None:
            self.token()

    def token(self):
        """Call once per visible stream event. Never pass model output to the observer."""
        if self._finished:
            return
        elapsed = self._elapsed()
        if self._first is None:
            self._first = elapsed
            if self._span:
                self._span.add_event("gateway.first_token")
        else:
            self._max_gap = max(self._max_gap or 0, elapsed - self._last)
        self._last = elapsed

    def finish(
        self,
        status: int,
        outcome: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_slo_ms: float = 0,
        tpot_slo_ms: float = 0,
        reason: str | None = None,
    ):
        if self._finished:
            return
        self._finished = True
        total = self._elapsed()
        if outcome not in _OUTCOMES or (outcome == "ok" and not 200 <= status < 300):
            outcome = "error"
        if outcome == "ok":
            reason = None
        elif reason in _BAD_INPUT:
            reason = "invalid_request"
        elif reason not in _FAILURE_CODES:
            reason = "cancelled" if outcome == "cancelled" else "other"
        completion = _count(completion_tokens)
        ttft = round(self._first * 1000, 6) if self._first is not None else None
        tpot = None
        if self._max_gap is not None and completion > 1:
            tpot = round((self._last - self._first) * 1000 / (completion - 1), 6)
        enabled = [
            (ms, limit)
            for ms, limit in ((ttft, ttft_slo_ms), (tpot, tpot_slo_ms))
            if limit > 0 and math.isfinite(limit)
        ]
        if outcome != "ok" or any(ms is not None and ms > limit for ms, limit in enabled):
            result = "missed"
        elif enabled and all(ms is not None for ms, _ in enabled):
            result = "met"
        else:
            result = "unknown"
        event = {
            "started_at": datetime.fromtimestamp(self._wall / 1e9, UTC).isoformat(),
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self._parent_id,
            "model": self._model,
            "tenant": self._tenant,
            "status": status,
            "outcome": outcome,
            "failure_reason": reason,
            "slo": result,
            "ttft_slo_ms": ttft_slo_ms if 0 < ttft_slo_ms < math.inf else None,
            "tpot_slo_ms": tpot_slo_ms if 0 < tpot_slo_ms < math.inf else None,
            "total_ms": round(total * 1000, 3),
            "ttft_ms": round(ttft, 3) if ttft is not None else None,
            "tpot_ms": round(tpot, 3) if tpot is not None else None,
            "max_gap_ms": round(self._max_gap * 1000, 3) if self._max_gap is not None else None,
            "stages_ms": {k: round(value * 1000, 3) for k, value in self._stages.items()},
            "attempts": self._attempts,
            "prompt_tokens": _count(prompt_tokens),
            "completion_tokens": completion,
        }
        self._observer._record(event)
        if self._span:
            from opentelemetry.trace import StatusCode

            self._span.set_attributes(
                {
                    "http.response.status_code": status,
                    "infershuttle.outcome": outcome,
                    "infershuttle.slo": result,
                    "gen_ai.usage.input_tokens": event["prompt_tokens"],
                    "gen_ai.usage.output_tokens": completion,
                }
            )
            if reason:
                self._span.set_attribute("infershuttle.failure_reason", reason)
            for key in ("ttft_ms", "tpot_ms", "max_gap_ms"):
                if event[key] is not None:
                    self._span.set_attribute(f"infershuttle.{key}", event[key])
            self._span.set_status(StatusCode.OK if outcome == "ok" else StatusCode.ERROR)
            self._span.end(end_time=self._wall + int(total * 1e9))
