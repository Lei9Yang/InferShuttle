"""Pool discovery, local reservations and circuit breaking for one asyncio loop.

All routing decisions and accounting are synchronous. Network I/O only happens
in the independent health and telemetry pollers, never in reserve().
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic

import httpx

from ..scheduler.telemetry import GAUGES, parse_workers

_MODELS_LIMIT = 1 << 20
_METRICS_LIMIT = 4 << 20


def _integer(value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")


def _url(value: str, *, base: bool = False) -> str:
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("Invalid pool endpoint")
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, ValueError):
        raise ValueError("Invalid pool endpoint") from None
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or (url.port is not None and not 1 <= url.port <= 65535)
        or "#" in value
        or "?" in value
        or "\\" in value
        or (base and not url.raw_path.rstrip(b"/").endswith(b"/v1"))
    ):
        raise ValueError("Expected an HTTP(S) endpoint without credentials, query or fragment")
    return value.rstrip("/") if base else value


@dataclass(frozen=True, slots=True)
class PoolSpec:
    id: str
    model: str
    upstream_model: str
    base_url: str = field(repr=False)
    weight: int = 1
    slots: int = 8
    token_capacity: int = 0
    metrics_url: str | None = field(default=None, repr=False)
    namespace: str | None = None
    api_key: str | None = field(default=None, repr=False)
    adapter: str = "openai"
    version: str | None = None
    contract: str | None = None
    context_limit: int | None = None
    supports_tools: bool | None = None

    def __post_init__(self):
        if self.context_limit is not None:
            _integer(self.context_limit, 1)
        if self.supports_tools is not None and type(self.supports_tools) is not bool:
            raise ValueError("Invalid tools capability")
        if self.contract is not None and (
            not isinstance(self.contract, str)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", self.contract)
        ):
            raise ValueError("Invalid pool contract")
        if self.version is not None and (
            not isinstance(self.version, str)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", self.version)
        ):
            raise ValueError("Invalid pool version")
        if not isinstance(self.id, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", self.id
        ):
            raise ValueError("Invalid pool id")
        for name in (self.model, self.upstream_model):
            if (
                not isinstance(name, str)
                or not name.strip()
                or "://" in name
                or not name.isprintable()
            ):
                raise ValueError("Invalid model name")
        _integer(self.weight, 1)
        _integer(self.slots, 1)
        _integer(self.token_capacity)
        if self.adapter not in ("openai", "litellm"):
            raise ValueError("Invalid pool adapter")
        object.__setattr__(self, "base_url", _url(self.base_url, base=True))
        if self.metrics_url is not None:
            _url(self.metrics_url)
        if self.namespace is not None and (
            not isinstance(self.namespace, str)
            or not self.namespace.strip()
            or not self.namespace.isprintable()
            or "://" in self.namespace
        ):
            raise ValueError("Invalid metrics namespace")
        if self.api_key is not None and (
            not isinstance(self.api_key, str) or not re.fullmatch(r"[!-~]+", self.api_key)
        ):
            raise ValueError("Invalid upstream credential")

    def same_backend(self, other: PoolSpec | None) -> bool:
        """Only slot, token and weight changes preserve this pool's generation."""
        return (
            other is not None
            and replace(
                self, slots=other.slots, token_capacity=other.token_capacity, weight=other.weight
            )
            == other
        )


@dataclass(eq=False, slots=True)
class _Pool:
    spec: PoolSpec
    generation: int
    state: str = "probing"
    draining: bool = False
    blocked: str | None = None
    in_flight: int = 0
    tokens: int = 0
    epoch: int = 0
    probe_failures: int = 0
    request_failures: int = 0
    probe_at: float | None = None
    probe_error: str | None = None
    blocked_until: float = 0.0
    successes: int = 0
    warm_slots: int = 1
    metrics_ok: bool = False
    metrics_error: str | None = None
    sample: dict | None = None
    health_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    metrics_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def slots(self) -> int:
        if self.draining or self.blocked:
            return 0
        if self.state == "recovering":
            return min(self.spec.slots, self.warm_slots)
        return self.spec.slots if self.state == "ready" else 0

    def available(self, tokens: int) -> bool:
        limit = self.spec.token_capacity
        return self.in_flight < self.slots and (
            not limit or self.tokens + max(tokens, 1) <= limit
        )


class PoolUnavailable(RuntimeError):
    """The pool became unhealthy, full or drained before reservation."""


class _Rejected(Exception):
    """Only raised here, with a fixed diagnostic safe to expose to operators."""


class Ticket:
    """A lease on one generation. Settle exactly once, also on cancellation."""

    def __init__(self, owner: Registry, pool: _Pool, tokens: int):
        self.spec = pool.spec
        self._owner = owner
        self._pool = pool
        self._epoch = pool.epoch
        self._tokens = tokens
        self._released = False

    def release(self, success: bool | None = None) -> bool:
        if self._released:
            return False
        self._released = True
        pool = self._pool
        # A drained pool's old requests still hold model-level admission
        # leases. Refresh only if this release shrinks that allowance, or trips
        # the circuit. Ordinary completions never scan all models.
        limit = pool.spec.token_capacity
        changed = pool.in_flight > pool.slots or (0 < limit < pool.tokens and self._tokens > 0)
        pool.in_flight -= 1
        pool.tokens -= self._tokens
        if not self._owner._current(pool):
            return True
        if self._epoch == pool.epoch:
            if success is False:
                before = pool.state
                self._owner._failure(pool, active=False)
                changed |= pool.state != before
            elif success is True:
                pool.request_failures = 0
        if changed:
            self._owner._changed()
        return True


def _workers(payload: bytes, spec: PoolSpec) -> list[dict]:
    # Plain vLLM may expose a single engine without an engine label. Never
    # fabricate ranks for a partial Dynamo scrape or merge different namespaces.
    lines = [line for line in payload.decode().splitlines() if line.startswith(tuple(GAUGES))]
    namespace = spec.namespace
    if namespace is None and any("dynamo_namespace=" in line for line in lines):
        from prometheus_client.parser import text_string_to_metric_families

        namespaces = {
            s.labels.get("dynamo_namespace")
            for family in text_string_to_metric_families("\n".join(lines))
            for s in family.samples
            if s.labels.get("model_name", s.labels.get("model")) == spec.upstream_model
        }
        if len(namespaces) != 1:
            raise ValueError("Specify a unique metrics namespace")
        namespace = namespaces.pop()
    if not any(
        key in line for line in lines for key in ("engine=", "worker_id=", "dynamo_namespace=")
    ):
        lines = [line.replace("{", '{engine="0",', 1) for line in lines]
    return parse_workers("\n".join(lines), spec.upstream_model, namespace)


class Registry:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        probe_interval_s: float = 2,
        probe_timeout_s: float = 1,
        failure_threshold: int = 2,
        recovery_threshold: int = 2,
        cooldown_s: float = 5,
        on_change: Callable[[], None] | None = None,
    ):
        for seconds in (probe_interval_s, probe_timeout_s, cooldown_s):
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid probe timing")
        if not probe_interval_s or not probe_timeout_s:
            raise ValueError("Probe interval and timeout must be positive")
        _integer(failure_threshold, 1)
        _integer(recovery_threshold, 1)
        self._client = client
        self._interval = probe_interval_s
        self._timeout = probe_timeout_s
        self._threshold = failure_threshold
        self._recovery = recovery_threshold
        self._cooldown = cooldown_s
        self._changed = on_change or (lambda: None)
        self._entries: dict[str, _Pool] = {}
        self._by_model: dict[str, list[_Pool]] = {}
        self._tasks: dict[asyncio.Task, _Pool] = {}
        self._generation = 0
        self._started = False
        self._closed = False

    def _current(self, pool: _Pool) -> bool:
        return not self._closed and self._entries.get(pool.spec.id) is pool

    def replace(self, specs: Sequence[PoolSpec]) -> None:
        """Atomically publish a complete configuration. Preserve live limits on resize."""
        if self._closed:
            raise RuntimeError("Registry closed")
        specs = list(specs)
        if not all(isinstance(spec, PoolSpec) for spec in specs):
            raise ValueError("Expected pool specifications")
        if len({spec.id for spec in specs}) != len(specs):
            raise ValueError("Duplicate pool id")
        previous = self._entries
        if [p.spec for p in previous.values()] == specs:
            return
        updated = {}
        for spec in specs:
            old = previous.get(spec.id)
            if old and old.spec.same_backend(spec):
                old.spec = spec
                if old.state == "recovering" and old.warm_slots >= spec.slots:
                    old.state = "ready"
                updated[spec.id] = old
            else:
                self._generation += 1
                updated[spec.id] = _Pool(
                    spec, self._generation, draining=bool(old and old.draining)
                )
        by_model = {}
        for pool in updated.values():
            by_model.setdefault(pool.spec.model, []).append(pool)
        # Publish both indexes together, preserving the order of this generation.
        self._entries, self._by_model = updated, by_model
        if self._started:
            for task, pool in self._tasks.items():
                if not self._current(pool):
                    task.cancel()
            for key, pool in updated.items():
                if previous.get(key) is not pool:
                    self._launch(pool)
        self._changed()

    def set_blocks(self, reasons: dict[str, str]) -> None:
        """Apply all external eligibility constraints in one capacity transition."""
        changed = False
        for key, pool in self._entries.items():
            if pool.blocked != reasons.get(key):
                pool.blocked = reasons.get(key)
                changed = True
        if changed:
            self._changed()

    def drain(self, id: str) -> None:
        pool = self._entries[id]
        if not pool.draining:
            pool.draining = True
            self._changed()

    def resume(self, id: str) -> None:
        pool = self._entries[id]
        if pool.draining:
            pool.draining = False
            self._changed()

    def fits(self, model: str, tokens: int = 0) -> bool:
        """Can a single configured pool ever accommodate this request?"""
        _integer(tokens)
        return any(
            not p.spec.token_capacity or tokens <= p.spec.token_capacity
            for p in self._by_model.get(model, ())
        )

    def available(self, model: str, tokens: int = 0) -> dict[str, PoolSpec]:
        _integer(tokens)
        return {p.spec.id: p.spec for p in self._by_model.get(model, ()) if p.available(tokens)}

    def ready(self, pool_id: str) -> bool:
        return bool(self._entries[pool_id].slots)

    def capacity(self, model: str) -> tuple[int, int]:
        """Healthy totals including occupied slots. A zero token budget means unmetered."""
        slots = tokens = 0
        unmetered = False
        for p in self._by_model.get(model, ()):
            if count := p.slots:
                slots += count
                tokens += p.spec.token_capacity
                unmetered |= not p.spec.token_capacity
        return slots, 0 if unmetered else tokens

    def admission_capacity(self, model: str) -> tuple[int, int]:
        """Healthy totals plus leases stranded by draining, a trip or a resize.

        Admission subtracts all current leases, even those on isolated pools.
        Offset those leases exactly once so idle peers retain their capacity.
        Never advertise a model with no healthy pool.
        """
        slots, tokens = self.capacity(model)
        if not slots:
            return 0, 0
        metered = bool(tokens)
        for p in self._by_model[model]:
            slots += max(0, p.in_flight - p.slots)
            if metered:
                effective = p.spec.token_capacity if p.slots else 0
                tokens += max(0, p.tokens - effective)
        return slots, tokens

    def reserve(self, id: str, tokens: int = 0) -> Ticket:
        _integer(tokens)
        pool = self._entries[id]
        if not pool.available(tokens):
            raise PoolUnavailable("Pool cannot accept this request")
        ticket = Ticket(self, pool, tokens)
        pool.in_flight += 1
        pool.tokens += tokens
        return ticket

    def snapshots(self, model: str) -> dict[str, dict]:
        """Return the latest complete samples. Call telemetry.fresh() at decision time."""
        return {
            p.spec.id: {**p.sample, "ranks": [rank.copy() for rank in p.sample["ranks"]]}
            for p in self._by_model.get(model, ())
            if p.slots and p.sample
        }

    def status(self) -> dict[str, dict]:
        now = monotonic()
        result = {}
        for key, p in self._entries.items():
            budget = p.spec.token_capacity if p.slots else 0
            result[key] = {
                "model": p.spec.model,
                "adapter": p.spec.adapter,
                "version": p.spec.version,
                "generation": p.generation,
                "state": (
                    "closed"
                    if self._closed
                    else "draining"
                    if p.draining
                    else "blocked"
                    if p.blocked
                    else p.state
                ),
                "blocked": p.blocked,
                "health": p.state,
                "ready": bool(p.slots),
                "draining": p.draining,
                "slots": p.slots,
                "configured_slots": p.spec.slots,
                "available_slots": max(0, p.slots - p.in_flight),
                "in_flight": p.in_flight,
                "configured_token_capacity": p.spec.token_capacity,
                "token_capacity": budget,
                "in_flight_tokens": p.tokens,
                "available_tokens": None if p.slots and not budget else max(0, budget - p.tokens),
                "full": bool(p.slots) and not p.available(0),
                "probe_age_s": now - p.probe_at if p.probe_at is not None else None,
                "probe_error": p.probe_error,
                "probe_failures": p.probe_failures,
                "request_failures": p.request_failures,
                "cooldown_remaining_s": max(0.0, p.blocked_until - now),
                "metrics_enabled": bool(p.spec.metrics_url),
                "metrics_ok": p.metrics_ok,
                "metrics_error": p.metrics_error,
                "metrics_age_s": now - p.sample["at"] if p.sample else None,
            }
        return result

    def _failure(self, pool: _Pool, *, active: bool) -> None:
        pool.successes = 0
        if active:
            pool.probe_failures += 1
        else:
            pool.request_failures += 1
        if (
            pool.state in {"open", "recovering"}
            or max(pool.probe_failures, pool.request_failures) >= self._threshold
        ):
            pool.state = "open"
            pool.epoch += 1
            pool.blocked_until = monotonic() + self._cooldown
            pool.sample = None
            pool.metrics_ok = False

    def _healthy(self, pool: _Pool) -> None:
        pool.probe_failures = 0
        if pool.state == "probing":
            pool.state = "ready"
        elif pool.state == "open":
            pool.successes += 1
            if pool.successes >= self._recovery:
                pool.request_failures = 0
                pool.warm_slots = 1
                pool.state = "recovering" if pool.spec.slots > 1 else "ready"
        elif pool.state == "recovering":
            pool.warm_slots *= 2
            if pool.warm_slots >= pool.spec.slots:
                pool.state = "ready"

    async def _read(self, url: str, limit: int, key: str | None = None) -> bytes:
        headers = {"Accept-Encoding": "identity"}
        if key:
            headers["Authorization"] = "Bearer " + key
        # Build from scratch to avoid sharing client-level credentials or cookies.
        request = httpx.Request("GET", url, headers=headers)
        response = await self._client.send(
            request, stream=True, auth=None, follow_redirects=False
        )
        try:
            if response.status_code != 200:
                raise _Rejected(f"http_{response.status_code:d}")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise _Rejected("unexpected_encoding")
            if int(response.headers.get("Content-Length", "0")) > limit:
                raise _Rejected("too_large")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > limit:
                    raise _Rejected("too_large")
                body.extend(chunk)
            return bytes(body)
        finally:
            await response.aclose()

    async def _probe(self, pool: _Pool, *, metrics: bool) -> None:
        async with pool.metrics_lock if metrics else pool.health_lock:
            start = monotonic()
            if not self._current(pool) or start < pool.blocked_until:
                return
            spec, epoch = pool.spec, pool.epoch
            error = None
            try:
                async with asyncio.timeout(self._timeout):
                    if metrics:
                        raw = await self._read(spec.metrics_url, _METRICS_LIMIT)
                        ranks = await asyncio.to_thread(_workers, raw, spec)
                    else:
                        raw = await self._read(
                            spec.base_url + "/models", _MODELS_LIMIT, spec.api_key
                        )
                        data = json.loads(raw)["data"]
                        if not isinstance(data, list) or not any(
                            isinstance(row, dict) and row.get("id") == spec.upstream_model
                            for row in data
                        ):
                            raise _Rejected("missing_model")
            except _Rejected as exc:
                error = str(exc)
            except (TimeoutError, httpx.TimeoutException):
                error = "timeout"
            except (httpx.HTTPError, OSError):
                error = "transport"
            except Exception:
                # Probe bodies, parse errors and transport exceptions can all contain secrets.
                # A faulty pool must not bring down any other poller.
                error = "invalid_payload"
            if not self._current(pool) or epoch != pool.epoch:
                return
            if metrics:
                pool.metrics_ok = error is None
                pool.metrics_error = error
                if error is None:
                    pool.sample = {
                        "at": start,
                        "scrape_ms": round(1000 * (monotonic() - start), 2),
                        "ranks": ranks,
                    }
            else:
                before = (pool.state, pool.slots)
                pool.probe_at = monotonic()
                pool.probe_error = error
                if error is None:
                    self._healthy(pool)
                else:
                    self._failure(pool, active=True)
                if before != (pool.state, pool.slots):
                    self._changed()

    async def resume_error(self, id: str, *, max_age_s: float) -> str | None:
        """Confirm this gateway can reach a drained pool without making it routable."""
        pool = self._entries.get(id)
        # Draining hides capacity independently of the health/circuit state.
        # A single failed probe can leave a pool 'ready' below the trip threshold.
        if not pool or not self._current(pool) or pool.state != "ready" or pool.probe_error:
            return "pool_unhealthy"
        started = monotonic()
        if pool.probe_at is None or started - pool.probe_at > max_age_s:
            return "pool_probe_stale"
        # Don't rely on a cached success if the backend went down between polls.
        # Only confirm already healthy pools so retries cannot accelerate recovery.
        try:
            async with asyncio.timeout(max_age_s):
                await self._probe(pool, metrics=False)
        except TimeoutError:
            return "pool_probe_stale"
        if not self._current(pool) or pool.state != "ready" or pool.probe_error:
            return "pool_unhealthy"
        if pool.probe_at < started or monotonic() - started > max_age_s:
            return "pool_probe_stale"
        return None

    async def probe_once(self) -> None:
        """Run an explicit round of health and configured telemetry checks."""
        await asyncio.gather(
            *(
                self._probe(pool, metrics=metrics)
                for pool in self._entries.values()
                for metrics in (False, True)
                if not metrics or pool.spec.metrics_url
            )
        )

    def _launch(self, pool: _Pool) -> asyncio.Event:
        first_health = asyncio.Event()

        async def poll(metrics: bool):
            while self._current(pool):
                begin = monotonic()
                await self._probe(pool, metrics=metrics)
                if not metrics:
                    first_health.set()
                if self._current(pool):
                    await asyncio.sleep(max(0.01, self._interval - (monotonic() - begin)))

        for metrics in (False, True):
            if metrics and not pool.spec.metrics_url:
                continue
            task = asyncio.create_task(poll(metrics))
            self._tasks[task] = pool
            task.add_done_callback(self._tasks.pop)
            if not metrics:
                # A reload can retire a pool before its first poll has even begun.
                task.add_done_callback(lambda _: first_health.set())
        return first_health

    async def start(self) -> None:
        """Wait for initial model checks. Missing telemetry cannot delay readiness."""
        if self._closed:
            raise RuntimeError("Registry closed")
        if not self._started:
            self._started = True
            events = [self._launch(p) for p in self._entries.values()]
            await asyncio.gather(*(evt.wait() for evt in events))

    async def close(self) -> None:
        """Stop background work. The caller still owns the HTTP client."""
        if not self._closed:
            self._closed = True
            for p in self._entries.values():
                p.state = "closed"
            for task in self._tasks:
                task.cancel()
            self._changed()
        await asyncio.gather(*self._tasks, return_exceptions=True)
