"""Bounded admission for one gateway event loop.

All accounting changes are synchronous. Only a queued caller awaits anything.
The dispatcher owns no tasks or locks, so even cancellation during handoff can
undo a grant before application code receives the lease.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

_WINDOW = 60.0
_BYPASS_LIMIT = 8


def _positive(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _timeout(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Queue timeout must be finite and nonnegative")
    return float(value)


class AdmissionError(Exception):
    """Safe to map into an API response without including request metadata."""

    def __init__(self, reason: str, retry_after: float = 1):
        super().__init__(reason)
        self.status_code = 503 if reason in {"closed", "no_capacity"} else 429
        self.reason = reason
        self.retry_after = max(1, math.ceil(retry_after))


@dataclass(eq=False, slots=True)
class _Pool:
    slots: int = 0
    token_limit: int = 0
    active: int = 0
    tokens: int = 0
    grants: int = 0

    def fits(self, tokens: int) -> bool:
        return self.active < self.slots and (
            not self.token_limit or self.tokens + tokens <= self.token_limit
        )


@dataclass(eq=False, slots=True)
class _Charge:
    expires: float
    tokens: int


@dataclass(eq=False, slots=True)
class _Tenant:
    active: int = 0
    last_grant: int = 0
    window_tokens: int = 0
    charges: OrderedDict[_Charge, None] = field(default_factory=OrderedDict)

    def expire(self, now: float) -> None:
        while self.charges and next(iter(self.charges)).expires <= now:
            charge, _ = self.charges.popitem(last=False)
            self.window_tokens -= charge.tokens

    def rate_error(self, rpm: int, tpm: int, tokens: int, now: float) -> AdmissionError | None:
        self.expire(now)
        if tpm and tokens > tpm:
            return AdmissionError("tpm_limit", _WINDOW)
        # Account for a lowered limit and for actual usage above the reservation.
        requests_to_expire = len(self.charges) + 1 - rpm if rpm else 0
        tokens_to_expire = self.window_tokens + tokens - tpm if tpm else 0
        if requests_to_expire > 0 or tokens_to_expire > 0:
            reason = "rpm_limit" if requests_to_expire > 0 else "tpm_limit"
            for charge in self.charges:
                requests_to_expire -= 1
                tokens_to_expire -= charge.tokens
                if requests_to_expire <= 0 and tokens_to_expire <= 0:
                    return AdmissionError(reason, charge.expires - now)
        return None


@dataclass(eq=False, slots=True)
class _Request:
    pool: _Pool
    tenant: _Tenant
    tokens: int
    priority: int
    max_concurrency: int
    rpm: int
    tpm: int
    start: float
    deadline: float
    grants: int

    def error(self, now: float) -> AdmissionError | None:
        if not self.pool.slots:
            return AdmissionError("no_capacity")
        if self.pool.token_limit and self.tokens > self.pool.token_limit:
            return AdmissionError("token_budget")
        return self.tenant.rate_error(self.rpm, self.tpm, self.tokens, now)

    def capped(self) -> bool:
        return 0 < self.max_concurrency <= self.tenant.active

    def aged(self, now: float) -> bool:
        return (
            now - self.start >= (self.deadline - self.start) / 2
            or self.pool.grants - self.grants >= _BYPASS_LIMIT
        )


class Lease:
    """Release in a finally block or use 'async with await gate.acquire(...)'."""

    def __init__(self, owner: Admission, req: _Request, now: float):
        self.wait_s = max(0.0, now - req.start)
        self.wait_ms = self.wait_s * 1000
        self._owner = owner
        self._request = req
        self._released = False
        self._charge = None
        if req.rpm or req.tpm:
            self._charge = _Charge(now + _WINDOW, req.tokens)
            req.tenant.charges[self._charge] = None
            req.tenant.window_tokens += req.tokens

    async def __aenter__(self) -> Lease:
        return self

    async def __aexit__(self, *_) -> None:
        self.release()

    def release(self, actual_tokens: int | None = None) -> bool:
        """Settle once. Missing or malformed upstream usage retains the estimate."""
        return self._settle(actual_tokens, rollback=False)

    def rollback(self) -> bool:
        """Return concurrency and both rate charges before any upstream attempt."""
        return self._settle(None, rollback=True)

    def _settle(self, actual_tokens: int | None, *, rollback: bool) -> bool:
        if self._released:
            return False
        self._released = True
        req = self._request
        req.pool.active -= 1
        req.pool.tokens -= req.tokens
        req.tenant.active -= 1
        charge = self._charge
        if charge is not None and charge in req.tenant.charges:
            if rollback:
                del req.tenant.charges[charge]
                req.tenant.window_tokens -= charge.tokens
            elif type(actual_tokens) is int and actual_tokens >= 0:
                req.tenant.window_tokens += actual_tokens - charge.tokens
                charge.tokens = actual_tokens
        self._owner._dispatch(self._owner._clock())
        return True


class Admission:
    """Per-model capacity, a global bounded queue and tenant-wide quotas.

    All methods must be called from the same event loop. Capacity is the
    healthy total including busy slots. Zero tokens means no token limit.
    """

    def __init__(
        self,
        max_queue: int,
        queue_timeout_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        _positive(max_queue, "max_queue")
        self.max_queue = max_queue
        self.queue_timeout_s = _timeout(queue_timeout_s)
        self._clock = clock
        self._next_sweep = clock() + _WINDOW
        self._pools: dict[str, _Pool] = {}
        self._tenants: dict[str, _Tenant] = {}
        self._queue: dict[_Request, asyncio.Future[Lease]] = {}
        self._rejected: Counter[str] = Counter()
        self._sequence = 0
        self._closed = False

    def set_capacity(self, model: str, slots: int, tokens: int = 0) -> None:
        _positive(slots, "slots")
        _positive(tokens, "tokens")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        pool = self._pools.setdefault(model, _Pool())
        if (pool.slots, pool.token_limit) != (slots, tokens):
            pool.slots, pool.token_limit = slots, tokens
            self._dispatch(self._clock())

    def _sweep(self, now: float) -> None:
        if now < self._next_sweep:
            return
        self._next_sweep = now + _WINDOW
        waiting = {r.tenant for r in self._queue}
        for name, tenant in tuple(self._tenants.items()):
            tenant.expire(now)
            if not tenant.active and not tenant.charges and tenant not in waiting:
                del self._tenants[name]

    def _reject(self, error: AdmissionError) -> AdmissionError:
        self._rejected[error.reason] += 1
        return error

    def _grant(self, req: _Request, now: float) -> Lease:
        self._sequence += 1
        req.tenant.last_grant = self._sequence
        req.tenant.active += 1
        req.pool.grants += 1
        req.pool.active += 1
        req.pool.tokens += req.tokens
        return Lease(self, req, now)

    def _dispatch(self, now: float) -> set[_Pool]:
        """Grant eligible requests. Return pools draining for an aged token reservation."""
        while self._queue:
            best: dict[_Pool, tuple[tuple[int, int], _Request]] = {}
            draining: set[_Pool] = set()
            remove = []
            selected = None
            for req, future in self._queue.items():
                if future.done():
                    remove.append(req)
                    continue
                error = AdmissionError("queue_timeout") if now >= req.deadline else req.error(now)
                if error:
                    remove.append(req)
                    future.set_exception(self._reject(error))
                    continue
                pool = req.pool
                if pool in draining or req.capped() or pool.active >= pool.slots:
                    continue
                if req.aged(now):
                    # Insertion order gives aged work FIFO precedence. Stop on
                    # the first fit, avoiding repeated scans of a large backlog.
                    if pool.fits(req.tokens):
                        selected = req
                        break
                    best.pop(pool, None)
                    draining.add(pool)
                elif pool.fits(req.tokens):
                    key = (-req.priority, req.tenant.last_grant)
                    if pool not in best or key < best[pool][0]:
                        best[pool] = (key, req)
            for req in remove:
                del self._queue[req]
            if selected is None:
                if not best:
                    return draining
                _, selected = min(best.values(), key=lambda pair: pair[0])
            self._queue.pop(selected).set_result(self._grant(selected, now))
            now = self._clock()
        return set()

    async def acquire(
        self,
        model: str,
        tenant: str,
        tokens: int,
        *,
        priority: int = 0,
        max_concurrency: int = 0,
        rpm: int = 0,
        tpm: int = 0,
        timeout_s: float | None = None,
    ) -> Lease:
        """Wait only for temporary saturation. Invalid or over-quota work fails fast."""
        _positive(tokens, "tokens", 1)
        _positive(max_concurrency, "max_concurrency")
        _positive(rpm, "rpm")
        _positive(tpm, "tpm")
        if type(priority) is not int or not isinstance(tenant, str) or not tenant:
            raise ValueError("Expected integer priority and non-empty tenant")
        timeout = self.queue_timeout_s
        if timeout_s is not None:
            timeout = min(timeout, _timeout(timeout_s))
        if self._closed:
            raise self._reject(AdmissionError("closed"))
        pool = self._pools.get(model)
        if pool is None or not pool.slots:
            raise self._reject(AdmissionError("no_capacity"))
        now = self._clock()
        self._sweep(now)
        # Capacity changes and releases already dispatch waiters. A new arrival
        # cannot wake a saturated pool. Sweep a full queue for expired waiters.
        if self._queue and (pool.fits(tokens) or len(self._queue) >= self.max_queue):
            draining = self._dispatch(now)
            now = self._clock()
        else:
            draining = set()
        account = self._tenants.setdefault(tenant, _Tenant())
        req = _Request(
            pool,
            account,
            tokens,
            priority,
            max_concurrency,
            rpm,
            tpm,
            now,
            now + timeout,
            pool.grants,
        )
        if error := req.error(now):
            raise self._reject(error)
        if not req.capped() and pool.fits(tokens) and pool not in draining:
            return self._grant(req, now)
        if not timeout or len(self._queue) >= self.max_queue:
            reason = "concurrency_limit" if req.capped() else "queue_full"
            raise self._reject(AdmissionError(reason))
        future = asyncio.get_running_loop().create_future()
        self._queue[req] = future
        try:
            async with asyncio.timeout(timeout):
                return await future
        except (TimeoutError, asyncio.CancelledError) as exc:
            # A release can grant this lease just before the caller is cancelled.
            # Such work never ran, so even its RPM and TPM must be returned.
            self._queue.pop(req, None)
            if future.done() and not future.cancelled() and future.exception() is None:
                future.result().rollback()
            else:
                self._dispatch(self._clock())
            if isinstance(exc, TimeoutError):
                raise self._reject(AdmissionError("queue_timeout")) from None
            raise

    async def close(self) -> None:
        """Stop admission and wake waiters. Existing owners finish their own work."""
        self._closed = True
        for future in self._queue.values():
            if not future.done():
                future.set_exception(self._reject(AdmissionError("closed")))
        self._queue.clear()

    def snapshot(self) -> dict:
        """Aggregate only by configured model and fixed rejection code."""
        queued = Counter(r.pool for r in self._queue)
        return {
            "closed": self._closed,
            "active": sum(p.active for p in self._pools.values()),
            "tokens": sum(p.tokens for p in self._pools.values()),
            "queued": len(self._queue),
            "models": {
                name: {
                    "slots": p.slots,
                    "token_limit": p.token_limit,
                    "active": p.active,
                    "tokens": p.tokens,
                    "queued": queued[p],
                }
                for name, p in self._pools.items()
            },
            "rejected": dict(self._rejected),
        }
