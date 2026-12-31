"""Optional, single-Redis tenant quotas shared by independent gateway processes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .admission import AdmissionError

if TYPE_CHECKING:
    from .config import Config

_WINDOW_MS = 60_000
_LIMITS = {2: "concurrency_limit", 3: "rpm_limit", 4: "tpm_limit"}
_TERMINAL = {"policy_mismatch", "domain_changed"}


def domain_id(epoch: str) -> str:
    return hashlib.sha256(epoch.encode()).hexdigest()[:24]


def policy_digest(config: Config) -> str:
    """Fingerprint the effective model and tenant policy, never deployment secrets."""
    models = {}
    for alias, model in config.models.items():
        tokenizer = None
        if model.tokenizer_file:
            try:
                with model.tokenizer_file.open("rb") as stream:
                    tokenizer = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError:
                raise ValueError("Cannot fingerprint the configured tokenizer") from None
        models[alias] = {
            "contract": model.contract,
            "max_model_len": model.max_model_len,
            "max_output_tokens": model.max_output_tokens,
            "default_output_tokens": model.default_output_tokens,
            "max_num_seqs": model.max_num_seqs,
            "tokenizer": tokenizer,
        }
    tenants = {
        t.id: {
            "models": sorted(set(t.models)),
            "max_concurrency": t.max_concurrency,
            "rpm": t.rpm,
            "tpm": t.tpm,
            "priority": t.priority,
        }
        for t in config.tenants
    }
    policy = {"shared_pools": config.server.shared_pools, "models": models, "tenants": tenants}
    canonical = json.dumps(policy, sort_keys=True, separators=(",", ":"))
    return "v1:" + hashlib.sha256(canonical.encode()).hexdigest()


# Standalone quota mode owns the same policy key as a fleet. A fleet creates
# its policy atomically alongside the manifest instead, never in a second call.
_REGISTER = """
local digest, previous, proposed, can_create = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
if redis.call('EXISTS', KEYS[2], KEYS[3], KEYS[4], KEYS[5]) > 0 then
    return {0, 'policy_mismatch'}
end
local claim = redis.call('GET', KEYS[1])
if not claim then
    if previous ~= '' or can_create ~= '1' then return {0, 'domain_uninitialized'} end
    for i = 6, #KEYS do
        if redis.call('EXISTS', KEYS[i]) == 1 then return {0, 'domain_incomplete'} end
    end
    claim = digest .. '|' .. proposed
    redis.call('SET', KEYS[1], claim)
end
if string.sub(claim, 1, #digest + 1) ~= digest .. '|' then return {0, 'policy_mismatch'} end
if previous ~= '' and previous ~= claim then return {0, 'domain_changed'} end
return {1, claim}
"""

# The first three keys belong to a tenant. The active and rolling-window expiries
# must be independent: finishing a request does not refund its RPM charge.
_SCRIPT = """
local active, window, costs = KEYS[1], KEYS[2], KEYS[3]
local op, id = ARGV[1], ARGV[2]
local ttl, tokens = tonumber(ARGV[3]), tonumber(ARGV[4])
local slots, rpm, tpm = tonumber(ARGV[5]), tonumber(ARGV[6]), tonumber(ARGV[7])
local span = tonumber(ARGV[8])
local claim = redis.call('GET', KEYS[4]) or ''
if claim ~= ARGV[9] then
    if op ~= 'acquire' then return {0, 0} end
    if claim == '' then return {6, 0} end
    if ARGV[9] ~= '' and string.sub(claim, 1, -33) == string.sub(ARGV[9], 1, -33) then
        return {7, 0}
    end
    return {5, 0}
end
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)

redis.call('ZREMRANGEBYSCORE', active, '-inf', now)
local function hold()
    redis.call('ZADD', active, now + ttl, id)
    if redis.call('PTTL', active) < ttl then
        redis.call('PEXPIRE', active, ttl + 1)
    end
    return {1, ttl}
end

-- A short slot may expire before an undispatched request is rolled back.
-- Only a pending charge is refundable. Legacy and settled rows use plain IDs.
-- Both generations expire rows by their exact member and numeric cost.
local pending = 'pending:' .. id
if op == 'release' or op == 'rollback' then
    local live = redis.call('ZREM', active, id)
    local expiry = redis.call('ZSCORE', window, pending)
    if not expiry then return {live, 0} end
    local original = tonumber(redis.call('HGET', costs, pending))
    if op == 'rollback' then
        redis.call('HINCRBY', costs, 'total', -original)
        redis.call('HDEL', costs, pending)
        redis.call('ZREM', window, pending)
        if redis.call('ZCARD', window) == 0 then redis.call('DEL', costs) end
        return {1, 0}
    end
    -- A late release closes refund eligibility but retains the original budget.
    local charge = original
    if live == 1 and tokens >= 0 and tonumber(expiry) > now then
        charge = tokens
        redis.call('HINCRBY', costs, 'total', charge - original)
    end
    -- Add before removing so a one-row window keeps its TTL.
    redis.call('ZADD', window, expiry, id)
    redis.call('HSET', costs, id, charge)
    redis.call('ZREM', window, pending)
    redis.call('HDEL', costs, pending)
    return {live, 0}
end

local held = redis.call('ZSCORE', active, id)
if op == 'renew' then
    if not held then return {0, 0} end
    return hold()
end
if held then return {1, tonumber(held) - now} end
if redis.call('ZSCORE', window, id) or redis.call('ZSCORE', window, pending) then
    return {0, 0}
end
if redis.call('EXISTS', window) ~= redis.call('EXISTS', costs) then
    return redis.error_reply('inconsistent quota records')
end

if slots > 0 and redis.call('ZCARD', active) >= slots then
    local first = redis.call('ZRANGE', active, 0, 0, 'WITHSCORES')
    return {2, tonumber(first[2]) - now}
end
local expired = redis.call('ZRANGEBYSCORE', window, '-inf', now)
for _, old in ipairs(expired) do
    local charge = tonumber(redis.call('HGET', costs, old))
    redis.call('HINCRBY', costs, 'total', -charge)
    redis.call('HDEL', costs, old)
end
redis.call('ZREMRANGEBYSCORE', window, '-inf', now)

local used = tonumber(redis.call('HGET', costs, 'total') or '0')
local too_many = rpm > 0 and redis.call('ZCARD', window) >= rpm
local too_large = tpm > 0 and used + tokens > tpm
if too_many or too_large then
    local first = redis.call('ZRANGE', window, 0, 0, 'WITHSCORES')
    local next_expiry = first[2] and tonumber(first[2]) - now or span
    return {too_many and 3 or 4, next_expiry}
end

redis.call('ZADD', window, now + span, pending)
redis.call('HSET', costs, pending, tokens)
redis.call('HINCRBY', costs, 'total', tokens)
redis.call('PEXPIRE', window, span + 1)
redis.call('PEXPIRE', costs, span + 1)
return hold()
"""


class QuotaError(AdmissionError):
    def __init__(self, reason: str = "quota_unavailable"):
        super().__init__(reason)
        self.status_code = 503


def _duration(seconds: float) -> float:
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a finite, positive duration")
    return float(seconds)


class _LeaseHost:
    """Each kind of lease has independent accounting and shutdown."""

    def __init__(self, lease_s: float):
        self.lease_s = _duration(lease_s)
        self._closed = False
        self._lost = 0
        self._leases: set[RedisLease] = set()

    async def _call(self, keys, op, request_id, ttl=0, tokens=-1, *, deadline=math.inf):
        raise NotImplementedError

    async def close(self) -> None:
        """Stop heartbeats. Redis will reclaim outstanding reservations by TTL."""
        self._closed = True
        pending = tuple(self._leases)
        for lease in pending:
            lease._lost.set()
            lease._heartbeat.cancel()
        await asyncio.gather(*(lease._heartbeat for lease in pending), return_exceptions=True)
        self._leases.clear()


class RedisQuota(_LeaseHost):
    """Create explicitly, after local admission. No client is created at import time."""

    def __init__(
        self,
        client: Any,
        *,
        namespace: str = "infershuttle",
        lease_s: float = 30.0,
        timeout_s: float = 1.0,
    ):
        if not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,96}", namespace):
            raise ValueError("Invalid quota namespace")
        self.namespace = namespace
        super().__init__(lease_s)
        self.timeout_s = _duration(timeout_s)
        self._client = client
        self._owned = False
        self._available: bool | None = None
        self._failures = 0
        self._rejected: Counter[str] = Counter()
        self._policy_key = f"{namespace}:policy"
        self._policy = ""
        self._claim = ""
        self._limits: dict[str, tuple[int, int, int]] = {}
        self._shared_pools = False
        self._auto = True
        self.policy_error: str | None = None
        self._watcher: asyncio.Task | None = None

    def configure(self, config: Config) -> None:
        """Pin the policy before registering either a quota-only or a fleet gateway."""
        digest = policy_digest(config)
        if self._policy:
            if digest != self._policy:
                raise ValueError("Cannot change an existing quota policy in place")
            return
        self._policy = digest
        self._limits = {t.id: (t.max_concurrency, t.rpm, t.tpm) for t in config.tenants}
        self._shared_pools = config.server.shared_pools
        self._auto = config.server.redis_registration == "auto"
        if not self._claim:
            self.policy_error = "policy_starting"

    @staticmethod
    def _account_keys(namespace: str, tenant: str) -> tuple[str, str, str]:
        tenant_id = hashlib.sha256(tenant.encode()).hexdigest()
        root = f"{namespace}:quota:{{{tenant_id}}}"
        return f"{root}:active", f"{root}:window", f"{root}:costs"

    def _registration(self, initialize: bool) -> tuple[int, tuple[str, ...]]:
        """Never recreate missing state from a gateway that already joined a domain."""
        if not (self._auto or initialize) or self._claim or self.policy_error in _TERMINAL:
            return 0, ()
        # Check for residual charges atomically on first registration only.
        return 1, tuple(
            key for t in self._limits for key in self._account_keys(self.namespace, t)
        )

    async def register(self, *, initialize: bool = False) -> dict:
        """Join a quota-only domain, or explicitly bootstrap a clean one."""
        if not self._policy or self._shared_pools or self._closed:
            raise ValueError("Configure a quota-only policy before starting")
        if self.policy_error in _TERMINAL:
            raise QuotaError(self.policy_error)
        create, checks = self._registration(initialize)
        keys = (
            self._policy_key,
            f"{self.namespace}:fleet:members",
            f"{self.namespace}:fleet:versions",
            f"{self.namespace}:fleet:active",
            f"{self.namespace}:fleet:costs",
            *checks,
        )
        proposed = uuid.uuid4().hex
        code, claim = await self._eval(
            _REGISTER, keys, self._policy, self._claim, proposed, create
        )
        if isinstance(claim, bytes):
            claim = claim.decode("ascii", errors="replace")
        if code == 0 and claim in _TERMINAL | {"domain_uninitialized", "domain_incomplete"}:
            raise QuotaError(claim)
        if (
            code != 1
            or not isinstance(claim, str)
            or not re.fullmatch(self._policy + r"\|[0-9a-f]{32}", claim)
        ):
            raise QuotaError("policy_mismatch")
        self._claim = claim
        self.policy_error = None
        epoch = claim.rsplit("|", 1)[1]
        return {"domain_id": domain_id(epoch), "created": epoch == proposed}

    async def _refresh_policy(self, notify: Callable[[], None]) -> None:
        previous = self.policy_error
        try:
            await self.register()
        except QuotaError as exc:
            self.policy_error = exc.reason
        if previous != self.policy_error:
            notify()

    async def start(self, notify: Callable[[], None]) -> None:
        """Register a quota-only gateway. An outage must not make it locally usable."""
        if not self._policy or self._shared_pools or self._closed:
            raise ValueError("Configure a quota-only policy before starting")
        if self._watcher:
            return
        await self._refresh_policy(notify)

        async def watch():
            while self.policy_error not in _TERMINAL:
                await asyncio.sleep(1)
                await self._refresh_policy(notify)

        self._watcher = asyncio.create_task(watch(), name="quota-policy")

    def snapshot(self) -> dict:
        """Local signals only. Reading metrics never pings Redis."""
        return {
            "available": self._available,
            "policy_error": self.policy_error,
            "domain_id": domain_id(self._claim.rsplit("|", 1)[1]) if self._claim else None,
            "active": len(self._leases),
            "failures": self._failures,
            "lost": self._lost,
            "rejected": dict(self._rejected),
        }

    @classmethod
    def from_url(cls, url: str, **kwargs) -> RedisQuota:
        from redis.asyncio import Redis

        quota = cls(None, **kwargs)
        try:
            parts = urlsplit(url)
            if parts.scheme not in {"redis", "rediss"} or not parts.hostname:
                raise ValueError
            quota._client = Redis.from_url(
                url,
                socket_timeout=quota.timeout_s,
                socket_connect_timeout=quota.timeout_s,
            )
        except (TypeError, ValueError):
            raise ValueError("Invalid Redis quota URL") from None
        quota._owned = True
        return quota

    async def _eval(self, script, keys, *args, deadline=math.inf):
        if self._closed:
            raise QuotaError()
        try:
            async with asyncio.timeout(min(self.timeout_s, deadline - time.monotonic())):
                code, result = await self._client.eval(script, len(keys), *keys, *args)
            if type(code) is not int or not isinstance(result, (bytes, str, int)):
                raise ValueError
        except Exception:
            # Keep credentials, endpoints and Redis error text out of API errors.
            self._available = False
            self._failures += 1
            raise QuotaError() from None
        self._available = True
        return code, result

    async def _call(
        self, keys, op, request_id, ttl=0, tokens=-1, slots=0, rpm=0, tpm=0, *, deadline=math.inf
    ):
        args = (op, request_id, ttl, tokens, slots, rpm, tpm, _WINDOW_MS, self._claim)
        code, wait_ms = await self._eval(_SCRIPT, keys, *args, deadline=deadline)
        if code in (5, 6, 7):
            raise QuotaError(
                {5: "policy_mismatch", 6: "domain_uninitialized", 7: "domain_changed"}[code]
            )
        if code not in range(5) or type(wait_ms) is not int:
            raise QuotaError()
        if code in _LIMITS:
            raise AdmissionError(_LIMITS[code], wait_ms / 1_000)
        return code == 1, wait_ms

    async def acquire(
        self,
        tenant: str,
        tokens: int,
        *,
        max_concurrency: int = 0,
        rpm: int = 0,
        tpm: int = 0,
        lifetime_s: float | None = None,
    ) -> RedisLease:
        """Reserve globally without queueing. A lost reply is reclaimed by expiry."""
        if not isinstance(tenant, str) or not tenant:
            raise ValueError("Expected non-empty tenant")
        for value in (tokens, max_concurrency, rpm, tpm):
            if type(value) is not int or not 0 <= value < 2**53:
                raise ValueError("Invalid quota limit")
        if not tokens:
            raise ValueError("Expected positive tokens")
        keys = (*self._account_keys(self.namespace, tenant), self._policy_key)
        request_id = uuid.uuid4().hex
        started = time.monotonic()
        lifetime = math.inf if lifetime_s is None else _duration(lifetime_s)
        ttl = math.ceil(min(self.lease_s, lifetime) * 1_000)
        try:
            if self.policy_error:
                raise QuotaError(self.policy_error)
            if self._policy and (
                not self._claim or self._limits.get(tenant) != (max_concurrency, rpm, tpm)
            ):
                raise QuotaError("policy_mismatch")
            ok, granted_ms = await self._call(
                keys, "acquire", request_id, ttl, tokens, max_concurrency, rpm, tpm
            )
            until = started + lifetime
            deadline = min(until, started + granted_ms / 1_000)
            if not ok or self._closed or time.monotonic() >= deadline:
                if ok and not self._closed:
                    # A confirmed grant arrived too late to hand off to the caller.
                    with suppress(AdmissionError):
                        await self._call(keys, "rollback", request_id)
                raise QuotaError("quota_expired")
        except AdmissionError as error:
            self._rejected[error.reason] += 1
            raise
        lease = RedisLease(self, keys, request_id, deadline, until)
        self._leases.add(lease)
        return lease

    async def close(self) -> None:
        if self._closed:
            return
        if self._watcher:
            self._watcher.cancel()
            await asyncio.gather(self._watcher, return_exceptions=True)
        await super().close()
        if self._owned:
            await self._client.aclose()


class RedisLease:
    """A short concurrency lease with a separate rolling token reservation."""

    def __init__(self, owner: _LeaseHost, keys, request_id: str, deadline: float, until: float):
        self._owner = owner
        self._keys = keys
        self._id = request_id
        self._deadline = deadline
        self._until = until
        self._lost = asyncio.Event()
        self._stopped = False
        self._settled = False
        self._settlement: tuple[str, int] | None = None
        self._lock = asyncio.Lock()
        self._heartbeat = asyncio.create_task(self._keep_alive())

    async def wait_lost(self) -> None:
        """Race this against inference. A normal release does not signal loss."""
        await self._lost.wait()

    async def renew(self) -> bool:
        async with self._lock:
            if self._stopped or self._lost.is_set():
                return False
            now = time.monotonic()
            if now < self._deadline:
                ttl = math.ceil(min(self._owner.lease_s, self._until - now) * 1_000)
                try:
                    ok, granted = await self._owner._call(
                        self._keys, "renew", self._id, ttl, deadline=self._deadline
                    )
                except AdmissionError:
                    if time.monotonic() < self._deadline:
                        raise
                    ok = False
                if ok and time.monotonic() < self._deadline:
                    self._deadline = min(self._until, now + granted / 1_000)
                    return True
            self._lost.set()
            self._owner._lost += 1
            self._owner._leases.discard(self)
            return False

    async def _keep_alive(self) -> None:
        delay = self._owner.lease_s / 3
        while not self._stopped and not self._lost.is_set():
            await asyncio.sleep(min(delay, max(0.0, self._deadline - time.monotonic())))
            try:
                if not await self.renew():
                    return
            except AdmissionError:
                # A failed renewal does not invalidate the last confirmed lease.
                delay = min(0.5, self._owner.lease_s / 8)
            else:
                delay = self._owner.lease_s / 3

    async def release(self, actual_tokens: int | None = None) -> bool:
        """Stop renewing first. Replay is safe even if Redis lost the first reply."""
        return await self._settle("release", actual_tokens)

    async def rollback(self) -> bool:
        """Undo all charges only if no attempt could have reached an upstream."""
        return await self._settle("rollback", None)

    async def _settle(self, operation: str, actual_tokens: int | None) -> bool:
        self._stopped = True
        self._heartbeat.cancel()
        self._owner._leases.discard(self)
        async with self._lock:
            if self._settled or self._owner._closed:
                return False
            if self._settlement is None:
                usage = (
                    actual_tokens
                    if type(actual_tokens) is int and 0 <= actual_tokens < 2**53
                    else -1
                )
                self._settlement = operation, usage
            # Losing a release acknowledgement must never turn a dispatched
            # request into a refundable one, even if the first write did not run.
            if self._settlement[0] != operation:
                return False
            usage = self._settlement[1]
            ok, _ = await self._owner._call(self._keys, operation, self._id, tokens=usage)
            self._settled = True
            return ok
