"""Opt-in, versioned capacity and maintenance controls for a shared backend fleet."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .admission import AdmissionError
from .quota import RedisLease, RedisQuota, _duration, _LeaseHost, domain_id

# All commands, including status and maintenance operations, reclaim expired
# attempts first. A worker crash therefore needs no elected cleanup process.
_USAGE = """
local definitions, versions, active, costs = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local now_tuple = redis.call('TIME')
local now = now_tuple[1] * 1000 + math.floor(now_tuple[2] / 1000)
local epoch = redis.call('HGET', definitions, '@epoch')
local revision = redis.call('HGET', definitions, '@revision')
if redis.call('EXISTS', active) ~= redis.call('EXISTS', costs)
    or redis.call('EXISTS', definitions) ~= redis.call('EXISTS', versions) then
    return redis.error_reply('inconsistent fleet state')
end
local function count(kind, id)
    return tonumber(redis.call('HGET', costs, kind .. id) or '0')
end
local function free(entry)
    local id = string.match(entry, '^([^|]+)|')
    local tokens = tonumber(redis.call('HGET', costs, entry))
    if not tokens or count('n:', id) < 1 or count('t:', id) < tokens then
        error('inconsistent reservation')
    end
    redis.call('ZREM', active, entry)
    redis.call('HDEL', costs, entry)
    local n = redis.call('HINCRBY', costs, 'n:' .. id, -1)
    redis.call('HINCRBY', costs, 't:' .. id, -tokens)
    if n == 0 then redis.call('HDEL', costs, 'n:' .. id, 't:' .. id) end
end
for _, entry in ipairs(redis.call('ZRANGEBYSCORE', active, '-inf', now)) do
    free(entry)
end
"""

_CONTROL = (
    _USAGE
    + """
local op, proposed, current = ARGV[1], ARGV[2], ARGV[3]
local id, owner, expected = ARGV[4], ARGV[5], ARGV[6]
local members = cjson.decode(ARGV[7])
local policy, can_create = ARGV[9], ARGV[10]
local claim = redis.call('GET', KEYS[5])
local function compatible(a, b)
    return b and a.version == b.version and a.model == b.model
        and a.slots == b.slots and a.token_capacity == b.token_capacity
        and a.contract == b.contract and a.context_limit == b.context_limit
        and a.supports_tools == b.supports_tools
end
local function publish(member)
    redis.call('HSET', definitions, member.id, cjson.encode(member))
    redis.call('HSET', versions, member.id .. '|' .. member.version, '1')
end
if not epoch then
    if claim then return {0, 'policy_mismatch'} end
    if current ~= '' or op ~= 'start' or can_create ~= '1' then
        return {0, 'domain_uninitialized'}
    end
    if redis.call('EXISTS', definitions, active) > 0 then return {0, 'domain_incomplete'} end
    for i = 6, #KEYS do
        if redis.call('EXISTS', KEYS[i]) == 1 then return {0, 'domain_incomplete'} end
    end
    epoch, revision = proposed, proposed
    redis.call('HSET', definitions, '@epoch', epoch, '@revision', revision, '@policy', policy)
    if policy ~= '' then
        claim = policy .. '|' .. epoch
        redis.call('SET', KEYS[5], claim)
    end
    for _, member in pairs(members) do
        member.draining = false
        publish(member)
    end
end
if not revision then return {0, 'fleet_unavailable'} end
if current ~= '' and current ~= epoch then return {0, 'domain_changed'} end
if redis.call('HGET', definitions, '@policy') ~= policy or
    (claim or '') ~= (policy == '' and '' or policy .. '|' .. epoch) then
    return {0, 'policy_mismatch'}
end
if op == 'start' then
    local n = 0
    for name, member in pairs(members) do
        local raw = redis.call('HGET', definitions, name)
        if not raw or not compatible(member, cjson.decode(raw)) then
            return {0, 'fleet_mismatch'}
        end
        n = n + 1
    end
    if n + 3 ~= redis.call('HLEN', definitions) then return {0, 'fleet_mismatch'} end
elseif op ~= 'status' then
    if revision ~= expected then return {0, 'stale_revision'} end
    local raw = redis.call('HGET', definitions, id)
    if not raw then return {0, 'unknown_pool'} end
    local pool = cjson.decode(raw)
    if current ~= epoch or not compatible(pool, members[id]) then return {0, 'fleet_mismatch'} end
    if pool.draining and pool.drain_owner ~= owner then return {0, 'drain_owner_mismatch'} end
    if op == 'replace' then
        if not pool.draining or count('n:', id) ~= 0 then return {0, 'pool_not_drained'} end
        local replacement = cjson.decode(ARGV[8])
        if redis.call('HEXISTS', versions, id .. '|' .. replacement.version) == 1 then
            return {0, 'version_reused'}
        end
        replacement.draining, replacement.drain_owner = true, owner
        publish(replacement)
        revision = proposed
    elseif pool.draining ~= (op == 'drain') then
        pool.draining = op == 'drain'
        pool.drain_owner = pool.draining and owner or nil
        redis.call('HSET', definitions, id, cjson.encode(pool))
        revision = proposed
    end
    redis.call('HSET', definitions, '@revision', revision)
end
local pools = {}
local all = redis.call('HGETALL', definitions)
for i = 1, #all, 2 do
    local name = all[i]
    if string.sub(name, 1, 1) ~= '@' then
        local p = cjson.decode(all[i + 1])
        p.in_flight, p.tokens = count('n:', name), count('t:', name)
        p.compatible = (current == '' or current == epoch) and compatible(p, members[name]) or false
        pools[name] = p
    end
end
return {1, cjson.encode({epoch=epoch, revision=revision, pools=pools})}
"""
)

_TICKET = (
    _USAGE
    + """
local op, id, version, current = ARGV[1], ARGV[2], ARGV[3], ARGV[4]
local entry = id .. '|' .. ARGV[5]
local ttl, tokens = tonumber(ARGV[6]), tonumber(ARGV[7])
if op == 'reserve' or op == 'renew' then
    if not epoch or current ~= epoch then
        if op == 'renew' then return {0, 0} end
        return {2, epoch and 'domain_changed' or 'domain_uninitialized'}
    end
    if (redis.call('GET', KEYS[5]) or '') ~= ARGV[8] then
        if op == 'renew' then return {0, 0} end
        return {2, 'policy_mismatch'}
    end
end
local raw = redis.call('HGET', definitions, id)
if not raw or current ~= epoch or cjson.decode(raw).version ~= version then
    if op == 'reserve' then return {2, 'fleet_mismatch'} end
    return {0, 0}
end
local held = redis.call('ZSCORE', active, entry)
if op == 'release' or op == 'rollback' then
    if not held then return {0, 0} end
    free(entry)
    return {1, 0}
end
if op == 'reserve' then
    if held then return {1, tonumber(held) - now} end
    local pool = cjson.decode(raw)
    if pool.draining then return {2, 'pool_draining'} end
    if count('n:', id) >= pool.slots or
        (pool.token_capacity > 0 and count('t:', id) + tokens > pool.token_capacity) then
        return {2, 'pool_full'}
    end
    redis.call('HSET', costs, entry, tokens)
    redis.call('HINCRBY', costs, 'n:' .. id, 1)
    redis.call('HINCRBY', costs, 't:' .. id, tokens)
elseif not held then
    return {0, 0}
end
-- A drain blocks new attempts but must not interrupt an existing stream.
redis.call('ZADD', active, now + ttl, entry)
if redis.call('PTTL', active) < ttl then
    redis.call('PEXPIRE', active, ttl + 1)
    redis.call('PEXPIRE', costs, ttl + 1)
end
return {1, ttl}
"""
)


class FleetError(AdmissionError):
    """A controlled API error for both data-plane admission and admin operations."""

    def __init__(self, reason: str, status_code: int = 503):
        super().__init__(reason)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class Member:
    id: str
    version: str
    model: str
    slots: int
    token_capacity: int = 0
    contract: str | None = None
    context_limit: int | None = None
    supports_tools: bool | None = None

    def __post_init__(self):
        names = (
            (self.id, self.version)
            if self.contract is None
            else (self.id, self.version, self.contract)
        )
        if any(
            not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", v)
            for v in names
        ):
            raise FleetError("invalid_member", 400)
        if not isinstance(self.model, str) or not re.fullmatch(
            r"[a-zA-Z0-9_][a-zA-Z0-9_./:-]{0,127}", self.model
        ):
            raise FleetError("invalid_member", 400)
        if self.context_limit is not None and (
            type(self.context_limit) is not int or self.context_limit < 1
        ):
            raise FleetError("invalid_member", 400)
        if self.supports_tools is not None and type(self.supports_tools) is not bool:
            raise FleetError("invalid_member", 400)
        for value, low in ((self.slots, 1), (self.token_capacity, 0)):
            if type(value) is not int or not low <= value < 2**31:
                raise FleetError("invalid_member", 400)

    def definition(self) -> dict:
        # Keep "capability unspecified" distinct from explicit false in Lua.
        return {k: v for k, v in asdict(self).items() if v is not None}


_CONTROL_ERRORS = {
    "domain_uninitialized": 503,
    "domain_changed": 503,
    "domain_incomplete": 503,
    "policy_mismatch": 409,
    "pool_not_drained": 409,
    "drain_owner_mismatch": 409,
    "fleet_mismatch": 409,
    "version_reused": 409,
    "stale_revision": 412,
    "unknown_pool": 404,
}


class RedisFleet(_LeaseHost):
    """Share one Redis connection pool with quota, but issue one ticket per attempt."""

    def __init__(self, quota: RedisQuota, members: Sequence[Member]):
        super().__init__(quota.lease_s)
        if quota._policy and not quota._shared_pools:
            raise FleetError("policy_mismatch", 409)
        self._quota = quota
        self._members = {member.id: member for member in members}
        if not members or len(members) != len(self._members):
            raise FleetError("invalid_member", 400)
        self._manifest = json.dumps({k: m.definition() for k, m in self._members.items()})
        root = f"{quota.namespace}:fleet"
        self._keys = (
            f"{root}:members",
            f"{root}:versions",
            f"{root}:active",
            f"{root}:costs",
            quota._policy_key,
        )
        self._epoch = ""

    async def _eval(self, script, *args, deadline=math.inf, checks=()):
        if self._closed:
            raise FleetError("fleet_unavailable")
        try:
            code, result = await self._quota._eval(
                script, self._keys + checks, *args, deadline=deadline
            )
            return code, result.decode() if isinstance(result, bytes) else result
        except (AdmissionError, UnicodeError):
            raise FleetError("fleet_unavailable") from None

    async def _control(
        self, op, pool_id="", owner="", if_match="", replacement=None, *, initialize=False
    ):
        if op == "start" and self._quota.policy_error == "policy_mismatch":
            raise FleetError("policy_mismatch", 409)
        if self._quota.policy_error == "domain_changed":
            raise FleetError("domain_changed")
        if op not in {"start", "status"}:
            if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", owner):
                raise FleetError("invalid_owner", 400)
            if not if_match or not isinstance(if_match, str):
                raise FleetError("revision_required", 428)
            if if_match.startswith('"') and if_match.endswith('"'):
                if_match = if_match[1:-1]
        proposed = uuid.uuid4().hex
        create, checks = self._quota._registration(initialize) if op == "start" else (0, ())
        code, result = await self._eval(
            _CONTROL,
            op,
            proposed,
            self._epoch,
            pool_id,
            owner,
            if_match,
            self._manifest,
            json.dumps(replacement.definition()) if replacement else "",
            self._quota._policy,
            create,
            checks=checks,
        )
        if code == 0 and result in _CONTROL_ERRORS:
            if result == "policy_mismatch" or result.startswith("domain_"):
                self._quota.policy_error = result
            raise FleetError(result, _CONTROL_ERRORS[result])
        if code != 1:
            raise FleetError("fleet_unavailable")
        try:
            state = json.loads(result)
            epoch = state.pop("epoch")
            if not isinstance(epoch, str) or not epoch:
                raise ValueError("empty epoch")
            state["domain_id"] = domain_id(epoch)
            if initialize:
                state["created"] = epoch == proposed
            for pool in state["pools"].values():
                for key in ("drain_owner", "contract", "context_limit", "supports_tools"):
                    pool.setdefault(key, None)
        except (AttributeError, KeyError, ValueError, TypeError):
            raise FleetError("fleet_unavailable") from None
        if op == "start":
            self._epoch = epoch
            if self._quota._policy:
                self._quota._claim = f"{self._quota._policy}|{epoch}"
        self._quota.policy_error = None
        return state

    async def start(self, *, initialize: bool = False) -> dict:
        """Initialize once or verify the entire existing manifest, never overwrite it."""
        return await self._control("start", initialize=initialize)

    async def status(self) -> dict:
        return await self._control("status")

    async def change(self, pool_id: str, draining: bool, *, owner: str, if_match: str) -> dict:
        if type(draining) is not bool or not isinstance(pool_id, str):
            raise FleetError("invalid_member", 400)
        return await self._control("drain" if draining else "resume", pool_id, owner, if_match)

    async def replace(self, member: Member, *, owner: str, if_match: str) -> dict:
        return await self._control("replace", member.id, owner, if_match, member)

    async def _call(self, keys, op, request_id, ttl=0, tokens=-1, *, deadline=math.inf):
        code, result = await self._eval(
            _TICKET, op, *keys, request_id, ttl, tokens, self._quota._claim, deadline=deadline
        )
        if code == 2 and result in {
            "domain_uninitialized",
            "domain_changed",
            "fleet_mismatch",
            "pool_draining",
            "pool_full",
            "policy_mismatch",
        }:
            raise FleetError(result, 429 if result == "pool_full" else 503)
        if code not in (0, 1) or type(result) is not int:
            raise FleetError("fleet_unavailable")
        return code == 1, result

    async def reserve(
        self, pool_id: str, tokens: int, *, lifetime_s: float | None = None
    ) -> RedisLease:
        if self._quota.policy_error in {
            "domain_uninitialized",
            "domain_changed",
            "domain_incomplete",
        }:
            raise FleetError(self._quota.policy_error)
        if not self._epoch or pool_id not in self._members:
            raise FleetError("fleet_mismatch")
        if type(tokens) is not int or not 0 < tokens < 2**31:
            raise FleetError("invalid_member", 400)
        keys = (pool_id, self._members[pool_id].version, self._epoch)
        request_id = uuid.uuid4().hex
        started = time.monotonic()
        lifetime = math.inf if lifetime_s is None else _duration(lifetime_s)
        ttl = math.ceil(min(self.lease_s, lifetime) * 1_000)
        ok, granted = await self._call(keys, "reserve", request_id, ttl, tokens)
        until = started + lifetime
        deadline = min(until, started + granted / 1_000)
        if not ok or self._closed or time.monotonic() >= deadline:
            raise FleetError("fleet_unavailable")
        lease = RedisLease(self, keys, request_id, deadline, until)
        self._leases.add(lease)
        return lease
