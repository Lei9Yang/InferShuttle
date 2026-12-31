"""Propagate fleet capacity changes to one gateway. Redis still checks every dispatch."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from time import monotonic

from .fleet import FleetError, Member, RedisFleet


def member(spec):
    return Member(
        spec.id,
        spec.version,
        spec.model,
        spec.slots,
        spec.token_capacity,
        contract=spec.contract,
        context_limit=spec.context_limit,
        supports_tools=spec.supports_tools,
    )


class Coordination:
    """The cached view only short-circuits requests. It can never authorize them."""

    def __init__(self, quota, config, notify):
        quota.configure(config)
        self.store = RedisFleet(quota, [member(p) for p in config.pools])
        self._notify = notify
        self._interval = min(config.server.probe_interval_s, 1)
        self._lock = asyncio.Lock()
        self._task = None
        self._configured = False
        self._state = None
        self._error = "fleet_starting"
        self._updated = None

    def blocked(self, pool):
        if self._error:
            return self._error
        state = self._state["pools"].get(pool)
        if not state or not state["compatible"]:
            return "fleet_mismatch"
        return "pool_draining" if state["draining"] else None

    def snapshot(self):
        return {
            "domain_id": self._state["domain_id"] if self._state else None,
            "revision": self._state["revision"] if self._state else None,
            "error": self._error,
            "age_s": monotonic() - self._updated if self._updated else None,
        }

    async def operate(self, action="status", pool=None, *, owner=None, revision=None, new=None):
        async with self._lock:
            try:
                if not self._configured:
                    self._state = await self.store.start()
                    self._configured = True
                opts = {"owner": owner, "if_match": revision}
                if action == "replace":
                    result = await self.store.replace(new, **opts)
                elif action in ("drain", "resume"):
                    result = await self.store.change(pool, action == "drain", **opts)
                elif action == "status":
                    result = await self.store.status()
                else:
                    raise FleetError("invalid_operation", 400)
            except FleetError as exc:
                if (
                    not self._configured
                    or exc.status_code >= 500
                    or exc.reason == "policy_mismatch"
                ):
                    self._error = exc.reason
                    self._notify()
                raise
            self._state = result
            self._error = None
            self._updated = monotonic()
            self._notify()
            return result

    async def start(self):
        with suppress(FleetError):
            await self.operate()
        self._task = asyncio.create_task(self._poll(), name="fleet-status")

    async def _poll(self):
        while True:
            await asyncio.sleep(self._interval)
            with suppress(FleetError):
                await self.operate()

    async def close(self):
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        await self.store.close()
