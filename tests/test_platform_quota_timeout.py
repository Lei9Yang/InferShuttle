"""A pre-dispatch failure can outlive its slot but must not consume the rate window."""

import asyncio
import json
import unittest
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import patch

from infer.platform.chat import Chat
from tests.test_platform_policy import _CHAT, _REQUEST, _TEAM, GatewayFixture, _config
from tests.test_platform_quota import RedisTestCase

_TOKENS = len(json.dumps({"messages": _REQUEST["messages"]}, separators=(",", ":"))) + 4
_TEAM_ROTATED = replace(
    _TEAM, secondary_key="rotated-credential", max_concurrency=1, rpm=1, tpm=_TOKENS
)
_NEXT = {"Authorization": "Bearer " + _TEAM_ROTATED.secondary_key}


async def _wait_past_deadline(*args, **kwargs):
    try:
        await asyncio.Event().wait()
    finally:
        # Let the store's millisecond-rounded slot expire during cancellation cleanup.
        await asyncio.sleep(0.03)


class LocalTimeoutTests(GatewayFixture, unittest.IsolatedAsyncioTestCase):
    async def test_local_undispatched_deadline_also_refunds(self):
        cfg = _config(shared=False, team=_TEAM_ROTATED)
        cfg = replace(cfg, server=replace(cfg.server, request_timeout_s=0.15))
        runtime, client = await self._app(cfg)
        with patch.object(Chat, "_dispatch", _wait_past_deadline):
            failed = await client.post(_CHAT, json=_REQUEST)
        self.assertEqual(failed.status_code, 504)
        self.assertEqual(runtime.observer.recent()[0]["attempts"], [])
        self.assertEqual(runtime.admission.snapshot()["active"], 0)
        self.assertEqual(
            (await client.post(_CHAT, json=_REQUEST, headers=_NEXT)).status_code, 200
        )


class SharedTimeoutTests(GatewayFixture, RedisTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.store = self.faults.client

        async def cleanup():
            names = ("members", "versions", "active", "costs")
            await self.store.unlink(
                f"{self.namespace}:policy",
                *(f"{self.namespace}:fleet:{key}" for key in names),
                *(
                    key
                    for t in ("a", "b", _TEAM.id)
                    for key in self.left._account_keys(self.namespace, t)
                ),
            )

        self.addAsyncCleanup(cleanup)

    async def pair(self):
        cfg = _config(team=_TEAM_ROTATED)
        fast = replace(cfg, server=replace(cfg.server, request_timeout_s=0.15))
        runtime, first = await self._app(fast, self.left)
        _, second = await self._app(cfg, self.right)
        return runtime, first, second

    async def test_timeout_after_quota_before_pool_grant_refunds_across_gateways(self):
        runtime, first, second = await self.pair()
        with (
            patch.object(
                runtime.fleet.store, "reserve", side_effect=_wait_past_deadline
            ) as grant,
            patch.object(runtime.client, "stream", side_effect=AssertionError("no dispatch")),
        ):
            failed = await first.post(_CHAT, json=_REQUEST)
        grant.assert_awaited_once()
        self.assertEqual(failed.status_code, 504)
        self.assertEqual(runtime.observer.recent()[0]["attempts"], [])
        self.assertEqual(runtime.admission.snapshot()["active"], 0)
        self.assertEqual(runtime.quota.snapshot()["active"], 0)
        self.assertEqual(
            (await second.post(_CHAT, json=_REQUEST, headers=_NEXT)).status_code, 200
        )
        again = await first.post(_CHAT, json=_REQUEST)
        self.assertEqual(again.json()["error"]["code"], "rpm_limit")

    async def test_timeout_after_attempt_keeps_original_charge(self):
        @asynccontextmanager
        async def stalled(*args, **kwargs):
            await _wait_past_deadline()
            yield

        runtime, first, second = await self.pair()
        with patch.object(runtime.client, "stream", stalled):
            failed = await first.post(_CHAT, json=_REQUEST)
        self.assertEqual(failed.status_code, 504)
        self.assertEqual(len(runtime.observer.recent()[0]["attempts"]), 1)
        denied = await second.post(_CHAT, json=_REQUEST, headers=_NEXT)
        self.assertEqual(denied.json()["error"]["code"], "rpm_limit")
        costs = self.left._account_keys(self.namespace, _TEAM_ROTATED.id)[2]
        self.assertEqual(int(await self.store.hget(costs, "total")), _TOKENS)

    async def test_late_grant_is_returned_before_handoff(self):
        original = self.left._call

        async def delayed(keys, op, *args, **kwargs):
            response = await original(keys, op, *args, **kwargs)
            if op == "acquire":
                await asyncio.sleep(0.08)
            return response

        with patch.object(self.left, "_call", side_effect=delayed):
            await self.rejected(
                self.left.acquire("a", 5, rpm=1, lifetime_s=0.04), "quota_expired", 503
            )
        await (await self.right.acquire("a", 5, rpm=1, tpm=5)).release()

    async def test_expired_rollback_is_idempotent_and_isolated_from_other_requests(self):
        old = await self.left.acquire("a", 7, lifetime_s=0.05)
        await asyncio.wait_for(old.wait_lost(), 1)
        await asyncio.sleep(0.03)
        live = await self.right.acquire("a", 3, max_concurrency=1, rpm=2, tpm=10)
        other = await self.right.acquire("b", 3, max_concurrency=1, rpm=1, tpm=3)
        self.assertEqual(await self.left._call(other._keys, "rollback", old._id), (False, 0))
        self.assertTrue(await old.rollback())
        self.assertFalse(await old.rollback())
        self.assertEqual(await self.right._call(old._keys, "rollback", old._id), (False, 0))
        for tenant in ("a", "b"):
            await self.rejected(
                self.left.acquire(tenant, 1, max_concurrency=1), "concurrency_limit"
            )
            await self.rejected(self.left.acquire(tenant, 1, tpm=3), "tpm_limit")
        await live.release()
        await other.release()
        await (await self.left.acquire("a", 7, rpm=2, tpm=10)).release()

    async def test_release_cannot_be_replayed_as_refund_even_after_lost_reply(self):
        lease = await self.left.acquire("a", 9)
        self.faults.drop = "release"
        await self.rejected(lease.release(6), "quota_unavailable", 503)
        self.assertFalse(await lease.rollback())
        self.assertEqual(await self.right._call(lease._keys, "rollback", lease._id), (False, 0))
        await self.rejected(self.right.acquire("a", 1, tpm=6), "tpm_limit")
        self.assertGreater(await self.store.pttl(lease._keys[1]), 0)
        self.faults.disconnected = True
        outstanding = await self.right.acquire("b", 4)
        with patch.object(self.right, "_client", self.faults):
            await self.rejected(outstanding.release(2), "quota_unavailable", 503)
        self.assertFalse(await outstanding.rollback())
        self.assertTrue(await outstanding.release(0))
        await self.rejected(self.right.acquire("b", 1, tpm=2), "tpm_limit")

    async def test_old_domain_cannot_refund_a_restored_window(self):
        cfg = _config(shared=False, team=_TEAM_ROTATED)
        self.left.configure(cfg)
        await self.left.register()
        opts = dict(max_concurrency=1, rpm=1, tpm=_TOKENS)
        lease = await self.left.acquire(_TEAM.id, _TOKENS, **opts)
        await self.store.set(self.left._policy_key, f"{self.left._policy}|{uuid.uuid4().hex}")
        self.right.configure(cfg)
        await self.right.register()
        self.assertFalse(await lease.rollback())
        await self.rejected(self.right.acquire(_TEAM.id, 1, **opts), "concurrency_limit")
        self.assertEqual(int(await self.store.hget(lease._keys[2], "total")), _TOKENS)

    async def test_preserve_legacy_charges_during_rolling_upgrade(self):
        _, window, costs = self.left._account_keys(self.namespace, "a")
        legacy = uuid.uuid4().hex
        sec, micro = await self.store.time()
        expiry = sec * 1000 + micro // 1000 + 60_000
        await self.store.zadd(window, {legacy: expiry})
        await self.store.hset(costs, mapping={legacy: 4, "total": 4})
        await self.store.pexpire(window, 60_001)
        await self.store.pexpire(costs, 60_001)
        current = await self.left.acquire("a", 6, rpm=2, tpm=10)
        self.assertEqual(await self.right._call(current._keys, "rollback", legacy), (False, 0))
        await self.rejected(self.right.acquire("a", 1, tpm=10), "tpm_limit")
        await current.rollback()
        await self.rejected(self.right.acquire("a", 1, rpm=1), "rpm_limit")
        await (await self.right.acquire("a", 6, rpm=2, tpm=10)).release(3)
        # Both generations can expire records using the unmodified member -> cost lookup.
        members = await self.store.zrange(window, 0, -1)
        self.assertEqual(len(members), 2)
        self.assertEqual(sorted(int(n) for n in await self.store.hmget(costs, members)), [3, 4])
        await self.store.zadd(window, {legacy: 0})
        await (await self.right.acquire("a", 7, rpm=2, tpm=10)).release()
