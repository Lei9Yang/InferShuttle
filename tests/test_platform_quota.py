"""Use a dedicated loopback Redis when requested, otherwise optional fakeredis[lua]."""

import asyncio
import os
import unittest
import uuid
from unittest.mock import patch
from urllib.parse import urlsplit

from infer.platform.admission import AdmissionError
from infer.platform.quota import RedisQuota


class Faults:
    """Drop a reply after commit or disconnect before execution."""

    def __init__(self, client=None):
        self.client = client
        self.drop = None
        self.disconnected = False
        self.block = False

    async def eval(self, script, count, *args):
        if self.block:
            await asyncio.Event().wait()
        if self.disconnected:
            raise ConnectionError("private connection details")
        reply = await self.client.eval(script, count, *args)
        if self.drop == args[count]:
            self.drop = None
            raise ConnectionError("private connection details")
        return reply


class ErrorChecks(unittest.IsolatedAsyncioTestCase):
    async def rejected(self, call, reason, status=429):
        with self.assertRaises(AdmissionError) as error:
            await call
        self.assertEqual((error.exception.status_code, error.exception.reason), (status, reason))
        self.assertEqual(str(error.exception), reason)
        self.assertGreaterEqual(error.exception.retry_after, 1)


class QuotaFailureTests(ErrorChecks):
    async def test_disconnected_timed_out_and_closed_fail_closed(self):
        client = Faults()
        gate = RedisQuota(client, timeout_s=0.01)
        self.assertIsNone(gate.snapshot()["available"])
        client.disconnected = True
        await self.rejected(gate.acquire("a", 2), "quota_unavailable", 503)
        client.block = True
        await self.rejected(gate.acquire("a", 2), "quota_unavailable", 503)
        self.assertFalse(gate.snapshot()["available"])
        self.assertEqual(gate.snapshot()["failures"], 2)
        self.assertEqual(gate.snapshot()["rejected"], {"quota_unavailable": 2})
        await gate.close()
        await self.rejected(gate.acquire("a", 2), "quota_unavailable", 503)

    async def test_invalid_limits_do_not_touch_backend(self):
        with self.assertRaises(ValueError):
            RedisQuota(None, lease_s=float("inf"))
        with self.assertRaises(ValueError):
            RedisQuota(None, namespace="unsafe{group}")
        gate = RedisQuota(None)
        for value in (-1, 0, True, 1.2, 2**53):
            with self.assertRaises(ValueError):
                await gate.acquire("a", value)
        with self.assertRaises(ValueError):
            await gate.acquire("a", 1, lifetime_s=0)
        await gate.close()


class RedisTestCase(ErrorChecks):
    async def asyncSetUp(self):
        endpoint = os.getenv("INFERSHUTTLE_TEST_REDIS_URL")
        if endpoint:
            from redis.asyncio import Redis

            if urlsplit(endpoint).hostname not in {"127.0.0.1", "::1"}:
                self.fail("Use a dedicated loopback test Redis")
            left = Redis.from_url(endpoint)
            right = Redis.from_url(endpoint)
        else:
            try:
                import fakeredis
                import lupa  # noqa: F401
            except ImportError:
                self.skipTest("Set INFERSHUTTLE_TEST_REDIS_URL or install fakeredis[lua]")
            server = fakeredis.FakeServer()
            left = fakeredis.FakeAsyncRedis(server=server)
            right = fakeredis.FakeAsyncRedis(server=server)
        self.addAsyncCleanup(left.aclose)
        self.addAsyncCleanup(right.aclose)
        await asyncio.gather(left.ping(), right.ping())
        self.namespace = f"quota-test-{uuid.uuid4().hex}"
        self.faults = Faults(left)
        self.left = self.gateway(self.faults)
        self.right = self.gateway(right)

    def gateway(self, client, **kwargs):
        controller = RedisQuota(client, namespace=self.namespace, **kwargs)
        self.addAsyncCleanup(controller.close)
        return controller


class SharedQuotaTests(RedisTestCase):
    async def test_atomic_limit_across_gateways_and_tenant_isolation(self):
        gateways = [self.left, self.right]
        results = await asyncio.gather(
            *(gateways[i % 2].acquire("a", 2, max_concurrency=3) for i in range(20)),
            return_exceptions=True,
        )
        granted = [r for r in results if not isinstance(r, BaseException)]
        self.assertEqual(len(granted), 3, results)
        denied = [r for r in results if isinstance(r, AdmissionError)]
        self.assertEqual([r.reason for r in denied], ["concurrency_limit"] * 17)
        self.assertEqual(sum(g.snapshot()["active"] for g in gateways), 3)
        self.assertTrue(all(g.snapshot()["available"] for g in gateways))
        other = await self.right.acquire("b", 2, max_concurrency=1)
        self.assertTrue(await other.release())
        for lease in granted:
            self.assertTrue(await lease.release())
        await self.rejected(self.right.acquire("a", 1, rpm=3), "rpm_limit")
        self.assertEqual(self.right.snapshot()["rejected"]["rpm_limit"], 1)

    async def test_reservation_and_settlement_across_gateways(self):
        first = await self.left.acquire("a", 10, tpm=10)
        await self.rejected(self.right.acquire("a", 1, tpm=10), "tpm_limit")
        self.assertTrue(await first.release(4))
        self.assertFalse(await first.release(0))
        second = await self.right.acquire("a", 6, tpm=10)
        self.assertTrue(await second.release(9))
        await self.rejected(self.left.acquire("a", 1, tpm=13), "tpm_limit")
        self.assertTrue(await (await self.left.acquire("a", 1, tpm=14)).release())
        await self.rejected(self.left.acquire("a", 1, tpm=14), "tpm_limit")

    async def test_lost_release_reply_does_not_settle_twice(self):
        lease = await self.left.acquire("a", 10, tpm=10)
        self.faults.drop = "release"
        await self.rejected(lease.release(7), "quota_unavailable", 503)
        self.assertFalse(await lease.release(0))
        await self.rejected(self.right.acquire("a", 4, tpm=10), "tpm_limit")
        self.assertTrue(await (await self.right.acquire("a", 3, tpm=10)).release())

    async def test_rollback_only_undoes_the_undispatched_request(self):
        first = await self.left.acquire("a", 5, rpm=1, tpm=5)
        self.assertTrue(await first.rollback())
        self.assertFalse(await first.release(0))
        second = await self.right.acquire("a", 5, rpm=1, tpm=5)
        await second.release(2)
        third = await self.left.acquire("a", 3, rpm=2, tpm=5)
        self.faults.drop = "rollback"
        await self.rejected(third.rollback(), "quota_unavailable", 503)
        self.assertFalse(await third.rollback())
        await self.rejected(self.right.acquire("a", 4, rpm=2, tpm=5), "tpm_limit")
        await (await self.right.acquire("a", 3, rpm=2, tpm=5)).release()

    async def test_window_expires_independently_of_active_lease(self):
        with patch("infer.platform.quota._WINDOW_MS", 100):
            old = await self.left.acquire("a", 10, rpm=1, tpm=10)
            await self.rejected(self.right.acquire("a", 1, rpm=1), "rpm_limit")
            await asyncio.sleep(0.15)
            await self.rejected(
                self.right.acquire("a", 1, max_concurrency=1), "concurrency_limit"
            )
            new = await self.right.acquire("a", 10, rpm=1, tpm=10)
            self.assertTrue(await old.release(0))
            await self.rejected(self.left.acquire("a", 1, tpm=10), "tpm_limit")
            self.assertTrue(await new.release())

    async def test_partial_expiry_retains_younger_charges(self):
        with patch("infer.platform.quota._WINDOW_MS", 300):
            await (await self.left.acquire("a", 1)).release(0)
            await (await self.left.acquire("a", 5)).release()
            await asyncio.sleep(0.18)
            await (await self.right.acquire("a", 5)).release()
            await asyncio.sleep(0.18)
            await self.rejected(self.left.acquire("a", 6, tpm=10), "tpm_limit")
            await (await self.left.acquire("a", 5, rpm=2, tpm=10)).release()

    async def test_no_active_slot_leak_after_lost_acquire_reply(self):
        gateway = self.gateway(self.faults, lease_s=0.15)
        self.faults.drop = "acquire"
        await self.rejected(gateway.acquire("a", 5, tpm=5), "quota_unavailable", 503)
        await self.rejected(self.right.acquire("a", 1, max_concurrency=1), "concurrency_limit")
        await asyncio.sleep(0.2)
        await self.rejected(self.right.acquire("a", 1, max_concurrency=1, tpm=5), "tpm_limit")
        other = await self.right.acquire("a", 1, max_concurrency=1, tpm=6)
        await other.release()

    async def test_heartbeat_renews_until_absolute_deadline(self):
        gateway = self.gateway(self.faults, lease_s=0.15)
        lease = await gateway.acquire("a", 2, lifetime_s=0.45)
        await asyncio.sleep(0.23)
        await self.rejected(self.right.acquire("a", 1, max_concurrency=1), "concurrency_limit")
        await asyncio.wait_for(lease.wait_lost(), timeout=1)
        self.assertFalse(await lease.renew())
        self.assertEqual(gateway.snapshot()["lost"], 1)
        self.assertEqual(gateway.snapshot()["active"], 0)
        await asyncio.sleep(0.02)
        other = await self.right.acquire("a", 1, max_concurrency=1)
        self.assertFalse(await lease.release(0))
        await self.rejected(self.right.acquire("a", 1, max_concurrency=1), "concurrency_limit")
        await other.release()

    async def test_renewal_outage_expires_then_recovers(self):
        gateway = self.gateway(self.faults, lease_s=0.15, timeout_s=1)
        lease = await gateway.acquire("a", 1)
        self.assertTrue(await lease.renew())
        self.faults.block = True
        await asyncio.wait_for(lease.wait_lost(), timeout=1)
        self.assertFalse(gateway.snapshot()["available"])
        self.assertGreaterEqual(gateway.snapshot()["failures"], 1)
        self.faults.block = False
        await asyncio.sleep(0.02)
        self.assertFalse(await lease.renew())
        self.assertFalse(await lease.release(0))
        self.assertTrue(gateway.snapshot()["available"])
        replacement = await self.right.acquire("a", 1, max_concurrency=1)
        await replacement.release()

    async def test_close_cancels_heartbeat_and_signals_loss(self):
        lease = await self.left.acquire("a", 4)
        await self.left.close()
        await asyncio.wait_for(lease.wait_lost(), timeout=0.2)
        self.assertFalse(await lease.renew())
        self.assertFalse(await lease.release())
        await self.left.close()
