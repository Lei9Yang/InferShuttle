"""Admission tests use in-memory futures and a monotonic test clock, no workers."""

import asyncio
import unittest

from infer.platform.admission import Admission, AdmissionError


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = Clock()
        self.gate = Admission(max_queue=12, queue_timeout_s=10, clock=self.clock)
        self.gate.set_capacity("m", slots=1, tokens=10)

    async def rejected(self, call, reason, status=429):
        with self.assertRaises(AdmissionError) as caught:
            await call
        error = caught.exception
        self.assertEqual((error.reason, error.status_code), (reason, status))
        self.assertIs(type(error.retry_after), int)
        self.assertGreaterEqual(error.retry_after, 1)
        return error.retry_after

    async def pending(self, tenant, tokens=1, model="m", **kwargs):
        task = asyncio.create_task(self.gate.acquire(model, tenant, tokens, **kwargs))
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        return task

    def assert_idle(self):
        state = self.gate.snapshot()
        self.assertEqual((state["active"], state["tokens"], state["queued"]), (0, 0, 0))
        for pool in state["models"].values():
            self.assertEqual((pool["active"], pool["tokens"], pool["queued"]), (0, 0, 0))

    async def test_immediate_only_and_snapshot(self):
        gate = Admission(max_queue=0, queue_timeout_s=10)
        await self.rejected(gate.acquire("absent", "private", 1), "no_capacity", 503)
        gate.set_capacity("m", 1)
        lease = await gate.acquire("m", "private", 100_000)
        await self.rejected(
            gate.acquire("m", "private", 1, max_concurrency=1), "concurrency_limit"
        )
        await self.rejected(gate.acquire("m", "other", 1), "queue_full")
        state = gate.snapshot()
        self.assertNotIn("private", repr(state))
        self.assertNotIn("absent", repr(state))
        self.assertEqual(
            state["rejected"], {"no_capacity": 1, "queue_full": 1, "concurrency_limit": 1}
        )
        self.assertEqual(state["tokens"], 100_000)
        self.assertTrue(lease.release(2))
        self.assertFalse(lease.release())
        self.assertEqual(gate.snapshot()["tokens"], 0)

    async def test_queue_bound_across_models_and_deadlines(self):
        gate = self.gate = Admission(1, 10, clock=self.clock)
        gate.set_capacity("m", 1)
        gate.set_capacity("n", 1)
        a = await gate.acquire("m", "x", 1)
        b = await gate.acquire("n", "x", 1)
        queued = await self.pending("y", timeout_s=30)
        await self.rejected(gate.acquire("n", "z", 1), "queue_full")
        self.clock.now = 10
        a.release()
        await self.rejected(queued, "queue_timeout")
        # A shorter local limit must expire even if nothing changes in the pool.
        await self.rejected(gate.acquire("n", "z", 1, timeout_s=0.002), "queue_timeout")
        await self.rejected(gate.acquire("n", "z", 1, timeout_s=0), "queue_full")
        b.release()
        self.assert_idle()

    async def test_shrink_does_not_evict_active_or_lose_accounting(self):
        gate = self.gate
        gate.set_capacity("m", 2, 10)
        first = await gate.acquire("m", "x", 5)
        second = await gate.acquire("m", "y", 4)
        impossible = await self.pending("z", 8)
        pending = await self.pending("z", 3)
        gate.set_capacity("m", 1, 4)
        await self.rejected(impossible, "token_budget")
        self.assertEqual(gate.snapshot()["tokens"], 9)
        first.release()
        self.assertFalse(pending.done())
        gate.set_capacity("m", 2, 6)
        self.assertEqual(gate.snapshot()["queued"], 1)
        gate.set_capacity("m", 2, 7)
        granted = await pending
        self.assertEqual(gate.snapshot()["tokens"], 7)
        granted.release()
        second.release()
        self.assert_idle()

    async def test_discovery_loss_isolated_then_recovers(self):
        gate = self.gate
        gate.set_capacity("n", 1)
        holder = await gate.acquire("m", "x", 1)
        pending = await self.pending("y")
        gate.set_capacity("m", 0)
        await self.rejected(pending, "no_capacity", 503)
        await self.rejected(gate.acquire("m", "x", 1), "no_capacity", 503)
        async with await gate.acquire("n", "y", 1):
            self.assertEqual(gate.snapshot()["active"], 2)
        gate.set_capacity("m", 1)
        pending = await self.pending("z")
        holder.release()
        (await pending).release()
        self.assert_idle()

    async def test_priority_then_least_recently_served_then_fifo(self):
        lease = await self.gate.acquire("m", "a", 1)
        a_first = await self.pending("a")
        a_second = await self.pending("a")
        b = await self.pending("b")
        urgent = await self.pending("a", priority=1)
        for task in [urgent, b, a_first, a_second]:
            lease.release()
            await asyncio.sleep(0)
            self.assertTrue(task.done())
            lease = await task
        lease.release()
        self.assert_idle()

    async def test_age_precedes_priority_and_reports_actual_queue_wait(self):
        lease = await self.gate.acquire("m", "a", 1)
        old = await self.pending("low", priority=-20)
        self.clock.now = 5
        new = await self.pending("high", priority=20)
        lease.release()
        await asyncio.sleep(0)
        self.assertTrue(old.done())
        resumed = await old
        self.assertEqual((resumed.wait_s, resumed.wait_ms), (5, 5_000))
        resumed.release()
        (await new).release()
        self.assert_idle()

    async def test_large_request_cannot_be_bypassed_forever(self):
        gate = self.gate
        gate.set_capacity("m", 2, 10)
        holder = await gate.acquire("m", "x", 6)
        large = await self.pending("bulk", 10)
        for _ in range(8):
            (await gate.acquire("m", "small", 4, priority=2)).release()
        small = await self.pending("small", 4, priority=2)
        holder.release()
        await asyncio.sleep(0)
        self.assertTrue(large.done())
        self.assertFalse(small.done())
        (await large).release()
        (await small).release()
        self.assert_idle()

    async def test_tenant_concurrency_crosses_models_without_blocking_others(self):
        gate = self.gate
        gate.set_capacity("n", 1)
        held = await gate.acquire("m", "a", 1, max_concurrency=1)
        waiting = await self.pending("a", model="n", max_concurrency=1, priority=100)
        async with await gate.acquire("n", "b", 1, max_concurrency=1):
            held.release()
            self.assertEqual(gate.snapshot()["queued"], 1)
        (await waiting).release()
        self.assert_idle()

    async def test_rolling_limits_refunds_overage_and_retry_after(self):
        gate = self.gate
        gate.set_capacity("n", 1)
        lease = await gate.acquire("m", "x", 10, rpm=2, tpm=10)
        await self.rejected(gate.acquire("n", "x", 1, rpm=2, tpm=10), "tpm_limit")
        lease.release(4)
        self.clock.now = 15
        (await gate.acquire("n", "x", 6, rpm=2, tpm=10)).release(9)
        self.clock.now = 30.2
        retry = await self.rejected(gate.acquire("m", "x", 2, rpm=2, tpm=10), "rpm_limit")
        self.assertEqual(retry, 45)  # Both limits must fit the next request.
        self.clock.now = 60
        retry = await self.rejected(gate.acquire("m", "x", 2, rpm=2, tpm=10), "tpm_limit")
        self.assertEqual(retry, 15)
        self.clock.now = 75
        (await gate.acquire("m", "x", 10, rpm=2, tpm=10)).release()
        self.assert_idle()

    async def test_late_usage_cannot_borrow_from_next_window(self):
        gate = self.gate
        gate.set_capacity("m", 2)
        old = await gate.acquire("m", "x", 10, tpm=10)
        self.clock.now = 60
        new = await gate.acquire("m", "x", 10, tpm=10)
        old.release(0)
        await self.rejected(gate.acquire("m", "x", 1, tpm=10), "tpm_limit")
        new.release(-1)
        await self.rejected(gate.acquire("m", "x", 1, tpm=10), "tpm_limit")
        self.clock.now = 120
        await self.rejected(gate.acquire("m", "x", 11, tpm=10), "tpm_limit")
        self.assert_idle()

    async def test_recheck_rpm_at_dequeue(self):
        holder = await self.gate.acquire("m", "a", 1)
        first = await self.pending("x", rpm=1)
        second = await self.pending("x", rpm=1)
        holder.release()
        (await first).release(0)
        await self.rejected(second, "rpm_limit")
        self.assert_idle()

    async def test_rollback_is_once_only_across_both_settlement_paths(self):
        limits = dict(max_concurrency=1, rpm=1, tpm=10)
        lease = await self.gate.acquire("m", "a", 10, **limits)
        self.assertTrue(lease.rollback())
        self.assertFalse(lease.rollback())
        self.assertFalse(lease.release(10))
        next_request = await self.gate.acquire("m", "a", 10, **limits)
        self.assertTrue(next_request.release(0))
        self.assertFalse(next_request.rollback())
        await self.rejected(self.gate.acquire("m", "a", 1, **limits), "rpm_limit")
        self.assert_idle()

    async def test_rollback_after_window_expiry_keeps_younger_charges(self):
        self.gate.set_capacity("m", 2)
        old = await self.gate.acquire("m", "a", 10, tpm=10)
        self.clock.now = 60
        current = await self.gate.acquire("m", "a", 10, tpm=10)
        self.assertTrue(old.rollback())
        await self.rejected(self.gate.acquire("m", "a", 1, tpm=10), "tpm_limit")
        current.release()
        self.assert_idle()

    async def test_cancel_queued_or_granted_before_handoff_refunds_quota(self):
        for after_grant in (False, True):
            held = await self.gate.acquire("m", "holder", 1)
            tenant = str(after_grant)
            task = await self.pending(tenant, 10, rpm=1, tpm=10)
            if after_grant:
                held.release()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            held.release()
            self.assert_idle()
            (await self.gate.acquire("m", tenant, 10, rpm=1, tpm=10)).release()
        self.assert_idle()

    async def test_after_handoff_error_or_cancellation_preserves_rate_charge(self):
        async def work():
            async with await self.gate.acquire("m", "x", 10, tpm=10):
                await asyncio.Event().wait()

        task = asyncio.create_task(work())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.rejected(self.gate.acquire("m", "x", 1, tpm=10), "tpm_limit")
        with self.assertRaises(RuntimeError):
            async with await self.gate.acquire("m", "y", 1, rpm=1):
                raise RuntimeError
        await self.rejected(self.gate.acquire("m", "y", 1, rpm=1), "rpm_limit")
        self.assert_idle()

    async def test_close_wakes_waiting_and_allows_active_to_finish(self):
        lease = await self.gate.acquire("m", "a", 1)
        waiting = await self.pending("b")
        await self.gate.close()
        await self.gate.close()
        await self.rejected(waiting, "closed", 503)
        self.gate.set_capacity("m", 4)
        await self.rejected(self.gate.acquire("m", "c", 1), "closed", 503)
        self.assertTrue(self.gate.snapshot()["closed"])
        self.assertEqual(self.gate.snapshot()["active"], 1)
        lease.release()
        self.assert_idle()

    async def test_concurrent_mix_with_cancellations(self):
        gate = self.gate = Admission(128, 5)
        gate.set_capacity("m", 5, 11)
        counts = [0] * 6

        async def run(index):
            tenant = index % len(counts)
            async with await gate.acquire(
                "m", str(tenant), 1 + index % 7, max_concurrency=2, priority=index % 3
            ):
                counts[tenant] += 1
                try:
                    self.assertLessEqual(counts[tenant], 2)
                    state = gate.snapshot()
                    self.assertLessEqual(state["active"], 5)
                    self.assertLessEqual(state["tokens"], 11)
                    await asyncio.sleep(0)
                finally:
                    counts[tenant] -= 1

        tasks = [asyncio.create_task(run(i)) for i in range(100)]
        await asyncio.sleep(0)
        for task in tasks[::4]:
            task.cancel()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
        self.assertEqual(sum(isinstance(r, asyncio.CancelledError) for r in results), 25)
        self.assertEqual(results.count(None), 75, results)
        self.assert_idle()

    async def test_invalid_limits_do_not_mutate_state(self):
        for invalid in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                Admission(1, invalid)
        for invalid in (False, -1, 0, 1.5):
            with self.assertRaises(ValueError):
                await self.gate.acquire("m", "tenant", invalid)
        with self.assertRaises(ValueError):
            self.gate.set_capacity("m", -1)
        self.assertEqual(self.gate.snapshot()["models"]["m"]["slots"], 1)
        self.assert_idle()
