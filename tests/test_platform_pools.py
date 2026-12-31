"""Exercise the real pool monitor and accounting against local, in-memory HTTP."""

import asyncio
import json
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import httpx

from infer.platform.admission import Admission, AdmissionError
from infer.platform.pools import PoolSpec, PoolUnavailable, Registry
from infer.scheduler.telemetry import fresh

A = PoolSpec("a", "chat", "org/served", "https://alpha.invalid/v1", slots=4, token_capacity=120)
B = replace(A, id="b", base_url="https://beta.invalid/v1", slots=2, token_capacity=40)
METRICS = "http://monitor.invalid/metrics"


def healthy(_=None):
    return httpx.Response(200, json={"data": [{"id": "unused"}, {"id": A.upstream_model}]})


def gauges(labels="", running=4):
    fields = {
        "num_requests_running": running,
        "num_requests_waiting": 2,
        "kv_cache_usage_perc": 0.75,
    }
    return "\n".join(
        f'vllm:{key}{{model_name="org/served"{labels}}} {value}' for key, value in fields.items()
    )


class Responses(httpx.AsyncByteStream):
    def __init__(self, *chunks, block=False):
        self.chunks = chunks
        self.block = block
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.block:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class PoolTests(unittest.IsolatedAsyncioTestCase):
    def registry(self, handler=healthy, **kwargs):
        self.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            headers={"Authorization": "private", "Cookie": "secret"},
            follow_redirects=True,
        )
        self.addAsyncCleanup(self.client.aclose)
        registry = Registry(self.client, **kwargs)
        self.addAsyncCleanup(registry.close)
        return registry

    def test_spec_and_limits_fail_closed(self):
        self.assertEqual(replace(A, base_url=A.base_url + "/"), A)
        self.assertEqual(A.adapter, "openai")
        self.assertTrue(A.same_backend(replace(A, weight=2, slots=1, token_capacity=10)))
        self.assertFalse(A.same_backend(None))
        self.assertFalse(A.same_backend(replace(A, adapter="litellm")))
        with self.assertRaises(FrozenInstanceError):
            A.slots = 1
        for bad in [
            {"slots": -1},
            {"adapter": "untrusted"},
            {"adapter": []},
            {"weight": 0},
            {"weight": True},
            {"token_capacity": 1.5},
            {"model": ""},
            {"upstream_model": "\n"},
            {"id": "../pool"},
            {"base_url": "http://private.invalid/v2"},
            {"base_url": "http://v1"},
            {"base_url": "http://private.invalid:65536/v1"},
            {"base_url": "http://private.invalid:0/v1"},
            {"base_url": "ftp://private.invalid/v1"},
            {"base_url": "http://secret@private.invalid/v1"},
            {"base_url": "http://private.invalid/v1?auth=secret"},
            {"metrics_url": "http://private.invalid:secret/metrics"},
            {"api_key": "secret\n"},
        ]:
            with self.assertRaises(ValueError) as caught:
                replace(A, **bad)
            self.assertNotIn("secret", str(caught.exception))
            self.assertNotIn("private", str(caught.exception))
        for bad in [
            {"cooldown_s": -1},
            {"probe_interval_s": float("nan")},
            {"probe_timeout_s": 0},
            {"failure_threshold": False},
            {"recovery_threshold": 0},
        ]:
            with self.assertRaises(ValueError):
                Registry(None, **bad)

    async def test_atomic_replace_resize_and_removal(self):
        seen = []
        r = self.registry(on_change=lambda: seen.append(r.capacity("chat")))
        r.replace([A, B])
        self.assertEqual(r.available("chat"), {})
        self.assertFalse(r.fits("chat", 121))  # 120 + 40 aggregate cannot fit one request.
        await r.probe_once()
        self.assertEqual(r.capacity("chat"), (6, 160))
        t = r.reserve("a", tokens=90)
        g = r.status()["a"]["generation"]
        before = len(seen)
        r.replace([A, B])
        for invalid in [[B, B], [B, object()]]:
            with self.assertRaises(ValueError):
                r.replace(invalid)
        self.assertEqual(len(seen), before)
        self.assertEqual(r.capacity("chat"), (6, 160))
        small = replace(A, slots=2, weight=3, token_capacity=80)
        r.replace([small])
        self.assertEqual(seen[-1], (2, 80))
        self.assertEqual(r.status()["a"]["generation"], g)
        self.assertEqual(r.status()["a"]["available_tokens"], 0)
        self.assertTrue(r.status()["a"]["full"])
        self.assertEqual(r.available("chat"), {})
        self.assertEqual(t.spec, A)
        self.assertTrue(t.release(None))
        self.assertFalse(t.release(False))
        self.assertEqual(r.available("chat"), {"a": small})
        self.assertEqual(r.status()["a"]["request_failures"], 0)
        for f in (r.reserve, r.resume, r.drain):
            with self.assertRaises(KeyError):
                f("b")

    async def test_ordered_model_indexes_and_no_refresh_for_ordinary_traffic(self):
        sizes = []
        r = self.registry(
            failure_threshold=2,
            on_change=lambda: sizes.append((r.capacity("chat"), r.capacity("other"))),
        )
        c = replace(A, model="other", id="c", metrics_url=METRICS)
        r.replace((B, c, A))
        await r.probe_once()
        self.assertEqual(list(r.available("chat")), ["b", "a"])
        self.assertEqual(list(r.available("other")), ["c"])
        self.assertEqual(sizes[-1], ((6, 160), (4, 120)))
        sizes.clear()
        held = r.reserve("b", 20)
        for outcome in (True, False, None, True):
            r.reserve("a", 25).release(outcome)
        await r.probe_once()
        self.assertEqual(sizes, [])
        r.replace([A, B, c])
        self.assertEqual(list(r.available("chat")), ["a", "b"])
        moved_b = replace(B, model="other")
        r.replace([moved_b, A, c])
        self.assertEqual(sizes[-1], ((4, 120), (4, 120)))
        self.assertEqual(list(r.available("other")), ["c"])  # New generation still probing.
        self.assertEqual(list(r.available("chat")), ["a"])
        await r.probe_once()
        self.assertEqual(list(r.available("other")), ["b", "c"])
        self.assertEqual(sizes[-1], ((4, 120), (6, 160)))
        held.release(False)
        self.assertEqual(r.status()["b"]["request_failures"], 0)
        r.reserve("b").release(False)
        r.reserve("b").release(False)
        self.assertEqual(sizes[-1], ((4, 120), (4, 120)))
        r.replace([A])
        self.assertFalse(r.fits("other", 1))
        self.assertEqual(sizes[-1], ((4, 120), (0, 0)))

    async def test_exact_slot_and_token_limits_across_concurrent_requests(self):
        r = self.registry()
        r.replace([A, B, replace(B, id="other", model="images", token_capacity=0)])
        await r.probe_once()
        self.assertEqual(r.available("chat", 41), {"a": A})
        self.assertEqual(r.capacity("images"), (2, 0))
        self.assertIsNone(r.status()["other"]["available_tokens"])
        self.assertFalse(r.fits("unknown", 0))
        for method, key in [(r.fits, "chat"), (r.available, "chat"), (r.reserve, "a")]:
            with self.assertRaises(ValueError):
                method(key, -1)
        with self.assertRaises(PoolUnavailable):
            r.reserve("b", 41)
        calls = 0
        release = asyncio.Event()
        started = asyncio.Event()

        async def submit():
            nonlocal calls
            try:
                t = r.reserve("a", 40)
            except PoolUnavailable:
                return False
            calls += 1
            if calls == 3:
                started.set()
            try:
                await release.wait()
            finally:
                t.release(None)
            return True

        tasks = [asyncio.create_task(submit()) for _ in range(30)]
        await asyncio.wait_for(started.wait(), 1)
        self.assertEqual(calls, 3)
        self.assertTrue(r.status()["a"]["full"])
        self.assertEqual(r.status()["a"]["in_flight_tokens"], 120)
        self.assertEqual(r.status()["a"]["available_slots"], 1)
        self.assertEqual(r.available("chat"), {"b": B})
        self.assertEqual(r.capacity("chat"), (6, 160))
        tasks[0].cancel()
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(results.count(True), 2)
        self.assertEqual(r.status()["a"]["in_flight_tokens"], 0)
        tickets = [r.reserve("a", 1) for _ in range(4)]
        with self.assertRaises(PoolUnavailable):
            r.reserve("a", 1)
        for ticket in tickets:
            ticket.release(True)
        r.replace([A, replace(B, token_capacity=0)])
        self.assertEqual(r.capacity("chat"), (6, 0))
        self.assertEqual(list(r.available("chat", 10**9)), ["b"])

    async def test_draining_one_busy_pool_preserves_the_other_pools_free_capacity(self):
        gate = Admission(max_queue=0, queue_timeout_s=0)
        self.addAsyncCleanup(gate.close)
        r = self.registry(
            on_change=lambda: gate.set_capacity("chat", *r.admission_capacity("chat"))
        )
        r.replace([replace(A, slots=1), replace(B, slots=1)])
        await r.probe_once()
        async with await gate.acquire("chat", "u", 90):
            east = r.reserve("a", 90)
            r.drain("a")
            self.assertEqual(r.capacity("chat"), (1, 40))
            self.assertEqual(r.admission_capacity("chat"), (2, 130))
            async with await gate.acquire("chat", "u", 40):
                west = r.reserve("b", 40)
                self.assertFalse(r.available("chat"))
                with self.assertRaises(AdmissionError):
                    await gate.acquire("chat", "u", 1)
                r.drain("b")
                self.assertEqual(r.admission_capacity("chat"), (0, 0))
                with self.assertRaises(AdmissionError) as exc:
                    await gate.acquire("chat", "u", 1)
                self.assertEqual(exc.exception.reason, "no_capacity")
                r.resume("b")
                west.release(True)
            east.release(True)
            self.assertEqual(r.admission_capacity("chat"), (1, 40))
        totals = gate.snapshot()["models"]["chat"]
        self.assertEqual((totals["slots"], totals["token_limit"]), (1, 40))
        self.assertEqual((totals["active"], totals["tokens"]), (0, 0))

    async def test_capacity_allowance_tracks_resize_trip_and_unmetered_pool(self):
        changes = []
        r = self.registry(
            failure_threshold=1, on_change=lambda: changes.append(r.admission_capacity("chat"))
        )
        r.replace([A, B])
        await r.probe_once()
        large = r.reserve("a", 95)
        small = r.reserve("a", 10)
        r.replace([replace(A, slots=1, token_capacity=20), B])
        self.assertEqual(r.capacity("chat"), (3, 60))
        self.assertEqual(changes[-1], (4, 145))
        small.release(True)
        self.assertEqual(changes[-1], (3, 135))
        large.release(True)
        self.assertEqual(changes[-1], (3, 60))
        r.replace([A, B])
        late = r.reserve("a", 55)
        r.reserve("a", 12).release(False)
        self.assertEqual(changes[-1], (3, 95))  # Late ticket belongs to the prior epoch.
        r.replace([A, replace(B, token_capacity=0)])
        self.assertEqual(changes[-1], (3, 0))
        late.release(None)
        self.assertEqual(changes[-1], (2, 0))
        self.assertEqual(r.status()["a"]["state"], "open")

    async def test_drain_resume_and_generation_bound_tickets(self):
        r = self.registry(failure_threshold=1)
        r.replace([A])
        await r.probe_once()
        old = r.reserve("a", 60)
        g = r.status()["a"]["generation"]
        r.drain("a")
        r.drain("a")
        await r.probe_once()
        self.assertEqual(r.status()["a"]["state"], "draining")
        self.assertEqual(r.status()["a"]["in_flight"], 1)
        self.assertEqual(r.capacity("chat"), (0, 0))
        with self.assertRaises(PoolUnavailable):
            r.reserve("a")
        revised = replace(A, api_key="rotated-key")
        r.replace([revised])
        self.assertGreater(r.status()["a"]["generation"], g)
        await r.probe_once()
        self.assertEqual(r.available("chat"), {})
        r.resume("a")
        current = r.reserve("a", 4)
        old.release(False)
        self.assertEqual(r.status()["a"]["in_flight_tokens"], 4)
        self.assertEqual(r.available("chat"), {"a": revised})
        r.replace([])
        r.replace([revised])
        self.assertFalse(r.status()["a"]["ready"])
        await r.probe_once()
        current.release(False)
        self.assertEqual(r.available("chat"), {"a": revised})
        self.assertEqual(r.status()["a"]["in_flight"], 0)

    async def test_fleet_resume_requires_fresh_health_and_a_targeted_model_check(self):
        calls = []
        good = True

        def handler(req):
            calls.append(str(req.url))
            return healthy() if good and req.url.path != "/metrics" else httpx.Response(503)

        r = self.registry(handler)
        r.replace([replace(A, metrics_url=METRICS), B])
        r.set_blocks({"a": "pool_draining"})
        with patch("infer.platform.pools.monotonic", return_value=10) as clock:
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_unhealthy")
            await r.probe_once()
            self.assertFalse(r.status()["a"]["metrics_ok"])
            calls.clear()
            clock.return_value = 13
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_probe_stale")
            self.assertEqual(calls, [])
            await r.probe_once()
            calls.clear()
            good = False  # Backend failed between the background poll and the operator POST.
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_unhealthy")
            self.assertEqual(r.status()["a"]["health"], "ready")  # Below trip threshold.
            self.assertEqual(r.status()["a"]["probe_error"], "http_503")
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_unhealthy")
            self.assertEqual(calls, [A.base_url + "/models"])
            good = True
            await r.probe_once()
            calls.clear()
            self.assertIsNone(await r.resume_error("a", max_age_s=2))
            self.assertEqual(calls, [A.base_url + "/models"])
            self.assertFalse(r.status()["a"]["ready"])  # Confirmation never grants slots.

    async def test_fleet_resume_refuses_slow_or_retired_probe(self):
        def handler(_):
            if retire:
                r.replace([replace(A, api_key="new")])
            else:
                clock.return_value += 4
            return healthy()

        r = self.registry(handler)
        r.replace([A])
        retire = False
        with patch("infer.platform.pools.monotonic", return_value=10) as clock:
            await r.probe_once()
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_probe_stale")
            retire = True
            self.assertEqual(await r.resume_error("a", max_age_s=2), "pool_unhealthy")

    async def test_passive_failure_cooldown_warmup_and_old_completions(self):
        calls = []

        def ok(req):
            calls.append(req.url.host)
            return healthy()

        r = self.registry(ok, failure_threshold=2, recovery_threshold=2, cooldown_s=5)
        r.replace([A, B])
        with patch("infer.platform.pools.monotonic", return_value=20) as clock:
            await r.probe_once()
            late = r.reserve("a", 10)
            r.reserve("a").release(False)
            await r.probe_once()  # /models success must not erase failed inference requests.
            r.reserve("a").release(None)
            self.assertEqual(r.status()["a"]["request_failures"], 1)
            r.reserve("a").release(False)
            self.assertEqual(r.status()["a"]["state"], "open")
            self.assertEqual(r.capacity("chat"), (2, 40))
            calls.clear()
            clock.return_value = 24
            await r.probe_once()
            self.assertEqual(calls, ["beta.invalid"])
            clock.return_value = 25
            await r.probe_once()
            self.assertNotIn("a", r.available("chat"))
            await r.probe_once()
            self.assertEqual(r.status()["a"]["state"], "recovering")
            self.assertEqual(r.status()["a"]["slots"], 1)
            self.assertNotIn("a", r.available("chat"))  # Late call still consumes the first slot.
            late.release(False)
            self.assertEqual(r.status()["a"]["request_failures"], 0)
            await r.probe_once()
            self.assertEqual(r.status()["a"]["slots"], 2)
            r.reserve("a").release(False)  # Any failure during ramp-up reopens.
            self.assertEqual(r.status()["a"]["state"], "open")
            clock.return_value = 30
            for slots in [0, 1, 2, 4]:
                await r.probe_once()
                self.assertEqual(r.status()["a"]["slots"], slots)
            self.assertEqual(r.status()["a"]["state"], "ready")
            r.reserve("a").release(False)
            r.reserve("a").release(True)
            self.assertEqual(r.status()["a"]["request_failures"], 0)

    async def test_model_mismatch_recovery_requires_consecutive_probes(self):
        good = False

        def handle(_):
            if good:
                return healthy()
            return httpx.Response(200, json={"data": [{"id": A.model}]})

        r = self.registry(handle, cooldown_s=0)
        r.replace([A])
        await r.probe_once()
        self.assertFalse(r.available("chat"))
        self.assertEqual(r.status()["a"]["probe_error"], "missing_model")
        await r.probe_once()
        self.assertEqual(r.status()["a"]["state"], "open")
        for reply in (True, False, True):
            good = reply
            await r.probe_once()
            self.assertFalse(r.available("chat"))
        await r.probe_once()
        self.assertEqual(r.status()["a"]["state"], "recovering")
        self.assertIsNone(r.status()["a"]["probe_error"])
        good = False
        await r.probe_once()
        self.assertEqual(r.status()["a"]["state"], "open")

    async def test_metrics_stale_or_missing_keeps_health(self):
        data = gauges()

        def handle(req):
            if req.url.path == "/metrics":
                return httpx.Response(200, text=data)
            return healthy()

        r = self.registry(handle, failure_threshold=1)
        r.replace([replace(A, metrics_url=METRICS), B])
        with patch("infer.platform.pools.monotonic", return_value=10) as clock:
            await r.probe_once()
            snap = r.snapshots("chat")
            self.assertEqual(list(snap), ["a"])
            self.assertTrue(fresh(snap["a"], 10, 3))
            self.assertEqual(snap["a"]["ranks"][0]["running"], 4)
            snap["a"]["ranks"].clear()  # The registry retains an independent sample.
            for payload in (
                "",
                gauges(running=-1),
                gauges(running="NaN"),
                gauges() + "\n" + gauges(),
            ):
                data = payload
                clock.return_value = 16
                await r.probe_once()
                self.assertFalse(r.status()["a"]["metrics_ok"])
                self.assertEqual(r.status()["a"]["metrics_age_s"], 6)
                self.assertFalse(fresh(r.snapshots("chat")["a"], 16, 3))
                self.assertEqual(len(r.available("chat")), 2)
            data = gauges(',engine="1"', running=0)
            await r.probe_once()
            self.assertTrue(r.status()["a"]["metrics_ok"])
            self.assertEqual(r.snapshots("chat")["a"]["ranks"][0]["engine"], 1)
            r.reserve("a").release(False)
            self.assertEqual(r.snapshots("chat"), {})

    async def test_dynamo_namespace_and_rank_isolation(self):
        def row(ns, rank):
            return gauges(f',engine="{rank}",worker_id="W",dynamo_namespace="{ns}"')

        data = "\n".join((row("red", 0), row("red", 1), row("blue", 0)))

        def handle(req):
            return healthy() if req.url.path != "/metrics" else httpx.Response(200, text=data)

        r = self.registry(handle)
        r.replace(
            [replace(A, metrics_url=METRICS, namespace="red"), replace(B, metrics_url=METRICS)]
        )
        await r.probe_once()
        self.assertEqual([row["engine"] for row in r.snapshots("chat")["a"]["ranks"]], [0, 1])
        self.assertNotIn("b", r.snapshots("chat"))
        data = row("blue", 1)
        await r.probe_once()
        self.assertEqual(r.snapshots("chat")["b"]["ranks"][0]["engine"], 1)
        self.assertFalse(r.status()["a"]["metrics_ok"])

    async def test_probes_cancelled_or_replaced_before_reply(self):
        started = asyncio.Event()
        blocked = asyncio.Event()

        async def handle(req):
            if req.url.host == "alpha.invalid":
                started.set()
                await blocked.wait()
                return httpx.Response(503)
            return healthy()

        r = self.registry(handle, failure_threshold=1)
        r.replace([A])
        prior = asyncio.create_task(r.probe_once())
        await asyncio.wait_for(started.wait(), 1)
        r.replace([replace(A, base_url=B.base_url)])
        await r.probe_once()
        blocked.set()
        await prior
        self.assertTrue(r.status()["a"]["ready"])
        self.assertEqual(r.status()["a"]["probe_failures"], 0)

    async def test_bounded_timeout_size_and_credential_scope(self):
        seen = []
        huge = Responses(b"x" * (1 << 20), b"overflow")
        stall = Responses(b"{", block=True)
        replies = [
            httpx.Response(302, headers={"Location": "http://other.invalid/secret"}),
            httpx.Response(200, stream=huge),
            httpx.Response(200, stream=stall),
            httpx.Response(200, headers={"Content-Length": str(1 << 22)}, stream=Responses()),
            httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=Responses()),
            httpx.Response(200, content=b"\x00"),
            httpx.Response(200, json={"data": "wrong shape"}),
            httpx.ConnectError("http://alpha.invalid/private"),
        ]

        def handle(req):
            seen.append(
                (req.url.path, req.headers.get("authorization"), req.headers.get("cookie"))
            )
            if req.url.path == "/metrics":
                return httpx.Response(503)
            response = replies.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        r = self.registry(handle, failure_threshold=1, cooldown_s=0, probe_timeout_s=0.05)
        spec = replace(A, api_key="private", metrics_url=METRICS)
        r.replace([spec])
        count = len(replies)
        for reason in (
            "http_302",
            "too_large",
            "timeout",
            "too_large",
            "unexpected_encoding",
            "invalid_payload",
            "missing_model",
            "transport",
        ):
            await asyncio.wait_for(r.probe_once(), 1)
            self.assertEqual(r.status()["a"]["state"], "open")
            self.assertEqual(r.status()["a"]["probe_error"], reason)
        self.assertTrue(huge.closed and stall.closed)
        self.assertEqual(seen.count(("/v1/models", "Bearer private", None)), count)
        self.assertTrue(all(req[0] in ("/v1/models", "/metrics") for req in seen))
        self.assertIn(("/metrics", None, None), seen)
        for secret in ("private", "secret", ".invalid", "https://"):
            self.assertNotIn(secret, repr(spec) + json.dumps(r.status()))

    async def test_probe_started_before_a_trip_cannot_restore_traffic(self):
        started = asyncio.Event()
        blocked = asyncio.Event()
        wait = False

        async def handle(req):
            if wait:
                started.set()
                await blocked.wait()
            return healthy()

        r = self.registry(handle, failure_threshold=1, cooldown_s=0, recovery_threshold=1)
        r.replace([A])
        await r.probe_once()
        wait = True
        task = asyncio.create_task(r.probe_once())
        await asyncio.wait_for(started.wait(), 1)
        r.reserve("a").release(False)
        blocked.set()
        await task
        self.assertEqual(r.status()["a"]["state"], "open")
        await r.probe_once()
        self.assertEqual(r.status()["a"]["state"], "recovering")

    async def test_independent_periodic_probes_and_drained_health(self):
        stalled = asyncio.Event()
        isolated = asyncio.Event()
        restored = asyncio.Event()
        healthy_a = True

        async def handle(req):
            if req.url.host == "alpha.invalid" and not healthy_a:
                return httpx.Response(503)
            if req.url.host == "monitor.invalid":
                stalled.set()
                await asyncio.Event().wait()
            return healthy()

        def changed():
            health = r.status()["a"]["health"]
            if health == "open":
                isolated.set()
            elif health == "ready" and isolated.is_set():
                restored.set()

        r = self.registry(
            handle,
            on_change=changed,
            probe_interval_s=0.01,
            probe_timeout_s=10,
            cooldown_s=0,
            failure_threshold=1,
            recovery_threshold=1,
        )
        r.replace([replace(A, metrics_url=METRICS), B])
        await asyncio.wait_for(r.start(), 1)
        await asyncio.wait_for(stalled.wait(), 1)
        healthy_a = False
        await asyncio.wait_for(isolated.wait(), 1)
        self.assertEqual(r.available("chat"), {"b": B})
        r.drain("a")
        healthy_a = True
        await asyncio.wait_for(restored.wait(), 1)
        self.assertEqual(r.status()["a"]["state"], "draining")
        self.assertEqual(r.available("chat"), {"b": B})
        r.resume("a")
        self.assertEqual(r.capacity("chat"), (6, 160))

    async def test_live_start_hot_swap_and_shutdown_while_scraping(self):
        scraping = asyncio.Event()
        cancelled = asyncio.Event()
        ready = asyncio.Event()

        async def handle(req):
            if req.url.path == "/metrics":
                scraping.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return healthy()

        def notify():
            if r.available("chat").get("b"):
                ready.set()

        r = self.registry(handle, on_change=notify, probe_timeout_s=10)
        r.replace([replace(A, metrics_url=METRICS)])
        await asyncio.wait_for(r.start(), 1)
        await asyncio.wait_for(scraping.wait(), 1)
        self.assertTrue(r.status()["a"]["ready"])
        t = r.reserve("a")
        r.replace([B])
        await asyncio.wait_for(cancelled.wait(), 1)
        await asyncio.wait_for(ready.wait(), 1)
        self.assertEqual(r.available("chat"), {"b": B})
        t.release(False)
        t = r.reserve("b")
        await asyncio.wait_for(r.close(), 1)
        self.assertFalse(self.client.is_closed)
        self.assertFalse(r.available("chat"))
        self.assertEqual(r.status()["b"]["state"], "closed")
        t.release(None)
        self.assertEqual(r.status()["b"]["in_flight"], 0)
        with self.assertRaises(RuntimeError):
            await r.start()

    async def test_start_unblocks_when_initial_generation_retires(self):
        pending = asyncio.Event()

        async def handle(req):
            pending.set()
            await asyncio.Event().wait()

        r = self.registry(handle, probe_timeout_s=10)
        r.replace([replace(A, metrics_url=METRICS)])
        starting = asyncio.create_task(r.start())
        await asyncio.wait_for(pending.wait(), 1)
        r.replace([])
        await asyncio.wait_for(starting, 1)
        self.assertEqual(r.status(), {})
