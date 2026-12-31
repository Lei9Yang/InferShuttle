"""Global pool controls tested against two independent Redis connections."""

import asyncio
import unittest
from dataclasses import replace

from infer.platform.fleet import FleetError, Member, RedisFleet
from tests.test_platform_quota import RedisTestCase

_ALPHA = Member("alpha", "v1", "chat", 3, 10)
_BETA = Member("beta", "v1", "chat", 1)
_OWNER = "maintenance-operator-a"
_OTHER = "maintenance-operator-b"


class MembershipTests(unittest.TestCase):
    def test_identity_and_capacity_must_be_explicit(self):
        for change in (
            {"version": None},
            {"version": "bad|name"},
            {"version": "-bad"},
            {"contract": "bad:name"},
            {"context_limit": False},
            {"context_limit": 0},
            {"supports_tools": 1},
            {"id": "@epoch"},
            {"model": ""},
            {"slots": 0},
            {"token_capacity": True},
        ):
            with self.assertRaises(FleetError):
                replace(_ALPHA, **change)


class FleetTests(RedisTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        # Definitions intentionally survive process restarts. Remove only this
        # fixture's random namespace from a caller-provided loopback service.
        keys = tuple(
            f"{self.namespace}:fleet:{k}" for k in ("members", "versions", "active", "costs")
        )

        async def cleanup():
            await self.faults.client.unlink(*keys)

        self.addAsyncCleanup(cleanup)

    def fleet(self, quota, *members):
        gateway = RedisFleet(quota, members or (_ALPHA, _BETA))
        self.addAsyncCleanup(gateway.close)
        return gateway

    async def pair(self):
        left, right = self.fleet(self.left), self.fleet(self.right)
        states = await asyncio.gather(left.start(), right.start())
        self.assertEqual(states[0], states[1])
        return left, right

    async def test_conflicting_initializations_never_overwrite(self):
        first = self.fleet(self.left)
        other = self.fleet(self.right, replace(_ALPHA, slots=7), _BETA)
        result = await asyncio.gather(first.start(), other.start(), return_exceptions=True)
        self.assertEqual(sum(isinstance(x, dict) for x in result), 1)
        (failure,) = (x for x in result if isinstance(x, FleetError))
        self.assertEqual((failure.status_code, failure.reason), (409, "fleet_mismatch"))
        state = await first.status()
        revision = state["revision"]
        for conflict in (
            [_ALPHA],
            [_ALPHA, _BETA, replace(_ALPHA, id="extra")],
            [replace(_ALPHA, version="stale"), _BETA],
        ):
            await self.rejected(self.fleet(self.left, *conflict).start(), "fleet_mismatch", 409)
        self.assertEqual((await other.status())["revision"], revision)

    async def test_single_slot_cannot_be_sold_twice(self):
        pair = await self.pair()
        work = await asyncio.gather(
            *(pair[i % 2].reserve("beta", 10_000) for i in range(20)),
            return_exceptions=True,
        )
        granted = [x for x in work if not isinstance(x, BaseException)]
        self.assertEqual(len(granted), 1, work)
        denied = [x for x in work if isinstance(x, FleetError)]
        self.assertEqual([x.reason for x in denied], ["pool_full"] * 19)
        state = (await pair[0].status())["pools"]["beta"]
        self.assertEqual((state["tokens"], state["in_flight"]), (10_000, 1))
        self.assertTrue(await granted[0].release())
        self.assertFalse(await granted[0].release())
        other = await pair[1].reserve("beta", 11_000)
        await other.release()

    async def test_model_contract_and_capabilities_must_match(self):
        member = replace(_ALPHA, contract="contract-v3", context_limit=8192, supports_tools=False)
        left = self.fleet(self.left, member)
        state = await left.start()
        self.assertIs(state["pools"]["alpha"]["supports_tools"], False)
        self.assertEqual(state["pools"]["alpha"]["context_limit"], 8192)
        for change in (
            {"contract": "contract-v4"},
            {"context_limit": 4096},
            {"supports_tools": True},
            {"supports_tools": None},
        ):
            bad = self.fleet(self.right, replace(member, **change))
            await self.rejected(bad.start(), "fleet_mismatch", 409)
        state = await left.change("alpha", True, owner=_OWNER, if_match=state["revision"])
        upgraded = replace(member, version="v2", supports_tools=True)
        await left.replace(upgraded, owner=_OWNER, if_match=state["revision"])
        current = await self.fleet(self.right, upgraded).start()
        self.assertIs(current["pools"]["alpha"]["supports_tools"], True)

    async def test_token_capacity_is_shared_and_isolated_by_pool(self):
        left, right = await self.pair()
        first = await left.reserve("alpha", 6)
        await self.rejected(right.reserve("alpha", 5), "pool_full")
        second = await right.reserve("alpha", 4)
        third = await left.reserve("beta", 400)
        state = (await right.status())["pools"]
        self.assertEqual((state["alpha"]["tokens"], state["beta"]["tokens"]), (10, 400))
        for lease in [second, first, third]:
            await lease.release()
        self.assertEqual((await right.status())["pools"]["alpha"]["tokens"], 0)

    async def test_drain_and_pending_attempt_are_serialized(self):
        left, right = await self.pair()
        started = await left.reserve("alpha", 2)
        revision = (await left.status())["revision"]
        drained = await right.change("alpha", True, owner=_OWNER, if_match=revision)
        self.assertNotEqual(revision, drained["revision"])
        self.assertEqual(drained["pools"]["alpha"]["in_flight"], 1)
        self.assertTrue(await started.renew())
        await self.rejected(left.reserve("alpha", 1), "pool_draining", 503)
        await self.rejected(
            left.replace(
                replace(_ALPHA, version="v2"), owner=_OWNER, if_match=drained["revision"]
            ),
            "pool_not_drained",
            409,
        )
        await started.release()
        await self.rejected(
            right.change("alpha", False, owner=_OWNER, if_match=revision), "stale_revision", 412
        )
        await self.rejected(
            left.change("alpha", False, owner=_OTHER, if_match=drained["revision"]),
            "drain_owner_mismatch",
            409,
        )
        resumed = await left.change(
            "alpha", False, owner=_OWNER, if_match='"' + drained["revision"] + '"'
        )
        self.assertIsNone(resumed["pools"]["alpha"]["drain_owner"])
        await (await right.reserve("alpha", 6)).release()

    async def test_replace_protects_old_process_and_disallows_aba(self):
        left, old = await self.pair()
        member = replace(_ALPHA, version="v2", slots=1, token_capacity=4)
        state = await left.status()
        state = await left.change("alpha", True, owner=_OWNER, if_match=state["revision"])
        state = await left.replace(member, owner=_OWNER, if_match=state["revision"])
        self.assertTrue(state["pools"]["alpha"]["draining"])
        self.assertFalse(state["pools"]["alpha"]["compatible"])
        await self.rejected(old.start(), "fleet_mismatch", 409)
        await self.rejected(old.reserve("alpha", 1), "fleet_mismatch", 503)
        await self.rejected(
            old.change("alpha", False, owner=_OWNER, if_match=state["revision"]),
            "fleet_mismatch",
            409,
        )
        await (await old.reserve("beta", 1)).release()
        current = self.fleet(self.right, member, _BETA)
        state = await current.start()
        self.assertTrue(state["pools"]["alpha"]["compatible"])
        await self.rejected(current.reserve("alpha", 1), "pool_draining", 503)
        await self.rejected(
            current.replace(_ALPHA, owner=_OWNER, if_match=state["revision"]),
            "version_reused",
            409,
        )
        await current.change("alpha", False, owner=_OWNER, if_match=state["revision"])
        await self.rejected(current.reserve("alpha", 5), "pool_full")
        await (await current.reserve("alpha", 4)).release()
        await self.rejected(old.reserve("alpha", 2), "fleet_mismatch", 503)

    async def test_concurrent_operations_have_one_winner(self):
        left, right = await self.pair()
        revision = (await left.status())["revision"]
        results = await asyncio.gather(
            left.change("alpha", True, owner=_OWNER, if_match=revision),
            right.change("beta", True, owner=_OTHER, if_match=revision),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(r, dict) for r in results), 1)
        self.assertEqual([r.status_code for r in results if isinstance(r, FleetError)], [412])
        await self.rejected(
            left.change("alpha", True, owner="", if_match=revision), "invalid_owner", 400
        )
        await self.rejected(
            right.change("alpha", True, owner=_OWNER, if_match=""), "revision_required", 428
        )

    async def test_lost_reply_or_crash_reclaims_whole_reservation(self):
        quota = self.gateway(self.faults, lease_s=0.16)
        left, right = self.fleet(quota), self.fleet(self.right)
        await left.start()
        await right.start()
        self.faults.drop = "reserve"
        await self.rejected(left.reserve("alpha", 6), "fleet_unavailable", 503)
        live = await left.reserve("alpha", 4)
        await left.close()  # Stop renewing without sending an explicit release.
        self.assertFalse(await live.release())
        await self.rejected(right.reserve("alpha", 1), "pool_full")
        other = await right.reserve("beta", 1)
        await asyncio.sleep(0.22)
        state = (await right.status())["pools"]
        self.assertEqual((state["alpha"]["tokens"], state["alpha"]["in_flight"]), (0, 0))
        self.assertEqual(state["beta"]["in_flight"], 1)
        await (await right.reserve("alpha", 10)).release()
        await other.release()

    async def test_no_capacity_refunds_unattempted_tenant_request(self):
        left, right = await self.pair()
        busy = await left.reserve("alpha", 10)
        shared = await self.right.acquire("a", 8, max_concurrency=1, rpm=1, tpm=8)
        await self.rejected(right.reserve("alpha", 8), "pool_full")
        self.assertTrue(await shared.rollback())
        await busy.release()
        next_lease = await self.left.acquire("a", 8, max_concurrency=1, rpm=1, tpm=8)
        ticket = await left.reserve("alpha", 8)
        await ticket.release()
        await next_lease.release(1)
        await self.rejected(self.right.acquire("a", 1, rpm=1), "rpm_limit")

    async def test_unavailable_is_never_a_local_fallback(self):
        left, right = await self.pair()
        state = await right.status()
        self.faults.disconnected = True
        await self.rejected(left.reserve("alpha", 1), "fleet_unavailable", 503)
        await self.rejected(left.status(), "fleet_unavailable", 503)
        await self.rejected(
            left.change("beta", True, owner=_OWNER, if_match=state["revision"]),
            "fleet_unavailable",
            503,
        )
        self.assertEqual((await right.status())["revision"], state["revision"])
