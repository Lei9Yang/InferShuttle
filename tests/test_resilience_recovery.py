"""Faults between a shared-pool write and its receipt. No network or engine."""

import json
import unittest

from benchmarks.capacity.gateways import INSTANCE_HEADER, gateway_fingerprint
from benchmarks.resilience.exercise import Control, ExerciseError
from benchmarks.resilience.fleet import Fleet
from infer.platform.access import owner_reference
from tests.test_resilience import httpx


@unittest.skipIf(httpx is None, "install the platform HTTP client")
class Recovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rev = 1
        self.holder = None
        self.writes = []
        self.owners = []
        self.fault = None
        self.serials = ["1" * 32, "2" * 32]
        self.stamps = [gateway_fingerprint(s) for s in self.serials]
        self.bundle = {"stages": [], "rows": []}
        controls = []
        for i in range(2):
            client = httpx.AsyncClient(
                transport=httpx.MockTransport(self.respond),
                base_url=f"https://g{i}.invalid",
                trust_env=False,
            )
            self.addAsyncCleanup(client.aclose)
            controls.append(Control(client, ["a", "b"], "chat", 0.1))
        self.fleet = Fleet(controls, self.stamps, self.revision, self.bundle)

    @property
    def revision(self):
        return f"{self.rev:032x}"

    def respond(self, request):
        i = int(request.url.host[1])
        path = request.url.path
        if request.method == "POST":
            pool, action = path.split("/")[-2:]
            self.assertEqual(request.headers["if-match"], f'"{self.revision}"')
            owner = request.headers["x-drain-owner"]
            self.assertRegex(owner, r"^[a-f0-9]{32}$")
            self.owners.append(owner)
            self.writes.append((pool, action))
            if self.fault == (action, "before"):
                raise httpx.ReadTimeout("no reply")
            if action == "resume":
                self.assertEqual(owner, self.holder)
            self.holder = owner if action == "drain" else None
            self.rev += 1
            if self.fault == (action, "after"):
                raise httpx.ReadTimeout("no reply")
        domain = "f" * 24
        shared, local = {}, {}
        for name in ("a", "b"):
            drained = bool(self.holder and name == "a")
            owner = self.holder if drained else None
            shared[name] = dict(
                model="chat",
                version="v1",
                slots=1,
                token_capacity=0,
                compatible=True,
                draining=drained,
                drain_owner=owner_reference(owner) if i and owner else owner,
                in_flight=0,
                tokens=0,
            )
            local[name] = dict(
                model="chat",
                version="v1",
                configured_slots=1,
                configured_token_capacity=0,
                draining=False,
                drain_owner=None,
                adapter="openai",
                capabilities={},
                health="ready",
                ready=not drained,
                slots=0 if drained else 1,
                probe_error=None,
                blocked="pool_draining" if drained else None,
                probe_fresh=True,
                in_flight=0,
            )
        stamp = self.serials[i]
        if i == 1 and self.fault == "misdirected" and path == "/admin/fleet":
            stamp = self.serials[0]
        if path == "/admin/status":
            if self.holder and i == 1 and self.fault == "transient":
                self.fault = None
                raise httpx.ReadTimeout("only the first observation failed")
            if self.holder and i == 1 and self.fault == "failed_probe":
                # One failed probe below the breaker threshold still says 'ready'.
                local["a"]["probe_error"] = "http_503"
            if self.holder and i == 1 and self.fault == "stale":
                local["a"]["probe_fresh"] = False
            data = dict(
                shared_pools=True,
                draining=False,
                ready=True,
                pools=local,
                instance_id=stamp,
                revision="e" * 32,
                effective_strategy={"chat": "load-aware"},
                admission=dict(active=0, queued=0, closed=False),
                fleet=dict(domain_id=domain, revision=self.revision, error=None),
                quota=dict(available=True, domain_id=domain, policy_error=None),
            )
        else:
            data = dict(domain_id=domain, revision=self.revision, pools=shared)
        return httpx.Response(200, json=data, headers={INSTANCE_HEADER: stamp})

    async def measure(self, phase):
        if phase == "without-a":
            if self.fault == "unrelated_revision":
                self.rev += 1
            if self.fault == "other_owner":
                self.holder = "other-maintenance"
        return [
            dict(phase=phase, gateway_index=i, gateway_fingerprint=stamp, status=200)
            for i, stamp in enumerate(self.stamps)
        ]

    async def failure(self, fault):
        self.fault = fault
        with self.assertRaises(ExerciseError) as err:
            await self.fleet.run(self.measure)
        saved = json.dumps(self.bundle) + str(err.exception)
        for owner in self.owners:
            self.assertNotIn(owner, saved)
            self.assertNotIn(owner_reference(owner), saved)
        stage = self.bundle["stages"][-1]
        self.assertFalse(stage["complete"])
        return stage

    async def test_failure_below_breaker_threshold_blocks_restore(self):
        stage = await self.failure("failed_probe")
        self.assertEqual(stage["recovery"], "precheck_failed")
        self.assertEqual(self.writes, [("a", "drain")])

    async def test_one_missing_witness_cannot_be_retried_into_automatic_resume(self):
        stage = await self.failure("transient")
        self.assertIsNone(self.fault)
        self.assertEqual(stage["recovery"], "precheck_failed")
        self.assertFalse(stage["shared_drain_cleared"])
        self.assertEqual(self.writes, [("a", "drain")])
        self.assertIsNotNone(self.holder)

    async def test_stale_peer_blocks_restore(self):
        stage = await self.failure("stale")
        self.assertEqual(stage["recovery"], "precheck_failed")
        self.assertEqual(self.writes, [("a", "drain")])

    async def test_other_operator_drain_is_never_resumed(self):
        await self.failure("other_owner")
        self.assertEqual(self.writes, [("a", "drain")])
        self.assertEqual(self.holder, "other-maintenance")

    async def test_never_borrow_new_revision_even_if_original_owner_matches(self):
        await self.failure("unrelated_revision")
        self.assertEqual(self.writes, [("a", "drain")])
        self.assertNotEqual(self.revision, self.fleet.revision)

    async def test_missing_drain_receipt_is_not_permission_to_write(self):
        stage = await self.failure(("drain", "after"))
        self.assertEqual(self.writes, [("a", "drain")])
        self.assertFalse(stage["restored"])
        self.assertEqual(stage["recovery"], "drain_unconfirmed")
        self.assertIsNotNone(self.holder)

    async def test_missing_resume_receipt_with_state_changed_is_read_back_once(self):
        stage = await self.failure(("resume", "after"))
        self.assertEqual(self.writes, [("a", "drain"), ("a", "resume")])
        self.assertTrue(stage["restored"])
        self.assertEqual(stage["recovery"], "observed_without_receipt")
        self.assertNotEqual(self.revision, self.fleet.revision)

    async def test_missing_resume_receipt_with_no_state_change_keeps_maintenance(self):
        stage = await self.failure(("resume", "before"))
        self.assertEqual(self.writes, [("a", "drain"), ("a", "resume")])
        self.assertFalse(stage["restored"])
        self.assertEqual(stage["recovery"], "resume_unconfirmed")
        self.assertIsNotNone(self.holder)

    async def test_status_and_fleet_requests_must_reach_discovered_instance(self):
        self.fault = "misdirected"
        with self.assertRaisesRegex(ExerciseError, "unexpected gateway"):
            await self.fleet.run(self.measure)
        self.assertEqual(self.writes, [])
