"""Cross-gateway compatibility at startup, during membership changes and at dispatch."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import httpx

from infer.platform.admission import AdmissionError
from infer.platform.bootstrap import init_domain
from infer.platform.config import Config, Model, Server, Tenant
from infer.platform.coordination import Coordination
from infer.platform.pools import PoolSpec
from infer.platform.quota import RedisQuota, policy_digest
from infer.platform.routing import Routes
from infer.platform.runtime import Runtime
from infer.platform.server import create_app
from tests.test_platform_quota import RedisTestCase

_TEAM = Tenant("team", ("chat", "other"), "local-credential", max_concurrency=2, rpm=1, tpm=25)
_OTHER = Tenant("research", ("chat",), "second-credential")
_LIMITS = dict(max_concurrency=2, rpm=1, tpm=25)
_CHAT = "/v1/chat/completions"
_REQUEST = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
_TOOL_REQUEST = {**_REQUEST, "tools": [{"type": "function", "function": {"name": "ping"}}]}


def _config(*, shared=True, team=_TEAM, contract="r1"):
    return Config(
        server=Server(shared_pools=shared, redis_url_env="TEST_REDIS"),
        path=Path("gateway.toml"),
        tenants=(team, _OTHER),
        models={"chat": Model("chat", contract=contract), "other": Model("other")},
        pools=(
            PoolSpec(
                "east", "chat", "model", "http://127.0.0.1:8801/v1", version="v1", contract="r1"
            ),
            PoolSpec("west", "other", "secondary", "http://127.0.0.1:8802/v1", version="v1"),
        ),
        admin_key="local-admin",
        metrics_key=None,
    )


def _other_host(config):
    return replace(
        config,
        server=replace(config.server, port=15555, log_dir=Path("other-log")),
        path=Path("another-local-path"),
        tenants=(_OTHER, replace(_TEAM, key="rotated-key", models=("other", "chat"))),
        models=dict(reversed(config.models.items())),
        pools=(config.pools[1], replace(config.pools[0], base_url="http://127.0.0.1:9990/v1")),
        admin_key="another-admin",
    )


class DigestTests(unittest.TestCase):
    def test_policy_is_explicit_and_order_independent(self):
        config = _config()
        digest = policy_digest(config)
        self.assertEqual(digest, policy_digest(_other_host(config)))
        self.assertNotEqual(digest, policy_digest(_config(shared=False)))
        for fields in (
            {"contract": None},
            {"max_model_len": 4096},
            {"max_output_tokens": 512},
            {"default_output_tokens": 32},
            {"max_num_seqs": 2},
        ):
            changed = dict(config.models, chat=replace(config.models["chat"], **fields))
            self.assertNotEqual(digest, policy_digest(replace(config, models=changed)), fields)
        for fields in (
            {"models": ("other",)},
            {"max_concurrency": 0},
            {"rpm": 20},
            {"tpm": 0},
            {"priority": 3},
            {"id": "different-team"},
        ):
            self.assertNotEqual(
                digest, policy_digest(_config(team=replace(_TEAM, **fields))), fields
            )

    def test_tokenizer_content_matters_but_local_path_does_not(self):
        config = _config()

        def digest(path):
            models = dict(config.models, chat=replace(config.models["chat"], tokenizer_file=path))
            return policy_digest(replace(config, models=models))

        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "one", Path(directory) / "two"
            a.write_bytes(b"content")
            b.write_bytes(b"content")
            self.assertEqual(digest(a), digest(b))
            b.write_bytes(b"changed")
            self.assertNotEqual(digest(a), digest(b))


class GatewayFixture:
    async def _app(self, config, quota=None):
        def respond(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": "model"}, {"id": "secondary"}]})
            msg = {"role": "assistant", "content": "ok"}
            return httpx.Response(
                200, json={"choices": [{"message": msg, "finish_reason": "stop"}]}
            )

        backend = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        if quota is not None:
            config = replace(config, redis_url="redis://test.invalid")
        else:
            config = replace(config, server=replace(config.server, redis_url_env=None))
        with patch.object(RedisQuota, "from_url", return_value=quota):
            runtime = Runtime(config, Routes(config), client=backend, probes=backend)
        app = create_app(config, runtime=runtime)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway.test",
                headers={"Authorization": "Bearer " + config.tenants[0].key},
            )
        )
        return runtime, client


class LocalPolicyTests(GatewayFixture, unittest.IsolatedAsyncioTestCase):
    async def test_http_local_route_loss_before_dispatch_refunds_one_rpm(self):
        config = _config(shared=False, team=replace(_TEAM, tpm=1000))
        gateway, client = await self._app(config)
        self.assertIsNone(gateway.quota)
        with patch.object(gateway.routes, "reserve", side_effect=AdmissionError("pool_full")):
            result = await client.post(_CHAT, json=_REQUEST)
            self.assertEqual(result.json()["error"]["code"], "pool_full")
        self.assertEqual((await client.post(_CHAT, json=_REQUEST)).status_code, 200)
        rejected = await client.post(_CHAT, json=_REQUEST)
        self.assertEqual(rejected.json()["error"]["code"], "rpm_limit")


class SharedPolicyTests(GatewayFixture, RedisTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.key = f"{self.namespace}:policy"
        self.store = self.faults.client

        async def cleanup():
            await self.left.close()
            await self.right.close()
            names = ("members", "versions", "active", "costs")
            await self.store.unlink(self.key, *(f"{self.namespace}:fleet:{k}" for k in names))

        self.addAsyncCleanup(cleanup)

    def coordination(self, quota, config):
        coordinator = Coordination(quota, config, lambda: None)
        self.addAsyncCleanup(coordinator.close)
        return coordinator

    def strict(self, shared=True):
        config = _config(shared=shared)
        return replace(
            config,
            redis_url="redis://test.invalid",
            server=replace(
                config.server, redis_namespace=self.namespace, redis_registration="join"
            ),
        )

    async def initialize(self, config):
        with patch.object(RedisQuota, "from_url", return_value=self.gateway(self.store)):
            return await init_domain(config)

    async def test_strict_fleet_join_never_resets_membership_or_drain(self):
        config = self.strict()
        gateway = self.coordination(self.left, config)
        await gateway.start()
        self.assertEqual(gateway.blocked("east"), "domain_uninitialized")
        self.assertFalse(await self.store.exists(self.key))
        self.assertFalse(await self.store.exists(f"{self.namespace}:fleet:members"))
        boot = await self.initialize(config)
        self.assertTrue(boot["created"])
        state = await gateway.operate()
        self.assertEqual(state["domain_id"], boot["domain_id"])
        attempt = await gateway.store.reserve("east", 7)
        state = await gateway.operate(
            "drain", "east", owner="maintenance-owner", revision=state["revision"]
        )
        again = await self.initialize(config)
        self.assertFalse(again["created"])
        self.assertEqual(again["revision"], state["revision"])
        self.assertEqual(await gateway.operate(), state)
        changed = replace(config, pools=(replace(config.pools[0], slots=99), config.pools[1]))
        await self.rejected(self.initialize(changed), "fleet_mismatch", 409)
        self.assertEqual(await gateway.operate(), state)
        self.assertTrue(await attempt.release())

    async def test_concurrent_bootstraps_create_once(self):
        config = self.strict()
        with patch.object(RedisQuota, "from_url", side_effect=(self.left, self.right)):
            a, b = await asyncio.gather(init_domain(config), init_domain(config))
        self.assertCountEqual([a["created"], b["created"]], [True, False])
        self.assertEqual(a["domain_id"], b["domain_id"])
        self.assertEqual(a["revision"], b["revision"])

    async def test_invalid_tokenizer_cannot_pin_a_broken_domain(self):
        config = self.strict()
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "tokenizer.json"
            invalid.write_bytes(b"this is not a tokenizer")
            model = replace(config.models["chat"], tokenizer_file=invalid)
            with self.assertRaises(ValueError):
                await self.initialize(replace(config, models=dict(config.models, chat=model)))
        self.assertIsNone(await self.store.get(self.key))

    async def test_strict_quota_join_preserves_rpm_and_fences_after_recreation(self):
        config = self.strict(shared=False)
        self.left.configure(config)

        def no_op():
            pass

        await self.left.start(no_op)
        self.assertEqual(self.left.policy_error, "domain_uninitialized")
        await self.rejected(self.left.acquire("team", 1, **_LIMITS), "domain_uninitialized", 503)
        self.assertIsNone(await self.store.get(self.key))
        boot = await self.initialize(config)
        await self.left._refresh_policy(no_op)
        await (await self.left.acquire("team", 1, **_LIMITS)).release()
        again = await self.initialize(config)
        self.assertFalse(again["created"])
        self.assertEqual(boot["domain_id"], again["domain_id"])
        await self.rejected(self.left.acquire("team", 1, **_LIMITS), "rpm_limit")
        # Simulate partial and total loss inside this disposable namespace only.
        await self.store.unlink(self.key)
        await self.rejected(self.initialize(config), "domain_incomplete", 503)
        await self.store.unlink(*self.left._account_keys(self.namespace, "team"))
        fresh = await self.initialize(config)
        self.assertNotEqual(boot["domain_id"], fresh["domain_id"])
        await self.rejected(self.left.acquire("team", 1, **_LIMITS), "domain_changed", 503)
        await self.left._refresh_policy(no_op)
        self.assertEqual(self.left.policy_error, "domain_changed")
        self.right.configure(config)
        await self.right.start(no_op)
        self.assertEqual(self.right.snapshot()["domain_id"], fresh["domain_id"])
        await (await self.right.acquire("team", 1, **_LIMITS)).release()

    async def test_strict_fleet_replacement_epoch_invalidates_old_gateway(self):
        config = self.strict()
        initial = await self.initialize(config)
        old = self.coordination(self.left, config)
        await old.start()
        await self.store.unlink(
            self.key, f"{self.namespace}:fleet:members", f"{self.namespace}:fleet:versions"
        )
        await self.rejected(old.operate(), "domain_uninitialized", 503)
        cold = self.coordination(self.right, config)
        await cold.start()
        self.assertEqual(cold.blocked("east"), "domain_uninitialized")
        fresh = await self.initialize(config)
        self.assertNotEqual(initial["domain_id"], fresh["domain_id"])
        await self.rejected(old.operate(), "domain_changed", 503)
        await self.rejected(old.store.reserve("east", 1), "domain_changed", 503)
        self.assertEqual((await cold.operate())["domain_id"], fresh["domain_id"])
        await (await cold.store.reserve("east", 1)).release()

    async def test_auto_to_join_transition_preserves_domain(self):
        config = self.strict()
        auto = self.coordination(
            self.left, replace(config, server=replace(config.server, redis_registration="auto"))
        )
        strict = self.coordination(self.right, config)
        await auto.start()
        await strict.start()
        self.assertIsNone(strict.blocked("east"))
        self.assertEqual(auto.snapshot()["domain_id"], strict.snapshot()["domain_id"])

    async def test_resume_rejects_stale_health_and_keeps_cas_across_live_probe(self):
        config = _config()
        gateway, client = await self._app(config, self.left)
        peer = self.coordination(self.right, config)
        await peer.start()
        owner = "maintenance-owner"
        state = await peer.operate(
            "drain", "east", owner=owner, revision=peer.snapshot()["revision"]
        )
        path = "/admin/fleet/pools/east/resume"
        headers = {
            "Authorization": "Bearer " + config.admin_key,
            "If-Match": state["revision"],
            "X-Drain-Owner": owner,
        }
        later = monotonic() + config.server.stale_s + 1
        with patch("infer.platform.pools.monotonic", return_value=later):
            result = await client.post(path, headers=headers)
        self.assertEqual(result.status_code, 409)
        self.assertEqual(result.json()["error"]["code"], "pool_probe_stale")
        self.assertEqual(await peer.operate(), state)

        original = gateway.pools._read

        async def competing_change(*args):
            await peer.operate("drain", "west", owner=owner, revision=state["revision"])
            return await original(*args)

        with patch.object(gateway.pools, "_read", side_effect=competing_change):
            result = await client.post(path, headers=headers)
        self.assertEqual(result.status_code, 412)
        self.assertEqual(result.json()["error"]["code"], "stale_revision")
        current = await peer.operate()
        self.assertTrue(current["pools"]["west"]["draining"])
        self.assertEqual(current["pools"]["east"], state["pools"]["east"])

    async def test_http_drift_cannot_bypass_tool_restrictions_or_rpm(self):
        team = replace(_TEAM, tpm=1000)
        _, valid = await self._app(_config(team=team), self.left)
        self.assertEqual((await valid.get("/readyz")).status_code, 200)
        self.assertEqual((await valid.post(_CHAT, json=_TOOL_REQUEST)).status_code, 422)
        self.assertEqual((await valid.post(_CHAT, json=_REQUEST)).status_code, 200)
        self.assertEqual((await valid.post(_CHAT, json=_REQUEST)).status_code, 429)
        for config, body in (
            (_config(team=team, contract=None), _TOOL_REQUEST),
            (_config(team=replace(team, rpm=20)), _REQUEST),
        ):
            gateway, denied = await self._app(config, self.gateway(self.store))
            self.assertEqual((await denied.get("/readyz")).status_code, 503)
            self.assertEqual((await denied.post(_CHAT, json=body)).status_code, 503)
            self.assertEqual(gateway.status()["fleet"]["error"], "policy_mismatch")

    async def test_http_quota_only_gateway_rejects_higher_unauthorized_rpm(self):
        team = replace(_TEAM, tpm=1000)
        _, valid = await self._app(_config(shared=False, team=team), self.left)
        gateway, denied = await self._app(
            _config(shared=False, team=replace(team, rpm=20)), self.right
        )
        self.assertEqual((await valid.post(_CHAT, json=_REQUEST)).status_code, 200)
        self.assertEqual((await denied.get("/readyz")).status_code, 503)
        self.assertEqual((await denied.post(_CHAT, json=_REQUEST)).status_code, 503)
        self.assertEqual(gateway.status()["quota"]["policy_error"], "policy_mismatch")

    async def test_matching_credentials_can_rotate_without_resetting_usage(self):
        config = _config()
        first = self.coordination(self.left, config)
        second = self.coordination(self.right, _other_host(config))
        await first.start()
        await second.start()
        for field in ("revision", "domain_id"):
            self.assertIsNotNone(first.snapshot()[field])
            self.assertEqual(first.snapshot()[field], second.snapshot()[field])
        record = await self.store.get(self.key)
        self.assertRegex(record, rb"^v1:[0-9a-f]{64}\|[0-9a-f]{32}$")
        await (await self.left.acquire("team", 10, **_LIMITS)).release(2)
        await self.rejected(self.right.acquire("team", 5, **_LIMITS), "rpm_limit")
        await self.rejected(self.right.acquire("team", 1, rpm=20), "policy_mismatch", 503)

    async def test_fleet_blocks_all_aliases_for_drift_without_overwriting(self):
        valid = self.coordination(self.left, _config())
        await valid.start()
        before = await valid.operate()
        original = await self.store.get(self.key)
        for changed in (
            _config(contract=None),
            _config(team=replace(_TEAM, rpm=20)),
            _config(team=replace(_TEAM, models=("chat",))),
        ):
            denied = self.coordination(self.gateway(self.store), changed)
            await denied.start()
            self.assertEqual(denied.snapshot()["error"], "policy_mismatch")
            self.assertEqual(denied.blocked("east"), "policy_mismatch")
            self.assertEqual(denied.blocked("west"), "policy_mismatch")
            self.assertIsNone(denied.snapshot()["domain_id"])
            await self.rejected(denied.operate(), "policy_mismatch", 409)
        self.assertEqual(before, await valid.operate())
        self.assertEqual(original, await self.store.get(self.key))

    async def test_competing_modes_cannot_initialize_separate_policies(self):
        fleet = self.coordination(self.left, _config())
        self.right.configure(_config(shared=False))
        await asyncio.gather(fleet.start(), self.right.start(lambda: None))
        self.assertCountEqual(
            [fleet.snapshot()["error"], self.right.policy_error], [None, "policy_mismatch"]
        )
        winner, loser = (
            (self.right, self.left)
            if self.right.policy_error is None
            else (self.left, self.right)
        )
        await self.rejected(loser.acquire("team", 1, **_LIMITS), "policy_mismatch", 503)
        await (await winner.acquire("team", 1, **_LIMITS)).release()

    async def test_quota_only_policy_recovers_connectivity_but_not_configuration_drift(self):
        self.left.configure(_config(shared=False))
        self.right.configure(_config(shared=False, team=replace(_TEAM, rpm=20)))
        self.faults.disconnected = True
        notifications = []

        def notify():
            notifications.append(self.left.policy_error)

        await self.left.start(notify)
        self.assertEqual(notifications, ["quota_unavailable"])
        self.faults.disconnected = False
        await self.left._refresh_policy(notify)
        self.assertEqual(notifications, ["quota_unavailable", None])
        await self.right.start(lambda: None)
        self.assertEqual(self.right.policy_error, "policy_mismatch")
        await self.rejected(self.right.acquire("team", 5, rpm=20), "policy_mismatch", 503)
        await (await self.left.acquire("team", 5, **_LIMITS)).release()
        # A rejected or previously joined process must not silently bootstrap
        # over lost metadata. The key belongs to this test's unique namespace.
        await self.store.unlink(self.key)
        await self.right._refresh_policy(lambda: None)
        await self.left._refresh_policy(notify)
        self.assertIsNone(await self.store.get(self.key))
        self.assertEqual(self.left.policy_error, "domain_uninitialized")

    async def test_dispatch_and_renewal_recheck_even_before_poll(self):
        gateway = self.coordination(self.left, _config())
        await gateway.start()
        usage = await self.left.acquire("team", 5, **_LIMITS)
        attempt = await gateway.store.reserve("east", 5)
        await self.store.set(self.key, "foreign-policy")
        await self.rejected(gateway.store.reserve("east", 1), "policy_mismatch", 503)
        await self.rejected(self.left.acquire("team", 1, **_LIMITS), "policy_mismatch", 503)
        self.assertFalse(await attempt.renew())
        self.assertFalse(await usage.renew())
        await self.rejected(gateway.operate(), "policy_mismatch", 409)
        self.assertEqual(gateway.blocked("west"), "policy_mismatch")
        await attempt.release()
        await usage.release()
        self.assertEqual(await self.store.get(self.key), b"foreign-policy")
