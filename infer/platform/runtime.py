"""Loop-local gateway state, atomic pool discovery and guarded operator operations."""

from __future__ import annotations

import asyncio
import secrets
from contextlib import suppress
from dataclasses import replace

import httpx

from .admission import Admission
from .compat import describe, mismatch
from .config import Config, load_config
from .coordination import Coordination
from .observe import Observer
from .pools import Registry
from .quota import RedisQuota
from .routing import Routes


class ControlError(Exception):
    def __init__(self, status, code):
        self.status = status
        self.code = code
        super().__init__(code)


async def _drop_cookies(request):
    # A pool may serve many tenants. Never reuse an upstream Set-Cookie on their behalf.
    request.headers.pop("cookie", None)


def http_client(server) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=server.request_timeout_s,
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=server.max_connections),
        headers={"Accept-Encoding": "identity"},
        event_hooks={"request": [_drop_cookies]},
    )


class Runtime:
    def __init__(self, config: Config, routes: Routes, *, client=None, probes=None):
        self.config = config
        self.routes = routes
        server = config.server
        self.client = client or http_client(server)
        self.probes = probes or http_client(server)
        self.observer = Observer(log_dir=server.log_dir, otlp_endpoint=server.otlp_endpoint)
        self.admission = Admission(server.max_queue, server.queue_timeout_s)
        self.quota = (
            RedisQuota.from_url(
                config.redis_url,
                namespace=server.redis_namespace,
                lease_s=server.redis_lease_s,
                timeout_s=server.redis_timeout_s,
            )
            if config.redis_url
            else None
        )
        self.draining = False
        self.chat_connections = 0
        self.connection_rejections = 0
        self.owners: dict[str, str] = {}
        self.session_salt = secrets.token_bytes(32)
        # Distinguish direct process endpoints even across reloads and local drains.
        self.instance_id = secrets.token_hex(16)
        self.revision = secrets.token_hex(16)
        self.reload_error = None
        self.reload_failures = 0
        self._watcher = None
        self._reloading = asyncio.Lock()
        self.pools = Registry(
            self.probes,
            probe_interval_s=server.probe_interval_s,
            probe_timeout_s=server.probe_timeout_s,
            failure_threshold=server.failure_threshold,
            recovery_threshold=server.recovery_threshold,
            cooldown_s=server.cooldown_s,
            on_change=self._refresh,
        )
        self.fleet = (
            Coordination(self.quota, config, self._eligibility) if server.shared_pools else None
        )
        if self.quota and not self.fleet:
            self.quota.configure(config)
        self.pools.replace(list(config.pools))
        self._eligibility()

    def _eligibility(self):
        blocked = {}
        for pool in self.config.pools:
            reason = mismatch(self.config.models[pool.model], pool)
            if not reason and self.fleet:
                reason = self.fleet.blocked(pool.id)
            if not reason and self.quota and not self.fleet:
                reason = self.quota.policy_error
            if reason:
                blocked[pool.id] = reason
        self.pools.set_blocks(blocked)

    def _refresh(self):
        for model in self.config.models:
            limits = (0, 0) if self.draining else self.pools.admission_capacity(model)
            self.admission.set_capacity(model, *limits)

    async def start(self):
        await self.pools.start()
        if self.fleet:
            await self.fleet.start()
        elif self.quota:
            await self.quota.start(self._eligibility)
        if self.config.server.catalog_dir:
            self._watcher = asyncio.create_task(self._watch(), name="catalog")

    async def _watch(self):
        while True:
            await asyncio.sleep(self.config.server.reload_interval_s)
            with suppress(ControlError):
                await self.reload()

    async def close(self):
        self.draining = True
        if self._watcher:
            self._watcher.cancel()
            with suppress(asyncio.CancelledError):
                await self._watcher
        await self.admission.close()
        await self.pools.close()
        if self.fleet:
            await self.fleet.close()
        if self.quota:
            await self.quota.close()
        await asyncio.gather(self.client.aclose(), self.probes.aclose(), self.observer.close())

    @property
    def ready_by_model(self):
        return {
            alias: not self.draining and self.pools.capacity(alias)[0] > 0
            for alias in self.config.models
        }

    @property
    def ready(self):
        check = all if self.config.server.ready_policy == "all" else any
        return check(self.ready_by_model.values())

    def snapshot(self):
        pools = self.pools.status()
        for spec in self.config.pools:
            pools[spec.id]["capabilities"] = describe(self.config.models[spec.model], spec)
        for key, pool in pools.items():
            pool["drain_owner"] = self.owners.get(key)
            probe_age = pool["probe_age_s"]
            pool["probe_fresh"] = (
                probe_age is not None and probe_age <= self.config.server.stale_s
            )
            age = pool["metrics_age_s"]
            pool["metrics_fresh"] = age is not None and age <= self.config.server.stale_s
        admission = self.admission.snapshot()
        admission["chat_connections"] = self.chat_connections
        admission["rejected"]["gateway_busy"] = self.connection_rejections
        quota = self.quota.snapshot() if self.quota else None
        if quota:
            for reason, count in quota["rejected"].items():
                admission["rejected"][reason] = admission["rejected"].get(reason, 0) + count
        self.observer.snapshot(
            admission=admission,
            pools=pools,
            ready=self.ready,
            draining=self.draining,
            ready_by_model=self.ready_by_model,
            fleet=self.fleet.snapshot() if self.fleet else None,
            catalog_enabled=bool(self.config.server.catalog_dir),
            reload_failures=self.reload_failures,
            reload_error=self.reload_error,
            quota=quota,
        )
        return pools, admission

    def status(self):
        pools, admission = self.snapshot()
        return {
            "instance_id": self.instance_id,
            "revision": self.revision,
            "shared_pools": self.config.server.shared_pools,
            "fleet": self.fleet.snapshot() if self.fleet else None,
            "ready": self.ready,
            "ready_policy": self.config.server.ready_policy,
            "ready_by_model": self.ready_by_model,
            "draining": self.draining,
            "strategy": self.config.server.strategy,
            "effective_strategy": {
                alias: "load-aware"
                if self.config.server.strategy == "token-aware"
                and alias not in self.routes.estimators
                else self.config.server.strategy
                for alias in self.config.models
            },
            "tokenizers": sorted(self.routes.estimators),
            "reload_error": self.reload_error,
            "reload_failures": self.reload_failures,
            "pools": pools,
            "admission": admission,
            "observation": self.observer.summary(),
            "quota": self.quota.snapshot() if self.quota else None,
        }

    def _check_revision(self, if_match):
        if if_match is not None and if_match != f'"{self.revision}"':
            raise ControlError(412, "stale_revision")

    def change(self, draining: bool, *, pool_id=None, owner=None, if_match=None):
        self._check_revision(if_match)
        if pool_id is None:
            if owner:
                raise ControlError(400, "owner_requires_pool")
            if self.draining == draining:
                return
            self.draining = draining
            self._refresh()
        else:
            state = self.pools.status().get(pool_id)
            if state is None:
                raise ControlError(404, "unknown_pool")
            if state["draining"] and self.owners.get(pool_id) != owner:
                raise ControlError(409, "drain_owner_mismatch")
            if state["draining"] == draining:
                return
            if draining:
                self.pools.drain(pool_id)
                if owner:
                    self.owners[pool_id] = owner
            else:
                self.pools.resume(pool_id)
                self.owners.pop(pool_id, None)
        self.revision = secrets.token_hex(16)

    async def reload(self, if_match=None):
        def compatible_aliases(cfg):
            return {p.model for p in cfg.pools if not mismatch(cfg.models[p.model], p)}

        async with self._reloading:
            self._check_revision(if_match)
            try:
                next_config = await asyncio.to_thread(load_config, self.config.path)
                self._check_revision(if_match)
                if replace(self.config, pools=next_config.pools) != next_config:
                    raise ValueError("Non-pool fields require a restart")
                if self.config.pools != next_config.pools:
                    if self.fleet:
                        raise ValueError("Shared pools require a coordinated rolling upgrade")
                    if compatible_aliases(self.config) - compatible_aliases(next_config):
                        raise ValueError("Cannot remove the last compatible pool of a model")
                    after = {p.id: p for p in next_config.pools}
                    status = self.pools.status()
                    for spec in self.config.pools:
                        state = status[spec.id]
                        new = after.get(spec.id)
                        if state["in_flight"] and not spec.same_backend(new):
                            raise ValueError("Wait for outstanding calls before retiring a pool")
                        if (
                            state["draining"]
                            and spec != new
                            and (new is not None or spec.id in self.owners)
                        ):
                            raise ValueError("Drained pool is protected")
                    # Publish without any await. Existing tickets stay on their old generation.
                    self.pools.replace(list(next_config.pools))
                    self.routes.update(next_config)
                    self.config = next_config
                    self._eligibility()
                    self.revision = secrets.token_hex(16)
                self.reload_error = None
            except (ValueError, OSError, RecursionError):
                self.reload_failures += 1
                self.reload_error = "invalid_or_incompatible_config"
                raise ControlError(409, self.reload_error) from None
