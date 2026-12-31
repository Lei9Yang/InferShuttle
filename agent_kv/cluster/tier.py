"""vLLM 0.35 tier adapter. Only the existing primary owns CPU pages and leases."""

import hashlib
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass

from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from agent_kv.admission import admit
from infer.config import LOOPBACK

from .directory import ATTEMPT_S
from .rpc import RankEndpoint
from .worker import MARKER

MAX_OFFER_BLOCKS = 1024


def only(envelope, prefix):
    if envelope is None:
        return None
    actions = [a for a in envelope.actions if a.action_type.startswith(prefix)]
    if not actions:
        return None
    return KvHintsEnvelope(
        protocol_version=envelope.protocol_version,
        message_id=envelope.message_id,
        actions=actions,
    )


@dataclass
class Observation:
    request: str | None
    lease: str | None
    fetch: int
    lease_fetch: int = 0
    loaded: int = 0
    promoted: int = 0
    skipped: int = 0


class Rank:
    """Observe actual completions, not routing decisions. All operations use manager.lock."""

    def __init__(self, manager, rank, fraction, tokens_per_page, audit=None):
        self.audit = audit
        self.manager = manager
        self.primary = manager.primary_tier
        self.retention = self.primary._retention
        self.rank = rank
        self.tokens_per_page = tokens_per_page
        self.prefixes = {}
        self.quota = int(self.primary._num_chunks * fraction)
        self.boot = secrets.token_hex(12)
        self.receipts = OrderedDict()
        self.cancelled = OrderedDict()
        self.releases = 0
        self.renewals = 0

    def _prune(self):
        live = self.retention._leases
        if len(self.prefixes) > max(16, 2 * len(live)):
            self.prefixes = {k: v for k, v in self.prefixes.items() if k in live}
        now = time.monotonic()
        while self.cancelled and next(iter(self.cancelled.values())) <= now:
            self.cancelled.popitem(last=False)
        while self.receipts and next(iter(self.receipts.values()))[0] <= now:
            self.receipts.popitem(last=False)

    def _apply(self, lease, ttl=None, keys=()):
        """Native retention only, never a synthetic generation or a manual unpin."""
        seq = secrets.token_hex(16)
        payload = dict(lease_id=lease)
        action = "cpu.release"
        if ttl is not None:
            payload.update(ttl_s=ttl)
            action = "cpu.retain"
        hints = KvHintsEnvelope(
            protocol_version="0.1",
            message_id=seq,
            actions=[
                KvHintAction(
                    action_id=seq, action_type=action, action_version="1.0", payload=payload
                )
            ],
        )
        ctx = ReqContext(req_id="di-control-" + seq, kv_hints=hints)
        self.retention.on_new_request(ctx)
        if ttl is not None:
            self.retention.on_request_finished(ctx, keys)

    def prefix(self, ctx):
        """GPU hits may never enter CPU access records. Use vLLM's actual prompt keys.

        The full-attention single group has exactly one key at each block boundary.
        Cover through the first missing page. In-flight writes are checked again
        when the controller reads the receipt.
        """
        n = self.tokens_per_page
        limit = ctx.num_prompt_tokens
        positions = {end: key for key, end in ctx._offload_key_positions.items()}
        result = []
        for end in range(n, (len(positions) + 1) * n, n):
            if limit is not None and end > limit:
                break
            key = positions.get(end)
            if key is None or self.primary._policy.get(key) is None:
                break
            result.append(key)
        return tuple(result)

    def _status(self, lease):
        state = self.retention._leases.get(lease)
        rows = (
            [r for k in state.keys if (r := self.primary._policy.get(k)) is not None]
            if state
            else []
        )
        ready = sum(row.is_ready for row in rows)
        usable = 0
        if state:
            for key in self.prefixes.get(lease, ()):
                page = self.primary._policy.get(key)
                if key not in state.keys or page is None or not page.is_ready:
                    break
                usable += 1
        return dict(
            usable=usable,
            alive=bool(state),
            resident=ready,
            writing=len(rows) - ready,
            remaining_s=max(0.0, state.expires_at - time.monotonic()) if state else 0.0,
        )

    def command(self, action, *, request=None, lease=None, boot=None, ttl=None):
        if not self.manager.lock.acquire(timeout=0.02 if action == "offer" else 0.8):
            raise TimeoutError("Scheduler busy")
        try:
            self._prune()
            self.retention.sweep_expired()
            identity = dict(rank=self.rank, boot=self.boot)
            if action == "health":
                return dict(
                    **identity,
                    reachable=True,
                    leases=len(self.retention._leases),
                    releases=self.releases,
                    renewals=self.renewals,
                    slots=self.primary._num_chunks,
                    writing=self.primary._num_write_pending_chunks,
                    quota=self.quota,
                )
            if action == "receipt":
                record = self.receipts.get(request)
                if record is None:
                    return dict(found=False)
                info = record[1]
                return dict(**identity, found=True, **info, **self._status(info["lease"]))
            if not isinstance(lease, str) or not lease.startswith(("di.reserve.", "di.soft.")):
                raise ValueError("Not a cluster lease")
            if boot and boot != self.boot:
                # Restarted manager has no lease from the previous incarnation.
                return dict(
                    alive=False,
                    renewed=False,
                    usable=0,
                    resident=0,
                    released=True,
                    restarted=True,
                )
            state = self._status(lease)
            if action == "offer":
                if boot != self.boot or not state["usable"]:
                    return {}
                # Use KVCR's codec. No block addresses or page contents exit this manager.
                adapter = self.manager.secondary_tiers[0]._key_adapter
                keys = self.prefixes[lease][: min(state["usable"], MAX_OFFER_BLOCKS)]
                hashes = [
                    adapter.encode_to_router(adapter.decode_from_framework(k)) for k in keys
                ]
                if not all(type(h) is int and 0 <= h < 2**64 for h in hashes):
                    return {}
                return dict(**identity, remaining_s=state["remaining_s"], hashes=hashes)
            if action == "release":
                if not boot:  # Aborted while the serving rank was still unknown.
                    self.cancelled[lease] = time.monotonic() + ATTEMPT_S
                    self.cancelled.move_to_end(lease)
                self._apply(lease)
                self.prefixes.pop(lease, None)
                self.releases += int(state["alive"])
                return dict(released=lease not in self.retention._leases)
            if action not in ("inspect", "renew"):
                raise ValueError("Unknown control")
            renewed = False
            if action == "renew" and state["usable"]:
                keys = tuple(self.retention._leases[lease].keys)
                self._apply(lease, ttl, keys)
                self.renewals += 1
                renewed = True
            return dict(**self._status(lease), renewed=renewed)
        finally:
            self.manager.lock.release()

    def start(self, ctx):
        self._prune()
        env = ctx.kv_hints
        if ctx.get_state(Observation) is not None:
            return
        actions = env.actions if env is not None else ()
        tag = next((a for a in actions if a.action_type == MARKER), None)
        if tag is None and not self.audit:
            return
        count = sum(
            len(a.payload.get("block_hashes", ())) for a in actions if a.action_type == "kv.fetch"
        )
        if tag is not None:
            ctx.set_state(
                Observation(tag.payload["request"], tag.payload["retain"] or None, count)
            )
        else:
            # Observability only. No signed marker or retention is created for ordinary traffic.
            ctx.set_state(Observation(None, None, count))

    def finish(self, ctx):
        obs = ctx.get_state(Observation)
        if not obs:
            return
        if obs.lease in self.cancelled:
            self._apply(obs.lease)
        info = dict(
            lease=obs.lease,
            ref=hashlib.sha256(ctx.req_id.encode()).hexdigest()[:16],
            fetch=obs.fetch,
            lease_fetch=obs.lease_fetch,
            loaded=obs.loaded,
            promoted=obs.promoted,
            skipped=obs.skipped,
        )
        if self.audit:
            from agent_kv.spec import log_event

            log_event(
                self.audit,
                "route",
                rank=self.rank,
                managed=obs.request is not None,
                **{k: v for k, v in info.items() if k != "lease"},
            )
        if obs.request is None:
            return
        self.receipts[obs.request] = (time.monotonic() + ATTEMPT_S, info)
        self.receipts.move_to_end(obs.request)
        if len(self.receipts) > 16384:
            self.receipts.popitem(last=False)

    def select(self, keys, ctx):
        primary = self.primary
        if not self.quota or not self.retention._leases:
            return keys
        self.retention.sweep_expired()
        if not any(k.startswith("di.reserve.") for k in self.retention._leases):
            return keys
        # Do not silently upgrade a native soft lease when modes are mixed.
        leases = self.retention._key_to_leases
        protected = (
            k for k, ids in leases.items() if any(n.startswith("di.reserve.") for n in ids)
        )
        original = list(keys)
        selected = admit(
            original,
            lookup=primary._policy.get,
            leased=protected,
            available=primary._get_num_free_chunks() + primary._num_evictable_cache_chunks,
            quota=self.quota,
            position=ctx.get_offload_key_position,
        )
        obs = ctx.get_state(Observation)
        if obs:
            obs.skipped += len(original) - len(selected)
        return selected


def peer_hint(env, obs, rank, ports):
    """A missing hint can be filled, never redirected or combined with a native hint."""
    native = only(env, "kv.")
    if native or not obs or not obs.request or not ports:
        return native
    tag = next(a for a in env.actions if a.action_type == MARKER)
    offer = tag.payload.get("offer") or {}
    src, hashes = offer.get("rank"), offer.get("hashes")
    if (
        type(src) is not int
        or src == rank
        or not 0 <= src < len(ports)
        or not isinstance(hashes, list)
        or not 0 < len(hashes) <= MAX_OFFER_BLOCKS
        or not all(type(h) is int and 0 <= h < 2**64 for h in hashes)
        or len(set(hashes)) != len(hashes)
    ):
        return None
    # Source address always comes from the deployment. KVCR still matches
    # each local lookup key and owns the pin, transfer and release.
    obs.fetch = obs.lease_fetch = len(hashes)
    return KvHintsEnvelope(
        protocol_version=env.protocol_version,
        message_id=env.message_id,
        actions=[
            KvHintAction(
                action_type="kv.fetch",
                action_id="di." + obs.request + ".fetch",
                action_version="1.0",
                payload={
                    "source_control_endpoint": f"tcp://{LOOPBACK}:{ports[src]}",
                    "block_hashes": hashes,
                },
            )
        ],
    )


def attach(manager, rank, fraction, root, tokens_per_page=64, ports=(), audit=None):
    """Decorate only this spec's instances. Keep native tiering, locks, mmap and transfer code."""
    local = Rank(manager, rank, fraction, tokens_per_page, audit)
    primary = manager.primary_tier
    (kvcr,) = manager.secondary_tiers
    p_start, p_finish = primary.on_new_request, primary.on_request_finished
    p_store, p_load = primary.prepare_store, primary.prepare_load
    kv_start = kvcr.on_new_request
    grant = local.retention.on_request_finished
    shutdown = manager.shutdown

    def kv_only(ctx):
        previous = ctx.kv_hints
        try:
            local.start(ctx)
            ctx.kv_hints = peer_hint(previous, ctx.get_state(Observation), rank, ports)
            return kv_start(ctx)
        finally:
            ctx.kv_hints = previous

    def on_start(ctx):
        local.start(ctx)
        original = ctx.kv_hints
        try:
            obs = ctx.get_state(Observation)
            ctx.kv_hints = only(original, "cpu.")
            if obs and obs.lease in local.cancelled:
                ctx.kv_hints = None
            return p_start(ctx)
        finally:
            ctx.kv_hints = original

    def grant_prefix(ctx, keys):
        obs = ctx.get_state(Observation)
        if not obs or not obs.lease or obs.lease in local.cancelled:
            return grant(ctx, keys)
        prefix = local.prefix(ctx)
        grant(ctx, prefix)
        if obs.lease in local.retention._leases:
            local.prefixes[obs.lease] = prefix

    def on_finish(ctx):
        p_finish(ctx)
        local.finish(ctx)

    def prepare_store(keys, req_context, *, trigger):
        # GPU -> primary only. Never throttle a KVCR promotion or a pinned peer read.
        return p_store(local.select(keys, req_context), req_context, trigger=trigger)

    def prepare_load(keys, req_context):
        result = p_load(keys, req_context)
        obs = req_context.get_state(Observation)
        if obs:
            sources = manager._request_load_sources.get(req_context.req_id, {})
            obs.loaded += len(keys)
            obs.promoted += sum(k in sources for k in keys)
        return result

    endpoint = RankEndpoint(root, rank, local.command)

    def close():
        endpoint.close()
        shutdown()

    kvcr.on_new_request = kv_only
    primary.on_new_request = on_start
    local.retention.on_request_finished = grant_prefix
    primary.on_request_finished = on_finish
    primary.prepare_store = prepare_store
    primary.prepare_load = prepare_load
    manager.shutdown = close
    return local


class AgentTieringSpec(TieringOffloadingSpec):
    def get_manager(self):
        if self._manager is not None:
            return self._manager
        cfg = self.config
        rank = cfg.parallel.data_parallel_rank_local
        fraction = float(self.extra_config["agent_reserve_fraction"])
        # For dense models vLLM reconfigures each independent EngineCore to
        # data_parallel_size=1. The original local index and KVCR's ordered
        # control ports still agree on the full local deployment.
        if [tier["type"] for tier in self.secondary_tier_configs] != ["kvcr"]:
            raise ValueError("Expected exactly one KVCR tier")
        ports = self.secondary_tier_configs[0].get("control_ports") or []
        if (
            rank is None
            or not 2 <= len(ports) <= 4
            or len(ports) != len(set(ports))
            or not 0 <= rank < len(ports)
            or cfg.parallel.data_parallel_index != rank
            or cfg.parallel.world_size != 1
            or len(cfg.groups) != 1
            or self.eviction_policy != "lru"
            or self.blocks_per_chunk != 1
            or cfg.model.dtype != "bfloat16"
            or cfg.groups[0].sliding_window_size_in_chunks is not None
            or not 0 <= fraction < 1
        ):
            raise ValueError(
                "Expected local DP with TP1 BF16, full attention, LRU and one KVCR tier"
            )
        manager = super().get_manager()
        try:
            self.agent_rank = attach(
                manager,
                rank,
                fraction,
                self.extra_config["agent_ipc_dir"],
                cfg.groups[0].tokens_per_block,
                ports,
                self.extra_config.get("agent_rank_audit"),
            )
        except Exception:
            manager.shutdown()
            raise
        return manager
