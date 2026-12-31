"""Turn fencing and bounded, worker-local KV retention. No engine imports at startup."""

import hashlib
import json
import math
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, replace


def _scope(*parts):
    if not all(isinstance(v, str) and 0 < len(v) <= 256 for v in parts):
        raise ValueError("Expected non-empty tenant, session and branch strings")
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _ids(values):
    if isinstance(values, str):
        raise ValueError("Expected a sequence of tool call IDs")
    ids = tuple(values)
    if not all(isinstance(i, str) and i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Tool call IDs must be nonempty and unique")
    return frozenset(ids)


@dataclass(frozen=True)
class Turn:
    request_id: str
    session_id: str
    cache_salt: str
    index: int
    retain: str | None
    ttl_s: float
    release: tuple[str, ...]

    def actions(self):
        actions = []
        for key in self.release:
            actions.append(("cpu.release", {"lease_id": key}))
        if self.retain:
            actions.append(("cpu.retain", {"lease_id": self.retain, "ttl_s": self.ttl_s}))
        return [
            dict(
                action_id=f"di.{self.request_id}.{i}",
                action_type=kind,
                action_version="1.0",
                payload=payload,
            )
            for i, (kind, payload) in enumerate(actions)
        ]

    def hints(self, existing=None):
        """Append internally generated actions without dropping Dynamo's kv.fetch."""
        actions = self.actions()
        if not actions:
            return existing
        from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

        if existing is not None and existing.protocol_version != "0.1":
            raise ValueError("Incompatible KV hint protocol")
        return KvHintsEnvelope(
            protocol_version="0.1",
            message_id=existing.message_id if existing is not None else self.request_id,
            actions=[
                *(existing.actions if existing is not None else []),
                *(KvHintAction(**a) for a in actions),
            ],
        )


class AgentKV:
    """One trusted executor and one event loop per worker.

    A cancelled task cannot issue another inference. Piggyback its idempotent
    release on the next request to this worker. If there is no traffic, vLLM's
    own TTL is the backstop. A failed carrier leaves its releases queued.
    """

    def __init__(self, *, ttl_s=30.0, protect=False, max_pending=256, clock=time.monotonic):
        if isinstance(ttl_s, bool) or not math.isfinite(ttl_s) or not 0 < ttl_s <= 3600:
            raise ValueError("Expected 0 < ttl_s <= 3600")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be positive")
        self.ttl_s = float(ttl_s)
        self.protect = protect
        self.clock = clock
        self.max_pending = max_pending
        self._pending = OrderedDict()
        self.dropped_releases = 0

    def session(self, tenant, name, branch="main"):
        return Session(self, _scope(tenant), _scope(tenant, name, branch))

    def _queue(self, lease):
        if lease is None:
            return
        self._pending[lease] = self.clock() + self.ttl_s
        self._pending.move_to_end(lease)
        while len(self._pending) > self.max_pending:
            self._pending.popitem(last=False)
            self.dropped_releases += 1

    def _batch(self):
        now = self.clock()
        while self._pending and next(iter(self._pending.values())) <= now:
            self._pending.popitem(last=False)
        return tuple(list(self._pending)[:16])


class Session:
    """Keep the object with the tool loop. Use a separate instance for a branch."""

    def __init__(self, owner, salt, session_id):
        self.owner = owner
        self.salt = salt
        self.session_id = session_id
        # A fresh incarnation fences delayed releases after a session restart.
        self._key = self._new_lease_id()
        self._lease = None
        self.turn = None
        self.waiting = frozenset()
        self.state = "ready"
        self.retried = False

    def _new_lease_id(self):
        prefix = "di.reserve" if self.owner.protect else "di.soft"
        return f"{prefix}.{self.session_id}.{secrets.token_hex(12)}"

    def begin(self, *, expect_tool=False, results=()):
        if self.state not in ("ready", "waiting"):
            raise RuntimeError(f"Cannot start a turn in state {self.state}")
        if _ids(results) != self.waiting:
            raise ValueError("Return all and only the outstanding tool call IDs")
        release = self.owner._batch()
        if expect_tool:
            self._lease = self._key
        elif self._lease:
            release = (*release, self._lease)
        self.turn = Turn(
            secrets.token_hex(16),
            self.session_id,
            self.salt,
            self.turn.index + 1 if self.turn else 1,
            self._lease if expect_tool else None,
            self.owner.ttl_s,
            release,
        )
        self.state = "running"
        self.waiting = frozenset()
        return self.turn

    def retry_cold(self, turn):
        """Retry one rejected model response before executing its tool, once per session.

        Only a trusted caller can decide that an output violates a contract.
        Keep the logical turn and affinity, rotate the prefix namespace for the
        rest of the session and never reissue a tool or an earlier side effect.
        The previous request must already have finished at the engine.
        """
        if self.state != "running" or self.turn is not turn or self.retried:
            raise RuntimeError("Cold retry is stale or already used")
        self.retried = True
        release = turn.release
        if self._lease:
            self.owner._queue(self._lease)
            if self._lease not in release:
                release = (*release, self._lease)
        self.salt = _scope(self.salt, self.session_id, secrets.token_hex(16))
        self._key = self._new_lease_id()
        self._lease = self._key if turn.retain else None
        self.turn = replace(
            turn,
            request_id=secrets.token_hex(16),
            cache_salt=self.salt,
            retain=self._lease,
            release=release,
        )
        return self.turn

    def finish(self, turn, *, calls=()):
        if self.state != "running" or turn is not self.turn:
            raise RuntimeError("Stale completion")
        self.waiting = _ids(calls)
        for lease in turn.release:
            self.owner._pending.pop(lease, None)
            if lease == self._lease:
                self._lease = None
        if self.waiting:
            self.state = "waiting"
        else:
            self.owner._queue(self._lease)
            self._lease = None
            self.state = "closed"

    def cancel(self, turn):
        if self.state not in ("running", "waiting") or turn is not self.turn:
            raise RuntimeError("Stale cancellation")
        self.owner._queue(self._lease)
        self._lease = None
        self.waiting = frozenset()
        self.state = "cancelled"
