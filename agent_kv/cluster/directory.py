"""One authoritative coordinator per Dynamo deployment. No tensors or prompts here."""

import secrets
import threading
import time
from dataclasses import dataclass

from agent_kv.bridge import openai_options
from agent_kv.lifecycle import Turn, _ids, _scope

MODES = ("plain", "lease", "reserve")
ATTEMPT_S = 180
MAX_SESSIONS = 4096


@dataclass(frozen=True)
class Owner:
    rank: int
    boot: str
    lease: str


@dataclass
class Entry:
    sid: str
    salt: str
    ttl: float
    mode: str
    touched: float
    index: int = 0
    cursor: str = ""
    waiting: frozenset = frozenset()
    owner: Owner | None = None
    pending: Turn | None = None
    closed: bool = False
    last: dict | None = None
    allow_fetch: bool = True


def tool_ids(values):
    result = _ids(values)
    if len(result) > 64 or any(len(item) > 256 for item in result):
        raise ValueError("Too many tool IDs or ID too long")
    return result


class Directory:
    """The winner is the rank that actually served the validated turn.

    In-memory, scoped to one supervisor lifetime. Rank I/O never runs while the
    directory lock is held. On loss of the supervisor the engines' native TTLs
    remain authoritative. A new lease id for every attempt fences late releases.
    """

    def __init__(self, ranks, call, signing_key, *, clock=time.monotonic):
        if not 2 <= ranks <= 4 or len(signing_key) != 32:
            raise ValueError("Expected a cluster of 2-4 ranks and a fresh 32-byte key")
        self.ranks = range(ranks)
        self.call = call
        self.key = signing_key
        self.clock = clock
        self.entries = {}
        self.active = {}
        self.outbox = {}
        self.lock = threading.RLock()
        self.drain_lock = threading.Lock()

    def open(self, tenant, name, branch="main", mode="lease", ttl_s=30.0, allow_fetch=True):
        # A session can decline supplemental reads, never enable them deployment-wide.
        if type(allow_fetch) is not bool:
            raise ValueError("Expected a boolean for allow_fetch")
        if mode not in MODES or type(ttl_s) not in (int, float) or not 0 < ttl_s <= 3600:
            raise ValueError("Bad mode or TTL")
        sid = _scope(tenant, name, branch)
        with self.lock:
            if sid in self.active:
                raise ValueError("An executor already owns this live branch")
            if len(self.entries) >= MAX_SESSIONS:
                raise ValueError("Session capacity reached")
            handle = secrets.token_hex(20)
            self.entries[handle] = Entry(
                sid, _scope(tenant), float(ttl_s), mode, self.clock(), allow_fetch=allow_fetch
            )
            self.active[sid] = handle
            return {"handle": handle, "sid": sid}

    def _entry(self, handle):
        state = self.entries.get(handle)
        if state is None:
            raise ValueError("Unknown or expired handle")
        return state

    def begin(self, handle, cursor, results=(), expect_tool=False):
        returned = tool_ids(results)
        if type(expect_tool) is not bool:
            raise ValueError("Expected a boolean tool intention")
        with self.lock:
            s = self._entry(handle)
            if s.closed or s.pending or s.cursor != cursor:
                raise ValueError("Stale or overlapping turn")
            if returned != s.waiting:
                raise ValueError("Return exactly the outstanding tool results")
            if len(self.outbox) >= MAX_SESSIONS * 2:
                raise ValueError("Too many unconfirmed releases")
            rid = secrets.token_hex(16)
            lease = None
            if expect_tool and s.mode != "plain":
                policy = "reserve" if s.mode == "reserve" else "soft"
                lease = f"di.{policy}.{rid}"
            t = Turn(rid, s.sid, s.salt, s.index + 1, lease, s.ttl, ())
            s.pending, s.touched = t, self.clock()
            return dict(request=rid, index=t.index, options=openai_options(t, self.key))

    def offer(self, action, *, sid, request):
        """Private worker lookup. Only a live tool return can discover its source."""
        with self.lock:
            s = self.entries.get(self.active.get(sid))
            if action != "offer" or not s or not s.allow_fetch or not s.waiting or not s.owner:
                return {}
            turn, owner = s.pending, s.owner
            if not turn or turn.request_id != request:
                return {}
        started = self.clock()
        try:
            reply = self.call(owner.rank, "offer", lease=owner.lease, boot=owner.boot)
        except (OSError, ValueError):
            return {}
        with self.lock:
            if s.owner != owner or s.pending is not turn or s.closed:
                return {}
            if (
                reply.get("boot") != owner.boot
                or reply.get("rank") != owner.rank
                or reply.get("remaining_s", 0) <= self.clock() - started
                or not reply.get("hashes")
            ):
                return {}
            return {"rank": owner.rank, "hashes": reply["hashes"]}

    def _retire(self, owner, ttl):
        if owner:
            self.outbox.setdefault(owner, self.clock() + ttl + ATTEMPT_S)

    def _discard(self, s):
        # Cancellation can race with dispatch to *any* rank. Fence all of them,
        # even if no engine receipt exists yet.
        if s.pending and s.pending.retain:
            for rank in self.ranks:
                self._retire(Owner(rank, "", s.pending.retain), s.ttl)
        s.pending = None

    def _close(self, s):
        self._discard(s)
        self._retire(s.owner, s.ttl)
        s.closed, s.owner, s.touched = True, None, self.clock()
        s.last = None  # Cancel and idle expiry fence replays. Final finish saves its own reply.
        self.active.pop(s.sid, None)

    def flush(self):
        """Retry idempotent revocations. An unreachable rank cannot hold up a commit."""
        if not self.drain_lock.acquire(blocking=False):
            return
        try:
            with self.lock:
                batch = list(self.outbox.items())[:64]
            for owner, deadline in batch:
                try:
                    result = self.call(owner.rank, "release", lease=owner.lease, boot=owner.boot)
                    done = result["released"]
                except (OSError, ValueError, TimeoutError):
                    done = False
                with self.lock:
                    if done or self.clock() > deadline:
                        self.outbox.pop(owner, None)
                    elif owner in self.outbox:
                        self.outbox[owner] = self.outbox.pop(owner)
        finally:
            self.drain_lock.release()

    def sweep(self):
        now = self.clock()
        with self.lock:
            for handle, s in list(self.entries.items()):
                age = now - s.touched
                if s.closed:
                    if age > 120:
                        del self.entries[handle]
                elif s.pending and age > ATTEMPT_S:
                    self._discard(s)
                    s.touched = now
                elif age > max(3600, s.ttl):
                    self._close(s)
        self.flush()

    def _locate(self, turn):
        candidates = []
        for rank in self.ranks:
            started = self.clock()
            try:
                info = self.call(rank, "receipt", request=turn.request_id)
            except (OSError, TimeoutError):
                continue
            if info.get("found"):
                if info["rank"] != rank or info["lease"] != turn.retain:
                    raise ValueError("Wrong rank or lease in receipt")
                candidates.append((info, started))
        if len(candidates) > 1:
            raise ValueError("Duplicate execution across ranks")
        if not candidates:
            return None
        info, started = candidates[0]
        # Waiting on a second rank can outlast a short TTL. Be conservative:
        # the source remains valid until a fresh candidate is confirmed.
        if turn.retain and info["remaining_s"] <= self.clock() - started:
            info = {**info, "usable": 0, "remaining_s": 0.0, "expired_in_transit": True}
        return info

    def candidate(self, handle, request):
        """Inspect an uncommitted turn, e.g. before rejecting a malformed model reply."""
        with self.lock:
            s = self._entry(handle)
            turn = s.pending
            if not turn or turn.request_id != request:
                raise ValueError("Stale attempt")
        receipt = self._locate(turn)
        with self.lock:
            if s.pending is not turn:
                raise ValueError("No longer pending")
            return receipt or {"found": False}

    def finish(self, handle, request, calls=()):
        calls = tool_ids(calls)
        with self.lock:
            s = self._entry(handle)
            if s.cursor == request and s.last and s.waiting == calls:
                return s.last
            turn = s.pending
            if not turn or turn.request_id != request:
                raise ValueError("Stale completion")
        receipt = self._locate(turn)
        if not receipt or receipt.get("writing", 0):
            return {"committed": False}
        with self.lock:
            if s.pending is not turn or s.closed:
                if s.cursor == request and s.last and s.waiting == calls:
                    return s.last
                raise ValueError("Cancelled during handoff")
            old = s.owner
            candidate = (
                Owner(receipt["rank"], receipt["boot"], turn.retain) if turn.retain else None
            )
            s.pending = None
            if calls and candidate and receipt["usable"] > 0:
                # Destination's CPU tier has acknowledged real, ready pages.
                # Only now may the source be retired.
                s.owner = candidate
                self._retire(old, s.ttl)
            else:
                self._retire(candidate, s.ttl)
                if not calls:
                    self._close(s)
            s.cursor, s.waiting = request, calls
            s.index, s.touched = turn.index, self.clock()
            s.last = dict(
                committed=True,
                index=turn.index,
                source=old.rank if old else None,
                owner=s.owner.rank if s.owner else None,
                acquired=bool(candidate and s.owner == candidate),
                closed=s.closed,
                receipt=receipt,
            )
            return s.last

    def abort(self, handle, request):
        """The rejected model answer did not execute a tool. Keep the previous owner."""
        with self.lock:
            s = self._entry(handle)
            if not s.pending or s.pending.request_id != request:
                raise ValueError("Stale abort")
            self._discard(s)
            s.touched = self.clock()
            return {"aborted": True}

    def cancel(self, handle, cursor):
        with self.lock:
            s = self._entry(handle)
            if s.closed or cursor != (s.pending.request_id if s.pending else s.cursor):
                raise ValueError("Stale cancellation")
            self._close(s)
            return {"cancelled": True}

    def inspect(self, handle, cursor, renew=False):
        with self.lock:
            s = self._entry(handle)
            if cursor != s.cursor or (renew and (s.closed or s.pending)):
                raise ValueError("Stale lease inspection")
            owner = s.owner
            result = dict(
                closed=s.closed,
                pending=bool(s.pending),
                rank=None,
                resident=0,
                usable=0,
                alive=False,
                renewed=False,
                reachable=True,
            )
            if not owner:
                return result
        result["rank"] = owner.rank
        try:
            status = self.call(
                owner.rank,
                "renew" if renew else "inspect",
                boot=owner.boot,
                lease=owner.lease,
                ttl=s.ttl,
            )
        except (OSError, TimeoutError):
            return {**result, "reachable": False}
        with self.lock:
            if s.owner != owner or s.cursor != cursor:
                raise ValueError("Owner changed during inspection")
            if not status["alive"] or not status["usable"]:
                if status["alive"]:
                    self._retire(owner, s.ttl)
                s.owner = None
            if renew and status["renewed"]:
                s.touched = self.clock()
            return {**result, **status}

    def health(self):
        ranks = []
        for rank in self.ranks:
            try:
                ranks.append(self.call(rank, "health"))
            except (OSError, TimeoutError):
                ranks.append(dict(rank=rank, reachable=False))
        with self.lock:
            return dict(
                ranks=ranks,
                sessions=len(self.active),
                revoking=len(self.outbox),
                pending=sum(s.pending is not None for s in self.entries.values()),
            )
