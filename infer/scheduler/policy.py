"""A cluster is the unit of dispatch. Dynamo still selects a local rank."""

import random
from collections import Counter, OrderedDict

from .telemetry import fresh


def pressure(ranks, in_flight, opts):
    waiting = sum(r["waiting"] for r in ranks)
    running = sum(r["running"] for r in ranks)
    # Local calls can be present in both observations. Use a floor, not a sum.
    work = max(waiting + running, in_flight) + waiting * (opts["queue_weight"] - 1)
    threshold = opts["kv_threshold"]
    memory = sum(max(0, r["kv"] - threshold) / (1 - threshold) for r in ranks)
    return (work + opts["kv_penalty"] * memory) / len(ranks)


class Scheduler:
    """Single synchronous critical section per async LiteLLM callback (one proxy worker)."""

    def __init__(self, settings, weights, affinity_ttl, *, rng=None):
        self.opts = settings
        self.weights = weights
        self.rng = rng or random.Random()
        self.affinity_ttl = affinity_ttl
        self.sessions = OrderedDict()
        self.pending = OrderedDict()
        self.live = Counter()
        self.expired = 0

    def _expire(self, now):
        while self.pending:
            call = next(iter(self.pending))
            if self.pending[call][0] > now:
                break
            self.finish(call, False, now)
            self.expired += 1
        while self.sessions and next(iter(self.sessions.values()))[0] <= now:
            self.sessions.popitem(last=False)

    def finish(self, call, success, now):
        entry = self.pending.pop(call, None)
        if entry is None:
            return False
        expiry, chosen, session = entry
        self.live[chosen] -= 1
        if success and session and now < expiry:
            self.sessions[session] = (now + self.affinity_ttl, chosen)
            self.sessions.move_to_end(session)
            if len(self.sessions) > 16384:
                self.sessions.popitem(last=False)
        return True

    def score(self, key, ranks, request):
        return pressure(ranks, self.live[key], self.opts)

    def admissible(self, scores, snapshots, request):
        return scores

    def reserve(self, call, chosen, session, now, request):
        self.live[chosen] += 1
        self.pending[call] = (now + self.opts["reservation_ttl"], chosen, session)

    def pick(self, candidates, snapshots, session, call, now, request=None):
        self._expire(now)
        # Duplicate callbacks and retries may carry the same logical call ID.
        self.finish(call, False, now)
        scores = {}
        for key in candidates:
            entry = snapshots.get(key)
            if key in self.weights and fresh(entry, now, self.opts["stale_seconds"]):
                scores[key] = self.score(key, entry["ranks"], request)
        if not scores:
            return None, scores, "fallback"
        eligible = self.admissible(scores, snapshots, request)
        minimum = min(eligible.values())
        old = self.sessions.get(session, (0, None))[1]
        if old in eligible and scores[old] <= minimum + self.opts["affinity_slack"]:
            chosen, reason = old, "affinity"
        else:
            tied = [k for k, s in eligible.items() if s == minimum]
            chosen = self.rng.choices(tied, weights=[self.weights[k] for k in tied])[0]
            reason = "switch" if old else "load"
        if call:
            self.reserve(call, chosen, session, now, request)
        return chosen, scores, reason
