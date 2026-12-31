"""Projected per-replica work for text-only ChatML requests.

One decode token is the accounting unit. These are scheduling weights, not
a claim that service time is linear or that max_tokens is known output length.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass

from .policy import Scheduler, pressure


@dataclass(frozen=True, slots=True)
class Budget:
    prompt: int
    output: int
    limit: int | None = None

    @property
    def cap(self):
        return self.limit or self.output

    @property
    def bucket(self):
        return self.prompt.bit_length(), self.cap


class OutputHistory:
    """Only completed, metered requests contribute. No text, users or benchmark labels."""

    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=32))

    def observe(self, budget, completion_tokens):
        if budget and type(completion_tokens) is int and completion_tokens > 0:
            self.samples[budget.bucket].append(min(completion_tokens, budget.cap))

    def forecast(self, budget):
        values = self.samples.get(budget.bucket) if budget else None
        if not values or len(values) < 4:
            return budget
        # Empirical upper quartile, nearest rank. Re-evaluate following each completion.
        estimate = sorted(values)[(3 * len(values) - 1) // 4]
        return Budget(budget.prompt, estimate, budget.cap)


@dataclass(slots=True)
class Reservation:
    key: str
    work: int
    budget: Budget | None
    generated: int = 0


class TokenEstimator:
    """Local tokenizer on the gateway. Never retain or log message bodies."""

    def __init__(self, path, settings, context_length):
        from tokenizers import Tokenizer

        self.codec = Tokenizer.from_file(str(path))
        self.codec.no_padding()
        self.codec.no_truncation()
        self.settings = settings
        self.context = context_length

    def count(self, text):
        return len(self.codec.encode(text, add_special_tokens=False))

    @staticmethod
    def render(messages, data):
        if not messages or data.get("tools") or data.get("n", 1) not in (1, None):
            return None
        parts = []
        for message in messages:
            if not isinstance(message, dict) or message.get("tool_calls"):
                return None
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                return None
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def budget(self, prompt, data):
        limit = data.get("max_completion_tokens") or data.get("max_tokens")
        if type(limit) is not int or limit <= 0:
            limit = self.settings["default_output"]
        return Budget(
            prompt, max(1, min(limit, self.context - prompt, self.settings["output_cap"]))
        )

    def estimate(self, messages, data):
        text = self.render(messages, data)
        if not text:
            return None
        # We need just the count. This variant skips offset computation
        # and avoids an extra round trip through the proxy event loop.
        encoded = self.codec.encode_batch_fast([text], add_special_tokens=False)[0]
        return self.budget(len(encoded), data)

    async def estimate_async(self, messages, data):
        text = self.render(messages, data)
        if not text:
            return None
        # Yield to the proxy while Rust counts a long prompt. No reservation has
        # been made yet. Scoring and reservation run together after this await.
        encoded = await self.codec.async_encode(text, add_special_tokens=False)
        return self.budget(len(encoded), data)


class TokenScheduler(Scheduler):
    """Replace local request counts with remaining work, leaving unknown load intact."""

    def __init__(self, settings, weights, affinity_ttl, token_settings, max_seqs, *, rng=None):
        super().__init__(settings, weights, affinity_ttl, rng=rng)
        self.unit = token_settings["request_unit"]
        self.ratio = token_settings["prefill_ratio"]
        self.floor = token_settings["minimum_work"]
        self.max_seqs = max_seqs
        self.full = []
        self.active = {}
        self.remaining = Counter()
        self.history = OutputHistory()

    def cost(self, budget):
        prefill = (budget.prompt + self.ratio - 1) // self.ratio
        return max(self.floor, prefill + budget.output)

    def admissible(self, scores, snapshots, request):
        # Even very short requests occupy a sequence slot. Avoid a projected
        # queue if another healthy pool has room. At saturation compare both.
        room = {}
        self.full = []
        if request is None:
            return scores
        for key in scores:
            ranks = snapshots[key]["ranks"]
            observed = sum(r["running"] + r["waiting"] for r in ranks)
            if max(self.live[key], observed) < self.max_seqs * len(ranks):
                room[key] = scores[key]
            else:
                self.full.append(key)
        return room or scores

    def score(self, key, ranks, request):
        base = pressure(ranks, self.live[key], self.opts)
        if request is None:
            return base
        # The marginal increase of (slots² + work²) / (2 * replicas) for
        # adding (1, w). Normalize by (1 + w) to keep the existing queue,
        # unknown external work, KV pressure and affinity slack on V1's scale.
        slots = self.live[key]
        work = self.remaining[key] / self.unit
        w = self.cost(request) / self.unit
        projected = (slots + 0.5 + w * (work + w / 2)) / (1 + w)
        return base + (projected - slots) / len(ranks)

    def reserve(self, call, chosen, session, now, request):
        super().reserve(call, chosen, session, now, request)
        work = self.cost(request) if request else self.unit
        self.active[call] = Reservation(chosen, work, request)
        self.remaining[chosen] += work

    def progress(self, call, tokens):
        """The first visible chunk retires prefill. Later chunks reduce decode debt."""
        current = self.active.get(call)
        if not current or not current.budget or tokens <= 0:
            return
        current.generated += tokens
        new = max(self.floor, current.budget.output - current.generated)
        self.remaining[current.key] += new - current.work
        current.work = new

    def finish(self, call, success, now, completion_tokens=None):
        current = self.active.pop(call, None)
        if current:
            self.remaining[current.key] -= current.work
            if success and now < self.pending[call][0]:
                self.history.observe(current.budget, completion_tokens)
        return super().finish(call, success, now)
