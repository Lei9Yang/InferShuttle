"""Reuse the LiteLLM scheduling policies without importing a GPU or proxy runtime."""

from __future__ import annotations

import json
import time
import tomllib
from dataclasses import dataclass

from ..config import ROOT
from ..scheduler.policy import Scheduler
from ..scheduler.tokens import Budget, TokenEstimator, TokenScheduler
from .admission import AdmissionError
from .compat import mismatch, needs_tools
from .config import Config, Model
from .pools import Registry


@dataclass(frozen=True)
class Estimate:
    reserved: int
    forecast: Budget | None
    tools: bool = False


class Routes:
    """One policy per logical model. Queue accounting always reserves the output cap."""

    def __init__(self, config: Config):
        defaults = tomllib.loads((ROOT / "configs/lab.toml").read_text())
        self.strategy = config.server.strategy
        self.estimators = {}
        self.policies = {}
        opts = {
            **defaults["scheduler"],
            "stale_seconds": config.server.stale_s,
            "reservation_ttl": config.server.request_timeout_s + 1,
        }
        for alias, model in config.models.items():
            token_opts = {
                **defaults["token_aware"],
                "default_output": model.default_output_tokens,
                "output_cap": model.max_output_tokens,
            }
            if model.tokenizer_file:
                try:
                    self.estimators[alias] = TokenEstimator(
                        model.tokenizer_file, token_opts, model.max_model_len
                    )
                except Exception:
                    raise ValueError("Unable to load local tokenizer") from None
            args = opts, {}, defaults["gateway"]["affinity_ttl"]
            if self.strategy == "token-aware" and alias in self.estimators:
                policy = TokenScheduler(*args, token_opts, model.max_num_seqs)
            else:
                policy = Scheduler(*args)
            self.policies[alias] = policy
        self.update(config)

    def update(self, config: Config):
        # Do not replace policy objects still holding live reservations.
        self.config = config
        for alias, policy in self.policies.items():
            policy.weights = {p.id: p.weight for p in config.pools if p.model == alias}

    async def estimate(self, model: Model, data: dict) -> Estimate:
        cap = data.get("max_completion_tokens") or data["max_tokens"]
        plain = all(set(m) <= {"role", "content"} for m in data["messages"])
        tools = needs_tools(data)
        if (
            plain
            and not tools
            and "response_format" not in data
            and (estimator := self.estimators.get(model.id))
        ):
            measured = await estimator.estimate_async(data["messages"], data)
            if measured:
                if measured.prompt + cap > model.max_model_len:
                    raise ValueError("context_length_exceeded")
                policy = self.policies[model.id]
                forecast = (
                    policy.history.forecast(measured)
                    if isinstance(policy, TokenScheduler)
                    else None
                )
                return Estimate(measured.prompt + cap, forecast)
        # Tools and non-ChatML inputs lack reliable token counts. Use a byte proxy
        # for admission only. Never pass a byte count to the token scheduler.
        prompt = {k: data[k] for k in ("messages", "tools", "response_format") if k in data}
        raw = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
        return Estimate(len(raw.encode()) + cap, None, tools)

    def compatible(self, alias, estimate, candidates):
        model = self.config.models[alias]
        return {
            s.id: s
            for s in candidates
            if not mismatch(model, s, tokens=estimate.reserved, tools=estimate.tools)
            and (not s.token_capacity or estimate.reserved <= s.token_capacity)
        }

    def candidates(self, pools, alias, estimate, excluded):
        return self.compatible(
            alias,
            estimate,
            (
                s
                for s in pools.available(alias, estimate.reserved).values()
                if s.id not in excluded
            ),
        )

    def reserve(
        self, pools: Registry, alias: str, estimate: Estimate, session, call: str, tried: set[str]
    ):
        choices = self.candidates(pools, alias, estimate, tried)
        if not choices:
            raise AdmissionError("pool_full" if pools.capacity(alias)[0] else "no_capacity")
        policy = self.policies[alias]
        snapshots = {} if self.strategy == "baseline" else pools.snapshots(alias)
        now = time.monotonic()
        key, _, reason = policy.pick(choices, snapshots, session, call, now, estimate.forecast)
        if key is None:
            previous = policy.sessions.get(session, (0, None))[1]
            if self.strategy == "baseline" and previous in choices:
                key, reason = previous, "affinity"
            else:
                key = policy.rng.choices(
                    list(choices), weights=[s.weight for s in choices.values()]
                )[0]
                if self.strategy == "baseline":
                    reason = "baseline"
            policy.reserve(call, key, session, now, estimate.forecast)
        try:
            ticket = pools.reserve(key, estimate.reserved)
        except Exception:
            policy.finish(call, False, now)
            raise
        return ticket, "retry" if tried else reason

    def progress(self, alias, call):
        policy = self.policies[alias]
        if isinstance(policy, TokenScheduler):
            # A chunk need not be exactly one token. This is an online estimate only.
            policy.progress(call, 1)

    def finish(self, alias, call, success, completion_tokens):
        policy = self.policies[alias]
        if isinstance(policy, TokenScheduler):
            policy.finish(call, success, time.monotonic(), completion_tokens)
        else:
            policy.finish(call, success, time.monotonic())
