"""Load the callback in a LiteLLM process with DI_ROUTER_CONFIG supplied by the launcher."""

import json
import os
import threading
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

from infer.scheduler.policy import Scheduler
from infer.scheduler.tokens import TokenEstimator, TokenScheduler
from infer.tunnels import ready_deadlines


def field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def chunk_text(chunk):
    """LiteLLM can supply streamed model objects as well as dicts."""
    choices = field(chunk, "choices")
    if not choices:
        return ""
    delta = field(choices[0], "delta")
    value = (
        field(delta, "content") or field(delta, "reasoning_content") or field(delta, "reasoning")
    )
    return value if isinstance(value, str) else ""


class TunnelGuard(CustomLogger):
    """Narrow LiteLLM's candidates without choosing a deployment or changing weights."""

    def __init__(self, config):
        super().__init__()
        self.alias = config["alias"]
        self.tunnels = Path(config["tunnels"]) if config.get("tunnels") else None
        if self.tunnels:
            self.ready = ready_deadlines(self.tunnels)
            threading.Thread(target=self._watch_links, daemon=True, name="link-view").start()

    def _watch_links(self):
        while True:
            time.sleep(0.05)
            self.ready = ready_deadlines(self.tunnels)

    async def async_filter_deployments(
        self, model, healthy_deployments, messages=None, request_kwargs=None, **kwargs
    ):
        if self.tunnels is None or model != self.alias:
            return healthy_deployments
        now, ready = time.monotonic(), self.ready
        return [d for d in healthy_deployments if ready.get(d["model_info"]["id"], 0) > now]


class LoadRouter(TunnelGuard):
    def __init__(self, config):
        super().__init__(config)
        self.snapshot = Path(config["snapshot"])
        self.trace = Path(config["trace"]).open("a", buffering=1) if config.get("trace") else None
        common = config["settings"], config["weights"], config["affinity_ttl"]
        self.estimator = None
        self.streamed_tokens = 0
        if config.get("tokenizer"):
            self.estimator = TokenEstimator(
                config["tokenizer"], config["token_settings"], config["context_length"]
            )
            self.policy = TokenScheduler(*common, config["token_settings"], config["max_seqs"])
        else:
            self.policy = Scheduler(*common)
        self.view = {}
        self._reload()
        # The gateway launches one foreground LiteLLM process. Keep file I/O
        # and parsing off its request loop and swap whole, immutable views.
        threading.Thread(target=self._watch, daemon=True, name="load-view").start()

    def _reload(self):
        try:
            view = json.loads(self.snapshot.read_text())
            if isinstance(view, dict):
                self.view = view
        except (ValueError, OSError):
            pass  # The last good sample has an independent monotonic TTL.

    def _watch(self):
        delay = min(0.1, self.policy.opts["poll_seconds"] / 2)
        while True:
            time.sleep(delay)
            self._reload()

    def _record(self, **fields):
        if self.trace:
            try:
                print(json.dumps({"at": time.monotonic(), **fields}), file=self.trace)
            except OSError:
                # Diagnostics must not cause a request failure.
                self.trace = None

    async def async_filter_deployments(
        self, model, healthy_deployments, messages=None, request_kwargs=None, **kwargs
    ):
        if model != self.alias or not healthy_deployments:
            return healthy_deployments
        start = time.monotonic()
        data = request_kwargs or {}
        metadata = data.get("metadata") or {}
        sid = metadata.get("session_id")
        tenant = metadata.get("user_api_key_team_id") or metadata.get("user_api_key_user_id")
        session = (str(tenant), str(sid)) if sid else None
        budget = None
        if self.estimator:
            inputs = messages or data.get("messages")
            if self.estimator.settings["encoding"] == "async":
                budget = await self.estimator.estimate_async(inputs, data)
            else:
                budget = self.estimator.estimate(inputs, data)
            budget = self.policy.history.forecast(budget)
        # Recheck after asynchronous tokenization. Even the stale-metrics fallback
        # must only see verified links; a disappeared link is never a low-load link.
        if self.tunnels is not None:
            healthy_deployments = await super().async_filter_deployments(
                model, healthy_deployments
            )
            if not healthy_deployments:
                return []
        candidates = {item["model_info"]["id"]: item for item in healthy_deployments}
        score_start = time.monotonic()
        chosen, scores, reason = self.policy.pick(
            candidates, self.view, session, data.get("litellm_call_id"), score_start, budget
        )
        if self.trace:
            details = {}
            if self.estimator:
                details = {
                    "prompt_estimate": budget.prompt if budget else None,
                    "output_budget": budget.cap if budget else None,
                    "output_estimate": budget.output if budget else None,
                    "from_history": budget is not None and budget.limit is not None,
                    "estimate_ms": round((score_start - start) * 1000, 3),
                    "remaining_work": dict(self.policy.remaining),
                    "streamed_tokens": self.streamed_tokens,
                    "full": self.policy.full if scores else [],
                }
            self._record(
                chosen=chosen,
                reason=reason,
                scores=scores,
                in_flight=dict(self.policy.live),
                expired=self.policy.expired,
                cost_ms=round((time.monotonic() - start) * 1000, 3),
                **details,
            )
        return [candidates[chosen]] if chosen else healthy_deployments

    def _release(self, data, ok, usage=None):
        call = (data or {}).get("litellm_call_id")
        if self.estimator:
            self.policy.finish(call, ok, time.monotonic(), field(usage, "completion_tokens"))
        else:
            self.policy.finish(call, ok, time.monotonic())

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        if not data.get("stream"):
            self._release(data, True, field(response, "usage"))

    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ):
        self._release(request_data, False)

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict, response, request_data
    ):
        complete = False
        usage = None
        call = request_data.get("litellm_call_id")
        try:
            async for chunk in response:
                if self.estimator:
                    usage = field(chunk, "usage") or usage
                if self.estimator and call and (text := chunk_text(chunk)):
                    # Chunk boundaries need not be token boundaries. This is a running
                    # estimate only. The benchmark uses the backend's final usage.
                    count = 1 if len(text) == 1 and text.isascii() else self.estimator.count(text)
                    self.policy.progress(call, count)
                    self.streamed_tokens += count
                yield chunk
            complete = True
        finally:
            self._release(request_data, complete, usage)


if "DI_ROUTER_CONFIG" in os.environ:
    config = json.loads(os.environ["DI_ROUTER_CONFIG"])
    handler = TunnelGuard(config) if config.get("strategy") == "baseline" else LoadRouter(config)
