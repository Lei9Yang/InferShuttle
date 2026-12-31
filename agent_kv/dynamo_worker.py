"""Opt-in adapter pinned to Dynamo 1.8.0, vLLM 0.35.0. Aggregate TP1 only."""

import hashlib
import os
from importlib.metadata import version

from .bridge import Receiver


def install(receiver, audit_path=None):
    from dynamo.vllm import handlers
    from vllm.v1.engine.output_processor import RequestState

    from .spec import log_event

    original = handlers._build_vllm_kv_hints
    observe = RequestState.observe_prefill

    def build(request):
        existing = original(request)
        turn = receiver.extract(request)
        if turn is None:
            return existing
        sid = handlers.session_id_from_request(request)
        if sid is not None and sid != turn.session_id:
            raise ValueError("Conflicting Agent KV session IDs")
        log_event(
            audit_path,
            "bridge",
            index=turn.index,
            session_forwarded=sid is not None,
            request=hashlib.sha256(turn.request_id.encode()).hexdigest()[:16],
            actions=[a["action_type"] for a in turn.actions()],
        )
        return turn.hints(existing)

    def trace(state, output):
        observe(state, output)
        stats = output.prefill_stats
        if stats is not None:
            log_event(
                audit_path,
                "prefill",
                ref=hashlib.sha256(state.request_id.encode()).hexdigest()[:16],
                prompt=stats.num_prompt_tokens,
                gpu=stats.num_local_cached_tokens,
                cpu=stats.num_external_cached_tokens,
                computed=stats.num_computed_tokens,
            )

    handlers._build_vllm_kv_hints = build
    if audit_path:
        RequestState.observe_prefill = trace


def main():
    if version("ai-dynamo") != "1.8.0" or version("vllm") != "0.35.0":
        raise RuntimeError("This bridge is version-pinned to Dynamo 1.8.0 / vLLM 0.35.0")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    receiver = Receiver(bytes.fromhex(os.environ.pop("DI_AGENT_BRIDGE_KEY")))
    from dynamo.vllm.main import main as worker_main

    install(receiver, os.environ.get("DI_AGENT_EVENTS"))
    worker_main()


if __name__ == "__main__":
    main()
