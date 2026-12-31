"""Process-local bridge. Native Dynamo hints always take precedence."""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import version

from agent_kv.bridge import Receiver
from agent_kv.dynamo_worker import install
from agent_kv.lifecycle import Turn

from .rpc import rank_rpc

MARKER = "di.cluster.turn"


@dataclass(frozen=True)
class ClusterTurn(Turn):
    lookup: Callable | None = field(default=None, repr=False, compare=False)

    def offer(self, existing):
        # Called after the ticket, cache namespace and session have been checked.
        if not self.lookup or self.index <= 1 or (existing and existing.actions):
            return {}
        try:
            return self.lookup(-1, "offer", sid=self.session_id, request=self.request_id)
        except (OSError, ValueError):
            return {}

    def hints(self, existing=None):
        from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

        hints = super().hints(existing)
        tag = KvHintAction(
            action_id="di." + self.request_id + ".tag",
            action_type=MARKER,
            action_version="1.0",
            payload={
                "request": self.request_id,
                "retain": self.retain or "",
                "offer": self.offer(existing),
            },
        )
        return KvHintsEnvelope(
            protocol_version="0.1",
            message_id=hints.message_id if hints else self.request_id,
            actions=[*(hints.actions if hints else ()), tag],
        )


class ClusterReceiver(Receiver):
    def __init__(self, key, clock=time.time, *, lookup=None):
        super().__init__(key, clock)
        self.lookup = lookup

    def extract(self, request):
        envelope = request.get("kv_hint") or {}
        for a in envelope.get("actions", []):
            if a.get("action_type", "").startswith(("di.", "cpu.")):
                raise ValueError("Agent controls require an executor ticket")
        turn = super().extract(request)
        if turn is None:
            return None
        return ClusterTurn(**vars(turn), lookup=self.lookup)


def main():
    if (version("ai-dynamo"), version("vllm"), version("kvcr")) != ("1.8.0", "0.35.0", "0.2.1"):
        raise RuntimeError("Agent cluster requires Dynamo 1.8.0 / vLLM 0.35.0 / KVCR 0.2.1")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    root = os.environ.pop("DI_AGENT_OFFER_DIR", None)
    receiver = ClusterReceiver(
        bytes.fromhex(os.environ.pop("DI_AGENT_BRIDGE_KEY")),
        lookup=rank_rpc(root, timeout=0.05) if root else None,
    )
    from dynamo.vllm.main import main as worker_main

    install(receiver, os.environ.get("DI_AGENT_EVENTS"))
    worker_main()


if __name__ == "__main__":
    main()
