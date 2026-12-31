"""Opt-in integration with the project's aggregate Dynamo launch plan."""

import json

from .config import CPU_BUDGET, transfer_config


def configure(
    plan,
    backend,
    *,
    cpu_bytes=CPU_BUDGET,
    reserve_fraction=0.6,
    events=None,
    key=None,
    preview=False,
):
    (front, fe), (worker, we) = plan
    if (
        worker[worker.index("--tensor-parallel-size") + 1] != "1"
        or worker[worker.index("--data-parallel-size") + 1] != "1"
        or "--kv-transfer-config" in worker
    ):
        raise ValueError("Agent KV needs one TP1 worker with KVCR disabled")
    cmd = list(worker)
    cmd[cmd.index("dynamo.vllm")] = "agent_kv.dynamo_worker"
    spec = transfer_config(
        backend, events=events, cpu_bytes=cpu_bytes, reserve_fraction=reserve_fraction
    )
    if spec is not None:
        cmd.extend(["--kv-transfer-config", json.dumps(spec)])
    fe, we = dict(fe), dict(we)
    for env in (fe, we):
        env.pop("DI_AGENT_BRIDGE_KEY", None)
        env.pop("DI_AGENT_EVENTS", None)
    if not preview:
        if not key or len(key) != 64 or len(bytes.fromhex(key)) != 32:
            raise ValueError("Provide DI_AGENT_BRIDGE_KEY as 32 fresh random bytes in hex")
        we["DI_AGENT_BRIDGE_KEY"] = key
    if events:
        we["DI_AGENT_EVENTS"] = str(events)
    return (front, fe), (cmd, we)
