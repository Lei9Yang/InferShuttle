"""Dedicated CPU-only offload profile. No changes to the default KVCR path."""

CPU_BUDGET = 2_000_000_000


def transfer_config(backend="native", *, cpu_bytes=CPU_BUDGET, events=None, reserve_fraction=0.0):
    if backend == "gpu":
        return None
    if backend not in ("native", "fused", "int8"):
        raise ValueError("Unknown CPU KV backend")
    if type(cpu_bytes) is not int or cpu_bytes <= 0:
        raise ValueError("Expected a positive byte budget")
    extra = dict(cpu_bytes_to_use=cpu_bytes, eviction_policy="lru", offload_prompt_only=True)
    if not 0 <= reserve_fraction < 1:
        raise ValueError("Reserved fraction must be in [0,1)")
    if backend != "native" or events or reserve_fraction:
        extra.update(
            spec_name="AgentOffloadingSpec",
            spec_module_path="agent_kv.spec",
            agent_backend=backend,
            agent_reserve_fraction=reserve_fraction,
        )
    if events:
        extra["agent_events"] = str(events)
    return dict(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )
