"""Linux CPU-only integration. Transfer tiny random pages over real KVCR/UCX.

Two processes run the installed vLLM tier managers. The fixture substitutes
random bytes for model KV and tests a supplied hint and a lease lookup. The source
sends only a digest over the test pipe. A matching destination digest requires
a successful peer transfer. This is not a Dynamo routing or performance test.
"""

import hashlib
import json
import multiprocessing
import os
import secrets
import socket
import tempfile
import time
from contextlib import ExitStack, closing

from agent_kv.cluster import ClusterKV
from agent_kv.cluster.directory import Directory
from agent_kv.cluster.rpc import RankEndpoint, controller, rank_rpc
from agent_kv.cluster.worker import ClusterReceiver
from infer.config import LOOPBACK
from infer.engine import kv_config

from .measure import stable

PAGE = 4096
HASHES = (11, 22, 33, 44)


def manager_for(rank, root, ports):
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    extra = kv_config({"kvcr_port": ports[0]}, 2)["kv_connector_extra_config"]
    extra.update(
        spec_name="AgentTieringSpec",
        spec_module_path="agent_kv.cluster.tier",
        cpu_bytes_to_use=16 * PAGE,
        agent_ipc_dir=root,
        agent_reserve_fraction=0.6,
    )
    extra["secondary_tiers"][0].update(
        control_ports=ports,
        secondary_g2_slots=0,
        opportunistic_query=False,
        operation_timeout_ms=20000,
        abandon_timeout_ms=42000,
    )
    cfg = OffloadingConfig(
        groups=(OffloadingGroupConfig(64, ("layer",), 0),),
        worker_kv_bytes_per_block=PAGE,
        enable_kv_cache_events=True,
        extra_config=extra,
        engine_id="di-peer-" + secrets.token_hex(10),
        model=OffloadingModelConfig("test", "bfloat16", 512),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=1,
            local_world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=rank,
            # Match vLLM dense EngineCore after independent-rank reconfiguration.
            data_parallel_size=1,
            data_parallel_rank_local=rank,
            is_parallelism_agnostic=True,
        ),
    )
    spec = OffloadingSpecFactory.create_spec(cfg)
    return spec.get_manager()


def exchange(manager, turn, peer, batch):
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import (
        LookupResult,
        ReqContext,
        ScheduleEndContext,
        StoreTrigger,
        make_offload_key,
    )

    hashes = [i + 100 * batch for i in HASHES]
    keys = [make_offload_key(i.to_bytes(32, "big"), 0) for i in hashes]
    upstream = None
    if peer and batch == 0:
        upstream = KvHintsEnvelope(
            protocol_version="0.1",
            message_id=turn.request_id,
            actions=[
                KvHintAction(
                    action_type="kv.fetch",
                    action_id="f",
                    action_version="1.0",
                    payload=dict(
                        source_control_endpoint=f"tcp://{LOOPBACK}:{peer}",
                        block_hashes=hashes,
                    ),
                )
            ],
        )
    ctx = ReqContext(req_id="check-" + turn.request_id, kv_hints=turn.hints(upstream))
    for i, k in enumerate(keys):
        ctx.set_offload_key_position(k, (i + 1) * 64)
    step = ScheduleEndContext((), ())
    cpu = manager.primary_tier
    trigger = StoreTrigger.ON_COMPUTE
    with manager.lock:
        assert all(cpu.lookup(k, ctx) == LookupResult.MISS for k in keys)
        manager.on_new_request(ctx)
        if not peer:
            out = manager.prepare_store(keys, ctx, trigger=trigger)
            assert set(out.keys_to_store) == set(keys)
    if peer:
        started = time.monotonic()
        previous = ()
        deadline = started + 25
        while True:
            with manager.lock:
                states = [manager.lookup(k, ctx) for k in keys]
                manager.on_schedule_end(step)
                if states != previous:
                    print(
                        "LOOKUP",
                        round(time.monotonic() - started, 3),
                        [s.name for s in states],
                        flush=True,
                    )
                    previous = states
                if all(s == LookupResult.HIT for s in states):
                    manager.prepare_load(keys, ctx)
                    break
            if time.monotonic() > deadline:
                with manager.lock:
                    stats = manager.secondary_tiers[0].get_stats()
                    if stats:
                        print("KVCR", str(list(stats.metric_sections()))[:1100], flush=True)
                raise TimeoutError([s.name for s in states])
            time.sleep(0.005)
    digest = hashlib.sha256()
    with manager.lock:
        with cpu.get_kv_memoryview().cast("B") as memory:
            for k in keys:
                offset = cpu._policy.get(k).chunk_id * PAGE
                if not peer:
                    memory[offset : offset + PAGE] = secrets.token_bytes(PAGE)
                digest.update(memory[offset : offset + PAGE])
        if peer:
            manager.complete_load(keys, ctx)
        else:
            manager.complete_store(out.keys_to_store, ctx, trigger=trigger)
        manager.on_request_finished(ctx)
        manager.on_schedule_end(step)
    return digest.hexdigest()


def worker(rank, root, ports, key, pipe):
    rx = ClusterReceiver(key, lookup=rank_rpc(root, timeout=0.05))
    mgr = manager_for(rank, root, ports)
    try:
        pipe.send("ready")
        from vllm.v1.kv_offload.base import ScheduleEndContext

        while True:
            if not pipe.poll(0.01):
                with mgr.lock:
                    mgr.on_schedule_end(ScheduleEndContext((), ()))
                continue
            msg = pipe.recv()
            if msg is None:
                break
            ticket, source, batch = msg
            body, _ = ticket.direct()
            turn = rx.extract(dict(sampling_options=body, nvext=body["nvext"]))
            pipe.send(exchange(mgr, turn, source, batch))
    finally:
        mgr.shutdown()
        pipe.close()


def check(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("rank did not respond")
    return pipe.recv()


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' and Python assertions enabled")
    # Keep NIXL's default transport registry. This fixture only registers
    # host memory and CUDA_VISIBLE_DEVICES remains empty throughout.
    os.environ.pop("UCX_TLS", None)
    os.environ.update(
        VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
        UCX_NET_DEVICES="lo",
        VLLM_HOST_IP=LOOPBACK,
    )
    procs, conns, ports = [], [], []
    with ExitStack() as pool:
        for _ in range(2):
            conn = pool.enter_context(socket.socket())
            conn.bind((LOOPBACK, 0))
            ports.append(conn.getsockname()[1])
    ctx = multiprocessing.get_context("spawn")
    key, token = secrets.token_bytes(32), secrets.token_hex(32)
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        try:
            for rank in range(2):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(rank, root, ports, key, child))
                proc.start()
                child.close()
                procs.append(proc)
                conns.append(parent)
            for conn in conns:
                assert check(conn, 240) == "ready"
            directory = Directory(2, rank_rpc(root), key)
            with (
                closing(RankEndpoint(root, -1, directory.offer)),
                controller(directory, 0, token) as port,
            ):
                api = ClusterKV(port, token)
                transfers = []
                for src in (0, 1):
                    dst = 1 - src
                    s = api.session("cpu", f"peer-{src}", mode="reserve", ttl_s=90)
                    first = s.begin(expect_tool=True)
                    conns[src].send((first, None, src))
                    source = check(conns[src], 15)
                    a = s.finish(first, calls=["a"])
                    assert a["owner"] == src and a["receipt"]["usable"] == len(HASHES)
                    states = [stable(api, owner=src, active=1)["leases"]]
                    nxt = s.begin(expect_tool=True, results=["a"])
                    conns[dst].send((nxt, ports[src], src))
                    arrived = check(conns[dst], 35)
                    assert source == arrived
                    b = s.finish(nxt, calls=["b"])
                    assert (b["source"], b["owner"]) == (src, dst)
                    fields = ("resident", "usable", "fetch", "promoted", "loaded")
                    for name in fields:
                        assert b["receipt"][name] == len(HASHES), b
                    assert b["receipt"]["lease_fetch"] == (len(HASHES) if src == 1 else 0), b
                    states.append(stable(api, owner=dst, active=1)["leases"])
                    assert s.inspect(renew=True)["renewed"]
                    s.cancel()
                    states.append(stable(api)["leases"])
                    transfers.append(
                        dict(
                            src=src,
                            dst=dst,
                            source_sha256=source,
                            target_sha256=arrived,
                            states=states,
                            lease_fetch=b["receipt"]["lease_fetch"],
                            **{k: b["receipt"][k] for k in fields},
                        )
                    )
        finally:
            for conn in conns:
                try:
                    conn.send(None)
                except OSError:
                    pass
                conn.close()
            for proc in procs:
                proc.join(12)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(5)
        assert all(p.exitcode == 0 for p in procs)
        print(
            json.dumps(
                dict(
                    test="native-host-to-host",
                    processes=2,
                    pages_per_direction=len(HASHES),
                    bytes_per_page=PAGE,
                    match=True,
                    transfers=transfers,
                    model=False,
                    router=False,
                    device="cpu",
                )
            )
        )


if __name__ == "__main__":
    main()
