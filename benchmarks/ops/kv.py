"""Two-host NIXL READ + real CUDA staging. Keep registrations inside SSH pipes."""

import argparse
import base64
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from benchmarks import kv, peer
from benchmarks.dual import remote
from infer.operators.pipeline import WindowedReads, choose_read, split_threshold
from infer.operators.staging import KVStage

# Qwen3-0.6B 28-layer BF16. Two guard pages are outside every transfer.
LAYERS = 28
BLOCKS = 130
SHAPE = (BLOCKS, 2, 64, 8, 128)
SWEEP = {
    2: (0, 1),
    4: (0, 1, 2),
    16: (0, 1, 2, 4, 8),
    64: (0, 1, 4, 8, 16),
    128: (0, 1, 8, 16, 32),
}
# Match the vLLM 0.35.0 NIXL worker's UCX settings and strided descriptor ABI.
# Keep the earlier flat-list, plugin-default microbenchmarks reproducible.
ENGINE_SWEEP = {
    2: (0, "adaptive"),
    16: (0, "adaptive"),
    64: (0, "adaptive", 32, 56),
    128: (0, "adaptive", 32, 64, 112),
}
ENGINE = dict(threads=4, tls="tcp,cuda_copy,self", sync="RW", descriptors="strided")
now = time.perf_counter_ns


def make_agent(label, engine, threshold):
    if not engine:
        return kv.agent(label)
    from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

    if threshold is None:
        config = nixl_agent_config(num_threads=ENGINE["threads"], capture_telemetry=True)
    else:
        # Match vLLM's explicit UCX backend initialization, not just its thread count.
        config = nixl_agent_config(backends=[], capture_telemetry=True)
    config.sync_mode = nixl_thread_sync_t.NIXL_THREAD_SYNC_RW
    agent = nixl_agent(label + str(os.getpid()), config)
    if threshold is not None:
        agent.create_backend(
            "UCX", {"num_threads": str(ENGINE["threads"]), "split_batch_size": str(threshold)}
        )
    return agent


def regions(stage, engine):
    if not engine:
        return kv.regions(stage.arena)
    base = stage.arena.data_ptr()
    return [
        (base + layer * stage.raw, stage.wire, 0, stage.raw * stage.layers, stage.blocks)
        for layer in range(stage.layers)
    ]


def descriptors(rows, engine):
    if not engine:
        return [tuple(x) for x in rows]
    import numpy as np

    return np.asarray(rows, dtype=np.uint64)


def layout(seed):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    return {
        str(i): torch.empty(SHAPE, device="cuda", dtype=torch.bfloat16).random_(
            -123, 124, generator=gen
        )
        for i in range(LAYERS)
    }


class Trace:
    """Observe successful polls on the host. These are not wire timestamps."""

    def __init__(self, agent):
        self.agent = agent
        self.done = []
        self.posted = []
        self.elapsed = []

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def transfer(self, h):
        self.posted.append(now())
        state = self.agent.transfer(h)
        self.elapsed.append(now() - self.posted[-1])
        return state

    def check_xfer_state(self, h):
        result = self.agent.check_xfer_state(h)
        if result == "DONE":
            self.done.append(now())
        return result


def produce(args):
    stage = KVStage(layout(args.seed))
    ids = list(range(BLOCKS))
    stage.move(ids, ids, read_host=False)
    owner = make_agent("di_ops_p_", args.engine, args.ucx_split_batch_size)
    reg = kv.register(owner, stage.arena)
    try:
        payload = {
            "peer": base64.b64encode(owner.get_agent_metadata()).decode("ascii"),
            "regions": regions(stage, args.engine),
        }
        peer.write(sys.stdout, "MEMORY", json.dumps(payload))
        total = int(peer.read(sys.stdin, "CONSUMED"))
        if total <= 0:
            raise ValueError("No completed transfers")
        # Exactly one remote release for every logical transfer, not per chunk.
        deadline = time.monotonic() + 10
        notifications = []
        while len(notifications) < total and time.monotonic() < deadline:
            for messages in owner.get_new_notifs().values():
                notifications.extend(messages)
            if len(notifications) < total:
                time.sleep(0.01)
        if sorted(notifications) != sorted(f"done{i}".encode() for i in range(total)):
            raise ValueError(("Wrong NIXL release notifications", len(notifications), total))
        peer.write(sys.stdout, "RELEASED", total)
    finally:
        owner.deregister_memory(reg)
        stage.module.close()


def read_one(agent, stage, local, remote_list, src, dst, chunk, window, seq):
    import numpy as np
    import torch

    def indices(pages):
        return np.array(
            [layer * BLOCKS + p for layer in range(LAYERS) for p in pages], dtype=np.int32
        )

    left, right = indices(dst), indices(src)
    trace = Trace(agent)
    if isinstance(chunk, str):
        policy = chunk
        w = WindowedReads(trace, stage, 0, policy=policy)
        chunk, window = choose_read(len(src), stage.wire * stage.layers, policy)
    else:
        policy = "fused" if chunk == 0 else "pipeline"
        w = WindowedReads(trace, stage, chunk, window=window)
    with contextlib.redirect_stdout(io.StringIO()):
        start = now()
        h = w.make_prepped_xfer(
            "READ", local, left, remote_list, right, notif_msg=f"done{seq}".encode()
        )
        prepared = now()
        try:
            w.transfer(h)
            while True:
                state = w.check_xfer_state(h)
                if state == "DONE":
                    break
                if state != "PROC" or now() - start > 20_000_000_000:
                    raise RuntimeError(f"NIXL {state} or timeout")
            stats = w.get_xfer_telemetry(h)
        finally:
            w.release_xfer_handle(h)
        w.finish_copy(dst, dst)
        torch.cuda.synchronize()
        end = now()
    reads = (len(src) + chunk - 1) // chunk if chunk else 1
    if (
        stats.totalBytes != len(src) * stage.wire * LAYERS
        or len(trace.done) != reads
        or len(trace.posted) != reads
        or len(trace.elapsed) != reads
    ):
        raise ValueError("READ bytes or count mismatch")
    return dict(
        mode=policy,
        pages=len(src),
        chunk=chunk,
        window=window,
        reads=reads,
        payload_bytes=stats.totalBytes,
        prep_us=(prepared - start) / 1000,
        first_post_us=(trace.posted[0] - start) / 1000,
        last_post_us=(trace.posted[-1] - start) / 1000,
        transfer_us=sum(trace.elapsed) / 1000,
        peak_post_us=max(trace.elapsed) / 1000,
        first_read_us=(trace.done[0] - start) / 1000,
        last_read_us=(trace.done[-1] - start) / 1000,
        tail_us=(end - trace.done[-1]) / 1000,
        total_us=(end - start) / 1000,
    )


def consume(args):
    import torch

    payload = json.loads(peer.read(sys.stdin, "MEMORY"))
    reference = layout(args.seed)
    caches = {k: torch.empty_like(v) for k, v in reference.items()}
    stage = KVStage(caches)
    agent = make_agent("di_ops_d_", args.engine, args.ucx_split_batch_size)
    reg = kv.register(agent, stage.arena)
    name = agent.add_remote_agent(base64.b64decode(payload["peer"], validate=True))
    local = agent.prep_xfer_dlist(
        "NIXL_INIT_AGENT", descriptors(regions(stage, args.engine), args.engine), mem_type="DRAM"
    )
    remote_list = agent.prep_xfer_dlist(
        name, descriptors(payload["regions"], args.engine), mem_type="DRAM"
    )
    args.out.mkdir(parents=True)
    rng = random.Random(args.seed)
    src_order = rng.sample(range(BLOCKS), BLOCKS)
    dst_order = rng.sample(range(BLOCKS), BLOCKS)
    seq = 0
    try:
        with (args.out / "samples.jsonl").open("x") as f:
            for pages, chunks in (ENGINE_SWEEP if args.engine else SWEEP).items():
                src, dst = src_order[:pages], dst_order[:pages]
                expected = torch.full(
                    (LAYERS, *SHAPE), -1024, device="cuda", dtype=torch.bfloat16
                )
                for i, value in enumerate(reference.values()):
                    expected[i, dst] = value[src]
                modes = [(chunk, 2) for chunk in chunks]
                if args.policies:
                    modes = [(0, 2), (1, 2), ("adaptive", 2), ("adaptive-window", 2)]
                if args.windows:
                    modes += [
                        (chunk, w)
                        for chunk in chunks
                        if chunk and pages > chunk * 2
                        for w in (4, 8)
                    ]
                for trial in range(-2, args.trials):
                    rng.shuffle(modes)
                    for pos, (chunk, window) in enumerate(modes):
                        for tensor in caches.values():
                            tensor.fill_(-1024)
                        # Poison the destination too, so stale DRAM cannot hide a short read.
                        stage.arena.fill_(1024)
                        torch.cuda.synchronize()
                        row = read_one(
                            agent, stage, local, remote_list, src, dst, chunk, window, seq
                        )
                        seq += 1
                        if not torch.equal(torch.stack(tuple(caches.values())), expected):
                            raise ArithmeticError((pages, chunk, window, trial))
                        if trial >= 0:
                            print(
                                json.dumps(dict(trial=trial, position=pos, verified=True, **row)),
                                file=f,
                            )
                    f.flush()
                peer.write(sys.stdout, "VERIFIED", pages)
                del expected
        peer.write(sys.stdout, "CONSUMED", seq)
        if int(peer.read(sys.stdin, "RELEASED")) != seq:
            raise RuntimeError("Producer release count disagreement")
        meta = dict(
            seed=args.seed,
            shape=SHAPE,
            layers=LAYERS,
            trials=args.trials,
            warmups=2,
            device=args.device,
            windows=args.windows,
            policies=args.policies,
            engine=ENGINE if args.engine else None,
            ucx_split_batch_size=args.ucx_split_batch_size,
            transport="UCX TCP",
            verified_notifications=seq,
        )
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    finally:
        agent.release_dlist_handle(local)
        agent.release_dlist_handle(remote_list)
        agent.remove_remote_agent(name)
        agent.deregister_memory(reg)
        stage.module.close()


def controller(args):
    cfg = json.loads(args.hosts.read_text())
    if (
        cfg["prefill"]["ip"] == cfg["decode"]["ip"]
        or Path(args.run).name != args.run
        or args.run in ("", ".", "..")
    ):
        raise ValueError("Provide two hosts and a new run label")

    def start(role):
        node = cfg[role]
        gpu = str(node.get("gpu", 0))
        argv = [
            "benchmarks.ops.guard",
            "--gpus",
            gpu,
            "--timeout",
            "1400",
            ".venv-engine/bin/python",
            "-Bu",
            "-m",
            "benchmarks.ops.kv",
            "--role",
            role,
            "--device",
            node["device"],
            "--gpu",
            gpu,
            "--trials",
            str(args.trials),
            "--seed",
            str(args.seed),
            "--out",
            node["output"] + "/" + args.run,
        ]
        if args.windows:
            argv.append("--windows")
        if args.policies:
            argv.append("--policies")
        if args.engine:
            argv.append("--engine")
        if args.ucx_split_batch_size is not None:
            argv.extend(("--ucx-split-batch-size", str(args.ucx_split_batch_size)))
        return subprocess.Popen(
            remote(node, argv, cfg.get("ssh_config")),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    with start("prefill") as src, start("decode") as dst:
        try:
            peer.write(dst.stdin, "MEMORY", peer.read(src.stdout, "MEMORY"))
            for pages in ENGINE_SWEEP if args.engine else SWEEP:
                if int(peer.read(dst.stdout, "VERIFIED")) != pages:
                    raise RuntimeError("Incomplete trial group")
                print("VERIFIED", pages, "pages", flush=True)
            count = peer.read(dst.stdout, "CONSUMED")
            peer.write(src.stdin, "CONSUMED", count)
            peer.write(dst.stdin, "RELEASED", peer.read(src.stdout, "RELEASED"))
        finally:
            for proc in (dst, src):
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
            for proc in (dst, src):
                try:
                    proc.wait(timeout=80)
                except subprocess.TimeoutExpired:
                    proc.terminate()
        if src.returncode or dst.returncode:
            raise RuntimeError("Peer benchmark subprocess failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", type=Path)
    p.add_argument("--run", default="peer")
    p.add_argument("--role", choices=["prefill", "decode"])
    p.add_argument("--seed", type=int, default=30110)
    p.add_argument("--trials", type=int, default=13)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--windows", action="store_true")
    group.add_argument("--policies", action="store_true")
    group.add_argument(
        "--engine", action="store_true", help="Use vLLM 0.35.0 agent and descriptor settings"
    )
    p.add_argument("--ucx-split-batch-size", type=split_threshold)
    args = p.parse_args()
    if args.ucx_split_batch_size is not None and not args.engine:
        p.error("Use --engine when tuning UCX")
    if args.trials < 1:
        p.error("Positive trial count required")
    if not args.role:
        return controller(args)
    peer.prepare(args)
    if args.engine:
        os.environ["UCX_TLS"] = ENGINE["tls"]
    (produce if args.role == "prefill" else consume)(args)


if __name__ == "__main__":
    main()
