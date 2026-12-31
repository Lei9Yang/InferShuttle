"""TP4 correctness gate, search and fresh-communicator holdout. Run via ops.guard."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from importlib.metadata import version
from pathlib import Path

from benchmarks.p1.check_tp import TYPES, random_case
from infer.config import ROOT
from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce, P
from infer.operators.push import SLOT_BYTES, Launch, dispatch

DEVICES = [0, 1, 2, 3]
BATCHES = (1, 2, 4, 8, 16)
WARMUP = 4
CALLS = 128


def candidates(stage, size):
    options = {mode: dispatch(mode, size) for mode in ("push", "push-grid")}
    if stage == "shard":
        for shape in ("w4x4", "w4x2", "w4x1", "c4x2", "c4x1", "c2x1", "w2x1"):
            vec = int(shape[1]) * 4
            unroll = int(shape[3])
            total = (size + vec * unroll - 1) // (vec * unroll)
            for threads in (32, 64, 128, 256):
                if threads > total or (threads == 32 and shape.startswith("c")):
                    continue
                blocks = (total + threads - 1) // threads
                if blocks > 32 or (shape.startswith("w") and blocks * threads > 2048):
                    continue
                name = f"shard_{shape}"
                key = f"{name}-{blocks}x{threads}"
                options[key] = Launch(name, blocks, threads)
    if stage in ("tag", "group"):
        suffix = "_group" if stage == "group" else ""
        for name in (
            f"tag2{suffix}",
            f"tag3{suffix}",
            f"tag2{suffix}_split",
            f"tag3{suffix}_split",
        ):
            width = int(name[3])
            total = (
                (size + width * 64 - 1) // (width * 64) * (96 if name.endswith("_split") else 32)
            )
            for threads in (64, 128, 256, 512):
                blocks = (total + threads - 1) // threads
                if blocks > 128:
                    continue
                options[f"{name}-{blocks}x{threads}"] = Launch(name, blocks, threads)
        # Hold the strongest barrier-based candidate from the first sweep fixed.
        if size <= 16384:
            options["shard-c2"] = Launch("shard_c2x1", size // 1024, 128)
    if stage == "ready":
        for name in (
            "ready4",
            "ready8",
            "ready4_ind",
            "ready8_ind",
            "ready4_split",
            "ready8_split",
        ):
            width = int(name[5])
            total = (
                (size + width * 32 - 1) // (width * 32) * (96 if name.endswith("_split") else 32)
            )
            for threads in (64, 128, 256, 512):
                blocks = (total + threads - 1) // threads
                if blocks > 128:
                    continue
                options[f"{name}-{blocks}x{threads}"] = Launch(name, blocks, threads)
        if size <= 16384:
            options["shard-c2"] = Launch("shard_c2x1", size // 1024, 128)
    if stage == "match":
        for name in ("ready4", "ready8", "ready4_ind", "ready8_ind"):
            for threads in (32, 64, 128, 256):
                blocks = (size // int(name[5]) + threads - 1) // threads
                if blocks <= 128:
                    options[f"{name}-{blocks}x{threads}"] = Launch(name, blocks, threads)
    if stage == "holdout":
        options["push-auto"] = dispatch("push-auto", size)
    return options


def explicit_tactics(stage, batch):
    """Extra matched search. Preserve the independently autotuned default as well."""
    if stage == "match":
        opts = [(0, b, t) for b in (4, 8, 16, 32, 64, 96, 128) for t in (64, 128)]
        opts.extend([(0, 2, 1024), (0, 2, 256)])
        if batch >= 4:
            opts.extend((1, b, t) for b in (16, 32, 64, 96) for t in (64, 128))
        return {"fi-" + "-".join(map(str, v)): v for v in opts}
    if stage == "holdout":
        # Frozen per-shape winners in the independent 23-trial FI sweep.
        fixed = {
            1: (0, 4, 128),
            2: (0, 96, 64),
            3: (0, 128, 64),
            4: (0, 128, 64),
            5: (0, 128, 64),
            6: (0, 96, 64),
            7: (0, 128, 64),
            8: (0, 96, 64),
            16: (1, 96, 64),
        }
        return {"fi-fixed": fixed[batch]}
    return {}


def direct(op, rank, stream, plans, seed, f):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    for batch, arms in plans.items():
        size = 2048 * batch
        for pattern in TYPES:
            x = random_case(size, pattern, gen)
            a, b, c, d = x.float()
            expected = ((a + b) + (c + d)).bfloat16()
            out = torch.empty(size // 2 + 16, device="cuda", dtype=x.dtype)
            for label, plan in arms.items():
                out.fill_(43)
                y = out[8:-8]
                op.launch(plan, x[rank].data_ptr(), y.data_ptr(), size, stream.cuda_stream)
                if (
                    not torch.equal(y, expected)
                    or not (out[:8] == 43).all()
                    or not (out[-8:] == 43).all()
                ):
                    raise ArithmeticError((rank, label, pattern, size))
            print(
                json.dumps(
                    dict(
                        test="eager", rank=rank, bytes=size, pattern=pattern, verified=list(arms)
                    )
                ),
                file=f,
            )
        f.flush()


def timing(rank, batch, stream, flash, op, args, plans, f):
    import torch
    import torch.distributed as dist

    size = 2048 * batch
    shape = (16, batch, 1024)
    base = (
        torch.arange(16 * batch * 1024, device="cuda", dtype=torch.int32).reshape(shape) % 17 - 8
    )
    src = (base + rank).bfloat16()
    dst = torch.empty_like(src)
    pairs = list(zip(src.unbind(), dst.unbind(), strict=True))
    if not flash.should_use(pairs[0][0]):
        raise RuntimeError(f"Untuned or rejected shape {size}")

    from flashinfer.comm.pcie_ipc_tuning import tactic_to_config

    tactics = explicit_tactics(args.stage, batch)
    baseline = {label: tactic_to_config(tactic) for label, tactic in tactics.items()}
    tuned = flash.workspace.tuned_launch_config(pairs[0][0])
    actual = [int(tuned.variant), tuned.blocks, tuned.threads]
    launches = [None] * 4
    dist.all_gather_object(launches, actual)
    if any(plan != actual for plan in launches):
        raise ValueError("Inconsistent tuning decisions")
    if not rank:
        with (args.out / "tactics.jsonl").open("a") as audit:
            print(json.dumps(dict(batch=batch, autotuned=actual, explicit=tactics)), file=audit)

    def issue(label):
        for x, y in pairs:
            if label == "flashinfer" or label in baseline:
                flash.workspace.all_reduce(x, out=y, config=baseline.get(label))
            else:
                op.launch(plans[label], x.data_ptr(), y.data_ptr(), size, stream.cuda_stream)

    graphs = {}
    expected = (4 * base + 6).bfloat16()
    for label in ("flashinfer", *baseline, *plans):
        dst.fill_(float("nan"))
        stream.synchronize()
        dist.barrier()
        issue(label)
        if not torch.equal(dst, expected):
            raise ArithmeticError(("warmup", rank, label, size))
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        issue(label)
        graph.capture_end()
        dst.fill_(float("nan"))
        graph.replay()
        if not torch.equal(dst, expected):
            raise ArithmeticError(("graph", rank, label, size))
        graphs[label] = graph
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rng = random.Random(args.seed + batch)
    for trial in range(-WARMUP, args.trials):
        order = list(graphs)
        rng.shuffle(order)
        delta = (trial * 7) % 53 - 26
        src.copy_(base + rank + (delta if not rank else 0))
        expected = (4 * base + 6 + delta).bfloat16()
        for position, label in enumerate(order):
            dst.fill_(float("nan"))
            stream.synchronize()
            dist.barrier()
            start.record(stream)
            for _ in range(CALLS // len(pairs)):
                graphs[label].replay()
            end.record(stream)
            end.synchronize()
            us = start.elapsed_time(end) * 1000 / CALLS
            if not torch.equal(dst, expected):
                raise ArithmeticError(("replay", rank, label, size, trial))
            if trial >= 0:
                print(
                    json.dumps(
                        dict(
                            rank=rank,
                            trial=trial,
                            order=position,
                            backend=label,
                            bytes=size,
                            gpu_us=us,
                            verified=True,
                        ),
                        separators=(",", ":"),
                    ),
                    file=f,
                )
    f.flush()
    stream.synchronize()
    graphs.clear()
    del graph
    dist.barrier()


class Experiments(AllReduce):
    """Compile the discarded variants only when explicitly searching."""

    extra_source = Path(__file__).with_name("variants.cuh").read_bytes()

    def launch(self, plan, src, dst, size, stream):
        name, blocks, threads, offset = plan
        if name in ("push4", "pair4", "push_ready4"):
            return super().launch(plan, src, dst, size, stream)
        if offset < AllReduce.scratch or offset + SLOT_BYTES > self.scratch:
            raise ValueError("Search ring overlaps production state")
        bases = [P(x.value + offset) for x in self.peers]
        if name.startswith("shard"):
            vec, unroll = int(name[-3]) * 4, int(name[-1])
            if not offset or threads % 32 or size > blocks * threads * vec * unroll:
                raise ValueError("Incomplete shard plan")
            if blocks > 64 or ("_w" in name and blocks * threads > 2048):
                raise ValueError("Too many independent signals")
            bases = [bases[self.rank ^ i] for i in range(4)]
        elif name.startswith("ready"):
            width = int(name[5])
            warps = (size + width * 32 - 1) // (width * 32)
            needed = warps * (3 if name.endswith("_split") else 1)
            if not offset or blocks * threads < needed * 32 or not self.native_atomics():
                raise ValueError("Invalid ready-word launch or missing native P2P support")
            bases = [bases[self.rank ^ i] for i in range(4)]
        elif name.startswith("tag"):
            width = int(name[3])
            warps = (size + width * 64 - 1) // (width * 64)
            needed = warps * (3 if name.endswith("_split") else 1)
            if not offset or blocks * threads < needed * 32 or not self.native_atomics():
                raise ValueError("Unsupported in-band TP4 plan or insufficient P2P support")
            bases = [bases[self.rank ^ i] for i in range(4)]
        else:
            raise ValueError(name)
        self._launch(plan, bases, src, dst, size, stream)


def worker(rank, args, tmp, plans):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method="file://" + str(tmp / "store")
    )
    major, minor = torch.cuda.get_device_capability()

    # Search candidates use isolated rings. Production allocates only its own slots.
    class Search(AllReduce if args.stage == "holdout" else Experiments):
        scratch = max(
            AllReduce.scratch,
            max(p.offset + SLOT_BYTES for v in plans.values() for p in v.values()),
        )

    op = Search(rank, major * 10 + minor)
    handles = [None] * 4
    dist.all_gather_object(handles, op.handle)
    op.connect(handles)
    dist.barrier()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), (args.out / f"direct{rank}.jsonl").open("x") as f:
        direct(op, rank, stream, plans, args.seed, f)
        stream.synchronize()
    dist.barrier()
    if not rank:
        print("DIRECT numerical references and guards passed", flush=True)
    if args.trials:
        from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
            FlashInferPcieIpcAllReduce,
        )

        group = dist.new_group(backend="nccl")
        flash = FlashInferPcieIpcAllReduce(
            group=group, tune_group=dist.group.WORLD, device=torch.device("cuda", rank)
        )
        cache = args.out.resolve() / "tune.json"
        flash.setup(
            hidden_dim=1024, dtype=torch.bfloat16, capture_sizes=tuple(plans), tune_cache=cache
        )
        if not flash.initialized:
            raise RuntimeError("Missing tuned PCIe backend")
        with (
            torch.cuda.stream(stream),
            flash.capture(),
            (args.out / f"rank{rank}.jsonl").open("x") as f,
        ):
            for batch, arms in plans.items():
                timing(rank, batch, stream, flash, op, args, arms, f)
                if not rank:
                    print(
                        "VERIFIED",
                        batch * 2048,
                        len(arms) + 1 + len(explicit_tactics(args.stage, batch)),
                        "backends",
                        flush=True,
                    )
        dist.barrier()
        flash.destroy()
    dist.barrier()
    op.disconnect()
    dist.barrier()
    op.close()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--stage", choices=["shard", "tag", "group", "ready", "match", "holdout"], required=True
    )
    p.add_argument(
        "--trials", type=int, default=31, help="0 runs only the direct validation gate"
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--all-batches", action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.trials < 0:
        p.error("Provide a fresh directory and a nonnegative trial count")
    table = gpu_table()
    ensure_idle(DEVICES, table)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        NCCL_IB_DISABLE="1",
        NCCL_P2P_LEVEL="PHB",
        NCCL_RAS_ENABLE="0",
        NCCL_SOCKET_IFNAME="=lo",
        GLOO_SOCKET_IFNAME="lo",
        VLLM_HOST_IP="127.0.0.1",
        FLASHINFER_CACHE_DIR=str(ROOT / ".cache/flashinfer"),
    )
    import torch.multiprocessing as mp

    batches = (*range(1, 9), 16) if args.all_batches else BATCHES
    plans = {b: candidates(args.stage, 2048 * b) for b in batches}
    offset = AllReduce.scratch
    for arms in plans.values():
        for name, plan in arms.items():
            if name.startswith(("shard", "tag", "ready")):
                arms[name] = plan._replace(offset=offset)
                offset += SLOT_BYTES
    args.out.mkdir(parents=True)
    meta = dict(
        stage=args.stage,
        seed=args.seed,
        trials=args.trials,
        warmup=WARMUP,
        calls=CALLS,
        plans=plans,
        devices=table,
        versions={
            pkg: version(pkg)
            for pkg in ("torch", "vllm", "flashinfer-python", "nvidia-nccl-cu13", "ai-dynamo")
        },
        sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).resolve(),
                *(ROOT / "infer/operators" / s for s in ("cuda.py", "allreduce.cu", "push.py")),
            ]
        },
    )
    with tempfile.TemporaryDirectory(prefix="di-ops-") as tmp:
        mp.spawn(worker, args=(args, Path(tmp), plans), nprocs=4)
    if args.trials and not (args.out / "tune.json").is_file():
        raise RuntimeError("Missing fresh FlashInfer tuning record")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
