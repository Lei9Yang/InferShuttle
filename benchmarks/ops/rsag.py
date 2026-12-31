"""Isolated ReduceScatter + AllGather comparison. Use benchmarks.ops.guard on four idle GPUs."""

import argparse
import ctypes
import hashlib
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from infer.config import ROOT
from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce, Int, P, Z, runtime
from infer.operators.push import SLOT_BYTES, Launch, dispatch

from . import tp

BATCHES = (4, 8, 16)
THREADS = (32, 64, 128, 256)
FILES = (
    "benchmarks/ops/rsag.py",
    "benchmarks/ops/rsag.cuh",
    "benchmarks/ops/tp.py",
    "benchmarks/p1/check_tp.py",
    "infer/operators/allreduce.cu",
    "infer/operators/cuda.py",
    "infer/operators/push.py",
)


def plans(choices=None):
    """A dedicated ring per extent and grid. No production workspace reuse."""
    if choices is not None and (
        len(choices) != len(BATCHES) or any(t not in THREADS for t in choices)
    ):
        raise ValueError("Specify one legal CTA width per message")
    result = {}
    offset = AllReduce.scratch
    for index, batch in enumerate(BATCHES):
        size = 2048 * batch
        rows = {"push-auto": dispatch("push-auto", size)}
        for width in THREADS if choices is None else [choices[index]]:
            blocks, remainder = divmod(size // 16, width)
            if remainder or not 1 <= blocks <= 64 or 2 * size > SLOT_BYTES:
                raise ValueError("Incomplete coverage")
            rows["rsag-" + str(width) if choices is None else "rsag"] = Launch(
                "rsag_word4", blocks, width, offset
            )
            offset += SLOT_BYTES
        result[batch] = rows
    return result


class Probe(AllReduce):
    extra_source = Path(__file__).with_suffix(".cuh").read_bytes()
    scratch = AllReduce.scratch + len(THREADS) * len(BATCHES) * SLOT_BYTES

    def launch(self, plan, src, dst, size, stream):
        if plan.name != "rsag_word4":
            return super().launch(plan, src, dst, size, stream)
        if (
            not self.native_atomics()
            or plan.threads not in THREADS
            or not 1 <= plan.blocks <= 64
            or plan.threads * plan.blocks * 16 != size
            or plan.offset < AllReduce.scratch
            or plan.offset + 2 * size > self.scratch
        ):
            raise ValueError("Invalid RSAG launch or missing P2P capability")
        bases = [P(self.peers[self.rank ^ i].value + plan.offset) for i in range(4)]
        self._launch(plan, bases, src, dst, size, stream)

    def verify_empty(self):
        # All ranks have completed both phases. No flag or data may survive.
        n = self.scratch - AllReduce.scratch
        data = ctypes.create_string_buffer(n)
        runtime(
            "Memcpy", ctypes.cast(data, P), P(self.local.value + AllReduce.scratch), Z(n), Int(2)
        )
        if data.raw != bytes(n):
            raise ArithmeticError("Stale RSAG mailbox")


def stress(op, stream, launches):
    import torch

    # Reuse the same mailbox with changing inputs on every invocation.
    n = 48
    cases = 0
    for batch, entries in launches.items():
        size = 2048 * batch
        x = torch.arange(n * size // 2, device="cuda").view(n, -1) % 29 - 14
        x += torch.arange(n, device="cuda")[:, None] % 9
        y = (x + op.rank).bfloat16()
        output = torch.empty_like(y)
        for label, launch in entries.items():
            if label == "push-auto":
                continue
            output.fill_(float("nan"))
            for row in range(n):
                op.launch(
                    launch, y[row].data_ptr(), output[row].data_ptr(), size, stream.cuda_stream
                )
            if not torch.equal(output, (4 * x + 6).bfloat16()):
                raise ArithmeticError((label, size, "back-to-back"))
            cases += n
    stream.synchronize()
    return cases


def worker(rank, args, tmp, launches):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method="file://" + str(tmp / "store")
    )
    major, minor = torch.cuda.get_device_capability()
    op = Probe(rank, major * 10 + minor)
    handles = [None] * 4
    dist.all_gather_object(handles, op.handle)
    op.connect(handles)
    dist.barrier()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), (args.out / f"direct{rank}.jsonl").open("x") as fp:
        tp.direct(op, rank, stream, launches, args.seed, fp)
        cases = stress(op, stream, launches)
    dist.barrier()
    op.verify_empty()
    dist.barrier()
    if not rank:
        print("DIRECT FP32 reference, guards, stress and empty mailboxes", cases, flush=True)
    if args.trials:
        from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
            FlashInferPcieIpcAllReduce,
        )

        flash = FlashInferPcieIpcAllReduce(
            group=dist.new_group(backend="nccl"),
            tune_group=dist.group.WORLD,
            device=torch.device("cuda", rank),
        )
        flash.setup(
            hidden_dim=1024,
            dtype=torch.bfloat16,
            capture_sizes=BATCHES,
            tune_cache=args.out.resolve() / "tune.json",
        )
        if not flash.initialized:
            raise RuntimeError("FlashInfer did not initialize")
        # Only use the existing holdout timer and its pre-selected FI controls.
        timer = SimpleNamespace(stage="holdout", out=args.out, seed=args.seed, trials=args.trials)
        with (
            torch.cuda.stream(stream),
            flash.capture(),
            (args.out / f"rank{rank}.jsonl").open("x") as fp,
        ):
            for batch, variants in launches.items():
                tp.timing(rank, batch, stream, flash, op, timer, variants, fp)
                if not rank:
                    print("VERIFIED", batch * 2, "KiB", flush=True)
        dist.barrier()
        flash.destroy()
    dist.barrier()
    op.verify_empty()
    (args.out / f"guard{rank}.json").write_text(
        json.dumps(
            dict(rank=rank, stress=cases, cleared=True, native_atomics=op.native_atomics())
        )
        + "\n"
    )
    dist.barrier()
    op.disconnect()
    dist.barrier()
    op.close()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--trials", type=int, default=0, help="0 runs the correctness gate alone")
    p.add_argument("--choice", help="Comma-separated frozen CTA widths for 8,16,32 KiB")
    args = p.parse_args()
    if args.out.exists() or args.trials < 0:
        p.error("Need a fresh directory and a nonnegative trial count")
    choices = list(map(int, args.choice.split(","))) if args.choice else None
    launches = plans(choices)
    table = gpu_table()
    ensure_idle(tp.DEVICES, table)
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

    args.out.mkdir(parents=True)
    meta = dict(
        stage="rsag",
        seed=args.seed,
        trials=args.trials,
        warmup=tp.WARMUP,
        calls=tp.CALLS,
        plans=launches,
        choices=choices,
        devices=table,
        versions={
            pkg: version(pkg)
            for pkg in ("torch", "vllm", "flashinfer-python", "nvidia-nccl-cu13", "ai-dynamo")
        },
        sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES},
    )
    with tempfile.TemporaryDirectory(prefix="di-ops-rsag-") as tmp:
        mp.spawn(worker, args=(args, Path(tmp), launches), nprocs=4)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
