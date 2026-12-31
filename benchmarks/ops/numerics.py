"""Untimed, matched arithmetic probe for TP4 graph replay and FlashInfer PCIe.

A hash mismatch in generated text cannot tell us whether two reductions
implement the same floating-point arithmetic. Compare identical input bits
directly, independent of the continuous batching schedule.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from benchmarks.p1.check_tp import TYPES, random_case
from infer.config import ROOT
from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce

MODES = ("push", "push-auto", "flashinfer")
BATCHES = tuple(range(1, 9))


def probe(op, flash, stream, rank, batch, args, output):
    import torch
    import torch.distributed as dist

    size = 2048 * batch
    x = torch.zeros((batch, 1024), dtype=torch.bfloat16, device="cuda")
    result = torch.empty_like(x)
    if not flash.should_use(x):
        raise RuntimeError("FlashInfer rejected this shape")
    config = flash.workspace.tuned_launch_config(x)
    tactic = [int(config.variant), config.blocks, config.threads]

    def issue(mode):
        if mode == "flashinfer":
            flash.workspace.all_reduce(x, out=result)
        else:
            op.run(mode, x.data_ptr(), result.data_ptr(), size, stream.cuda_stream)

    graphs = {}
    for mode in MODES:
        issue(mode)
        stream.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        issue(mode)
        graph.capture_end()
        graphs[mode] = graph
    g = torch.Generator(device="cuda").manual_seed(args.seed + batch)
    for pat in TYPES:
        src = torch.stack([random_case(size, pat, g) for _ in range(args.repeats)])
        a, b, c, d = src.float().unbind(1)
        ref = ((a + b) + (c + d)).bfloat16()
        fp64 = src.double().sum(1).bfloat16()
        serial = (a + b + c + d).bfloat16()
        for mode in MODES:
            values = torch.empty_like(ref)
            repeated = torch.empty_like(ref)
            for rep in range(args.repeats):
                x.copy_(src[rep, rank].view_as(x))
                for out in (values, repeated):
                    result.fill_(float("nan"))
                    graphs[mode].replay()
                    out[rep].copy_(result.view(-1))
            actual = values.view(torch.int16)
            same = torch.equal(actual, repeated.view(torch.int16))
            paired = int((actual != ref.view(torch.int16)).sum())
            if not same or not values.isfinite().all() or (mode != "flashinfer" and paired):
                raise ArithmeticError((mode, rank, size, pat, paired, same))
            row = dict(
                mode=mode,
                kib=size // 1024,
                rank=rank,
                pattern=pat,
                elements=values.numel(),
                paired_bits=paired,
                paired_values=int((values != ref).sum()),
                vs_serial=int((values != serial).sum()),
                vs_fp64=int((values != fp64).sum()),
                peak_abs_vs_pair=float((values.float() - ref.float()).abs().max()),
                same_replay=same,
                tactic=tactic if mode == "flashinfer" else [],
                digest=hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest(),
            )
            print(json.dumps(row), file=output, flush=True)
    stream.synchronize()


def worker(rank, args, temp):
    import torch
    import torch.distributed as dist
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        FlashInferPcieIpcAllReduce,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method="file://" + temp)
    major, minor = torch.cuda.get_device_capability()
    op = AllReduce(rank, major * 10 + minor)
    handles = [None] * 4
    dist.all_gather_object(handles, op.handle)
    op.connect(handles)
    dist.barrier()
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
    stream = torch.cuda.Stream()
    with (
        torch.cuda.stream(stream),
        flash.capture(),
        (args.out / f"rank{rank}.jsonl").open("x") as output,
    ):
        for b in BATCHES:
            probe(op, flash, stream, rank, b, args, output)
    dist.barrier()
    flash.destroy()
    op.disconnect()
    dist.barrier()
    op.close()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--seed", type=int, default=32563)
    args = p.parse_args()
    if args.repeats <= 0 or args.out.exists():
        p.error("Use a new output directory and positive repetitions")
    ensure_idle(list(range(4)), gpu_table())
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
    with tempfile.TemporaryDirectory(prefix="di-numeric-") as tmp:
        mp.spawn(worker, args=(args, tmp + "/store"), nprocs=4)
    (args.out / "meta.json").write_text(
        json.dumps(dict(seed=args.seed, repeats=args.repeats)) + "\n"
    )
    print("VERIFIED", "graph arithmetic", flush=True)


if __name__ == "__main__":
    main()
