"""Out-of-place BF16 AllReduce at Qwen3-0.6B decode shapes (TP4, graph replay).

The FlashInfer workspace must be tuned and admit the input. Rejection fails
the run instead of implicitly dispatching to a different kernel.
"""

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

from infer.config import parse_gpus
from infer.engine import ensure_idle, gpu_table
from infer.operators.bench import _payload
from infer.operators.cuda import AllReduce, choose_pairs

BATCHES = (1, 2, 4, 8, 16)
HIDDEN = 1024
MODES = ("nccl", "flashinfer", "push", "hierarchical")


def measure(rank, batch, stream, nccl, flash, kernel, args, output):
    import torch
    import torch.distributed as dist

    size = HIDDEN * batch * 2

    def inputs(r):
        data = bytearray(b"".join(_payload(r, size, i) for i in range(16)))
        return torch.frombuffer(data, dtype=torch.bfloat16).view(16, batch, HIDDEN).cuda()

    src, expected = inputs(rank), inputs(-1)
    dst = torch.empty_like(src)
    pairs = list(zip(src.unbind(), dst.unbind(), strict=True))
    if not flash.should_use(pairs[0][0]):
        raise RuntimeError(f"FlashInfer rejected batch {batch}")

    def issue(mode):
        for x, y in pairs:
            if mode == "nccl":
                if nccl.all_reduce(x, y, stream=stream) is None:
                    raise RuntimeError("Disabled PyNcclCommunicator")
            elif mode == "flashinfer":
                flash.workspace.all_reduce(x, out=y)
            else:
                kernel.run(mode, x.data_ptr(), y.data_ptr(), size, stream.cuda_stream)

    graphs = {}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for mode in MODES:
        dist.barrier()
        issue(mode)
        stream.synchronize()
        if not torch.equal(dst, expected):
            raise RuntimeError(f"Incorrect warmup {mode} on {rank}")
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        issue(mode)
        g.capture_end()
        graphs[mode] = g
    rng = random.Random(args.seed + batch)
    for trial in range(-3, args.trials):
        order = list(MODES)
        rng.shuffle(order)
        for mode in order:
            dst.zero_()
            stream.synchronize()
            dist.barrier()
            t0 = time.perf_counter_ns()
            start.record(stream)
            for _ in range(4):
                graphs[mode].replay()
            end.record(stream)
            end.synchronize()
            wall = (time.perf_counter_ns() - t0) / 1000 / 64
            gpu = start.elapsed_time(end) * 1000 / 64
            if not torch.equal(dst, expected):
                raise RuntimeError(f"Graph mismatch {mode} {rank} {trial}")
            if trial >= 0:
                output.write(
                    json.dumps(
                        dict(
                            rank=rank,
                            trial=trial,
                            backend=mode,
                            execution="graph",
                            bytes=size,
                            calls=64,
                            gpu_us=gpu,
                            wall_us=wall,
                            exact=True,
                        )
                    )
                    + "\n"
                )


def worker(rank, args, workdir):
    import torch
    import torch.distributed as dist
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        FlashInferPcieIpcAllReduce,
    )
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method="file://" + str(workdir / "c10d")
    )
    group = dist.group.WORLD
    gpu_group = dist.new_group(backend="nccl")
    major, minor = torch.cuda.get_device_capability()
    kernel = AllReduce(rank, major * 10 + minor)
    handles = [None] * 4
    dist.all_gather_object(handles, kernel.handle)
    kernel.connect(handles)
    dist.barrier()
    for sender in range(4):
        if sender == rank:
            row = kernel.probe()
        dist.barrier()
    costs = [None] * 4
    dist.all_gather_object(costs, row)
    kernel.masks = choose_pairs(costs)
    nccl = PyNcclCommunicator(group=group, device=device)
    flash = FlashInferPcieIpcAllReduce(group=gpu_group, tune_group=group, device=device)
    flash.setup(
        hidden_dim=HIDDEN,
        dtype=torch.bfloat16,
        capture_sizes=BATCHES,
        tune_cache=workdir / "tune.json",
    )
    if not flash.initialized or nccl.disabled:
        raise RuntimeError("Required backend unavailable")
    stream = torch.cuda.Stream()
    with (
        torch.cuda.stream(stream),
        flash.capture(),
        (workdir / f"rank{rank}.jsonl").open("x") as output,
    ):
        for batch in BATCHES:
            measure(rank, batch, stream, nccl, flash, kernel, args, output)
            if not rank:
                print("Verified AllReduce batch", batch, flush=True)
        stream.synchronize()
    dist.barrier()
    flash.destroy()
    nccl.destroy()
    dist.barrier()
    if not rank:
        (workdir / "probe.json").write_text(
            json.dumps(dict(masks=kernel.masks, directed_us=costs))
        )
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--trials", default=21, type=int)
    p.add_argument("--seed", default=2612, type=int)
    args = p.parse_args()
    gpus = parse_gpus(args.gpus)
    if len(gpus) != 4 or args.trials < 1 or args.out.exists():
        p.error("Use 4 idle GPUs, positive trials and a new output directory")
    table = gpu_table()
    ensure_idle(gpus, table)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpus,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        NCCL_IB_DISABLE="1",
        NCCL_P2P_LEVEL="PHB",
        NCCL_RAS_ENABLE="0",
        NCCL_SOCKET_IFNAME="=lo",
        GLOO_SOCKET_IFNAME="lo",
        VLLM_HOST_IP="127.0.0.1",
    )
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix="di-decode-") as tmp:
        workdir = Path(tmp)
        mp.spawn(worker, args=(args, workdir), nprocs=4)
        meta = dict(
            gpus=gpus,
            gpu_table=table,
            p2p="PHB",
            trials=args.trials,
            seed=args.seed,
            hidden=HIDDEN,
            batches=BATCHES,
            warmup_rounds=3,
            **json.loads((workdir / "probe.json").read_text()),
        )
        args.out.mkdir(parents=True)
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (args.out / "ranks.jsonl").open("x") as f:
            for rank in range(4):
                f.write((workdir / f"rank{rank}.jsonl").read_text())


if __name__ == "__main__":
    main()
