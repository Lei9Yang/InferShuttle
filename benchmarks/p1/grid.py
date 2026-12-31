"""One-factor CTA sweep. Each grid uses its own generation counters.

Actual production Push and the experiment share the CUDA source and address
calculations. Only gridDim.x changes. There is no benchmark-only fast path
in the application server.
"""

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

from benchmarks import decode
from infer.engine import ensure_idle, gpu_table
from infer.operators.bench import _payload
from infer.operators.cuda import AllReduce, Int, P

GRIDS = (1, 2, 4, 8)


def sweep(rank, batch, stream, nccl, flash, kernel, args, output):
    import torch
    import torch.distributed as dist

    n = batch * 2048
    threads = 128 if n == 2048 else 256

    def data(which):
        raw = bytearray(b"".join(_payload(which, n, i) for i in range(16)))
        return torch.frombuffer(raw, dtype=torch.bfloat16).view(16, batch, 1024).cuda()

    src, expected = data(rank), data(-1)
    dst = torch.empty_like(src)
    pairs = list(zip(src.unbind(), dst.unbind(), strict=True))
    if not flash.should_use(pairs[0][0]):
        raise RuntimeError("FlashInfer shape not accepted")
    kernels = {1: kernel}
    major, minor = torch.cuda.get_device_capability()
    for grid in GRIDS[1:]:
        obj = AllReduce(rank, major * 10 + minor)
        handles = [None] * 4
        dist.all_gather_object(handles, obj.handle)
        obj.connect(handles)
        dist.barrier()
        kernels[grid] = obj

    def issue(grid):
        for x, y in pairs:
            if not grid:
                flash.workspace.all_reduce(x, out=y)
            elif grid == 1:
                kernel.run("push", x.data_ptr(), y.data_ptr(), n, stream.cuda_stream)
            else:
                op = kernels[grid]
                params = op.peers + [
                    Int(rank),
                    P(x.data_ptr()),
                    P(y.data_ptr()),
                    Int(n // 16),
                    P(op.local.value + 900000),
                ]
                op.module.launch("push4", params, grid, threads, stream.cuda_stream)

    graphs = {}
    for grid in (0, *GRIDS):
        dst.zero_()
        stream.synchronize()
        dist.barrier()
        issue(grid)
        stream.synchronize()
        if not torch.equal(dst, expected):
            raise ValueError(("Direct", rank, n, grid))
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        issue(grid)
        graph.capture_end()
        graphs[grid] = graph
    rng = random.Random(271261 + n)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for trial in range(-4, 31):
        order = list(graphs)
        rng.shuffle(order)
        for position, grid in enumerate(order):
            dst.zero_()
            stream.synchronize()
            dist.barrier()
            begin.record(stream)
            for _ in range(8):
                graphs[grid].replay()
            end.record(stream)
            end.synchronize()
            duration = begin.elapsed_time(end) * 1000 / 128
            if not torch.equal(dst, expected):
                raise ValueError(("Replay", rank, n, grid, trial))
            if trial >= 0:
                print(
                    json.dumps(
                        dict(
                            rank=rank,
                            trial=trial,
                            order=position,
                            backend="flashinfer" if grid == 0 else "push",
                            threads=threads if grid else None,
                            grid=grid or None,
                            bytes=n,
                            calls=128,
                            gpu_us=duration,
                            verified=True,
                        )
                    ),
                    file=output,
                )
    output.flush()
    stream.synchronize()
    graphs.clear()
    del graph
    dist.barrier()
    for grid in GRIDS[1:]:
        kernels[grid].disconnect()
        dist.barrier()
        kernels[grid].close()
    if not rank:
        print("Verified grid", n, flush=True)


def worker(rank, args, directory):
    decode.measure = sweep
    decode.worker(rank, args, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ensure_idle([0, 1, 2, 3], gpu_table())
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
    )
    import torch.multiprocessing as mp

    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="di-grid-") as tmp:
        d = Path(tmp)
        mp.spawn(worker, args=(args, d), nprocs=4)
        for f in d.glob("rank*.jsonl"):
            (args.out / f.name).write_bytes(f.read_bytes())
        (args.out / "meta.json").write_text(
            json.dumps(dict(seed=271261, grids=GRIDS, warmups=4, repeats=31, calls=128), indent=2)
            + "\n"
        )


if __name__ == "__main__":
    main()
