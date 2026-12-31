"""Four independent CUDA IPC ranks for Nsight Systems.
For Nsight Compute use range_tp with application-range replay instead.
"""

import argparse
import os
import tempfile
from pathlib import Path

from benchmarks import decode
from infer.engine import ensure_idle, gpu_table
from infer.operators.bench import _payload


def measure(rank, batch, stream, nccl, flash, kernel, args, output):
    import torch
    import torch.distributed as dist

    if batch not in (1, 4, 16):
        return
    size = 2048 * batch

    def inputs(r):
        buf = bytearray(b"".join(_payload(r, size, j) for j in range(16)))
        return torch.frombuffer(buf, dtype=torch.bfloat16).view(16, batch, 1024).cuda()

    src = inputs(rank)
    target = inputs(-1)
    dst = torch.empty_like(src)
    pairs = list(zip(src.unbind(), dst.unbind(), strict=True))
    if not flash.should_use(pairs[0][0]):
        raise RuntimeError("Unmatched FlashInfer shape")

    def run(mode, steps):
        for x, y in pairs[:steps]:
            if mode == "nccl":
                if nccl.all_reduce(x, y, stream=stream) is None:
                    raise RuntimeError("Disabled communicator")
            elif mode == "flashinfer":
                flash.workspace.all_reduce(x, out=y)
            else:
                kernel.run(mode, x.data_ptr(), y.data_ptr(), size, stream.cuda_stream)

    def verify(n):
        stream.synchronize()
        if not torch.equal(dst[:n], target[:n]):
            raise RuntimeError(f"Collective mismatch on rank {rank}")

    for mode in args.modes.split(","):
        dist.barrier()
        run(mode, 16)
        verify(16)
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        run(mode, 16)
        graph.capture_end()
        graph.replay()
        verify(16)
        for trial in range(args.trials):
            dst.zero_()
            stream.synchronize()
            dist.barrier()
            label = f"p1/tp/{rank}/{mode}/{size}/{trial}"
            with torch.cuda.nvtx.range(label):
                graph.replay()
                stream.synchronize()
            verify(16)
        dist.barrier()
    if rank == 0:
        print("TP profile output verified", size, flush=True)


def worker(rank, args, workdir):
    decode.measure = measure
    decode.worker(rank, args, workdir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=9)
    p.add_argument("--modes", default=",".join(decode.MODES))
    args = p.parse_args()
    if not set(args.modes.split(",")) <= set(decode.MODES) or args.trials < 1:
        p.error("Invalid measurement")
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

    with tempfile.TemporaryDirectory(prefix="di-profile-") as tmp:
        mp.spawn(worker, args=(args, Path(tmp)), nprocs=4)
    print("TP profile complete", flush=True)


if __name__ == "__main__":
    main()
