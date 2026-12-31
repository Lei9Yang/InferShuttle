"""Nsight Compute application ranges, all GPUs in a single local process.

One identical CUDA Graph per rank. Access remote allocations through enabled
CUDA peer links, rather than IPC between processes. Each range contains only
the four graph launches and synchronization. Rank 0 is the sampled device.
"""

import argparse
import ctypes
import os
import time

from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce, Int, P, runtime

READY_SIZES = (2048, 4096, 8192, 16384, 32768)
READY_MODES = ("push", "push-grid", "push-auto")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", type=int, choices=[1, 8], default=1)
    p.add_argument(
        "--ready", action="store_true", help="Compare old Push, grid dispatch and ready words"
    )
    a = p.parse_args()
    if a.ready and a.grid != 1:
        p.error("Use automatic grids for --ready")
    a.calls = 128
    for _ in range(12):
        table = gpu_table()
        if all(x["gpu_util_pct"] <= 10 for x in table.values()):
            break
        time.sleep(0.4)
    ensure_idle([0, 1, 2, 3], table)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0,1,2,3", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1"
    )
    import torch

    driver = ctypes.CDLL("libcuda.so.1")
    devices = range(4)
    kernels = []
    streams = []
    for i in devices:
        with torch.cuda.device(i):
            torch.cuda.set_device(i)
            torch.empty(1, device=f"cuda:{i}")
            torch.cuda.synchronize(i)
            major, minor = torch.cuda.get_device_capability(i)
            kernel = AllReduce(i, major * 10 + minor)
            kernel.masks = (3, 1)
            kernels.append(kernel)
            streams.append(torch.cuda.Stream())
    for i in devices:
        with torch.cuda.device(i):
            for j in devices:
                if i != j:
                    runtime("DeviceEnablePeerAccess", j, 0)
            kernels[i].peers = [k.local for k in kernels]
    if a.ready and not AllReduce.native_atomics():
        raise ValueError("Need native P2P for the ready-word range")
    modes = READY_MODES if a.ready else (("push", "hierarchical") if a.grid == 1 else ("push",))
    for n in READY_SIZES if a.ready else (2048, 8192, 32768):
        for mode in modes:
            graphs = []
            buffers = []
            for i in devices:
                with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                    src = torch.full((a.calls, n // 2), i + 1, dtype=torch.bfloat16, device=i)
                    dst = torch.zeros_like(src)
                    buffers.append((src, dst))
                    x = src.data_ptr()
                    y = dst.data_ptr()
                    streams[i].synchronize()
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    for j in range(a.calls):
                        if a.grid == 1:
                            kernels[i].run(mode, x + j * n, y + j * n, n, streams[i].cuda_stream)
                        else:
                            op = kernels[i]
                            params = op.peers + [
                                Int(i),
                                P(x + j * n),
                                P(y + j * n),
                                Int(n // 16),
                                P(op.local.value + 900000),
                            ]
                            op.module.launch(
                                "push4",
                                params,
                                8,
                                128 if n <= 2048 else 256,
                                streams[i].cuda_stream,
                            )
                    graph.capture_end()
                    graphs.append(graph)
            for rep in range(3):
                for i in devices:
                    with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                        buffers[i][1].zero_()
                        streams[i].synchronize()
                if rep == 2:
                    torch.cuda.set_device(0)
                    if driver.cuProfilerStart():
                        raise RuntimeError("Could not start counter range")
                for i in devices:
                    with torch.cuda.device(i), torch.cuda.stream(streams[i]):
                        graphs[i].replay()
                for i in devices:
                    streams[i].synchronize()
                if rep == 2:
                    torch.cuda.set_device(0)
                    if driver.cuProfilerStop():
                        raise RuntimeError("Could not stop counter range")
                for i in devices:
                    with torch.cuda.device(i):
                        if not bool((buffers[i][1] == 10).all()):
                            raise RuntimeError((mode, n, i, rep))
            del graph, graphs
            print("Verified", mode, n, flush=True)
    for i in devices:
        with torch.cuda.device(i):
            kernels[i].peers.clear()
            kernels[i].close()
    print("Pass validated", flush=True)


if __name__ == "__main__":
    main()
