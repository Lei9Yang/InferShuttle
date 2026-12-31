"""Four isolated ranks. Time equal CUDA graphs and check every BF16 output."""

import ctypes as C
import json
import multiprocessing as mp
import os
import statistics
import struct
import traceback

from ..config import parse_gpus
from ..engine import ensure_idle, gpu_table
from .cuda import AllReduce, Int, P, Z, allocate, choose_pairs, invoke, ref, runtime
from .push import CUSTOM_TP, READY_KIB


def _enabled_modes(capabilities):
    if len(capabilities) != 4:
        raise ValueError("Missing TP4 capability checks")
    return tuple(m for m in CUSTOM_TP if m != "push-auto" or all(capabilities))


class UID(C.Structure):
    _fields_ = [("data", C.c_byte * 128)]


def _nccl(op, *args):
    invoke("nccl", "nccl" + op, *args)


def _payload(rank, size, index):
    # Exactly representable mixed-sign values, different on successive launches.
    def value(k, j):
        return (k + 1) * ((j + 3 * k + index) % 19 - 9)

    sample = b"".join(
        struct.pack(
            "<f", float(value(rank, j) if rank >= 0 else sum(value(k, j) for k in range(4)))
        )[2:]
        for j in range(19)
    )
    return (sample * (size // len(sample) + 1))[:size]


def _rounding_payload(rank, size):
    # Mixed powers of two. Inputs and partial sums are exact in FP32, but
    # the sum generally requires rounding to BF16 including halfway ties.
    def value(k, j):
        return ((j * (57 + k * 4) + k * 67) % 253 - 126) * 2.0 ** ((j + 3 * k) % 10 - 7)

    def rounded(x):
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        upper = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        return struct.pack("<H", upper)

    sample = b"".join(
        rounded(value(rank, j) if rank >= 0 else sum(value(k, j) for k in range(4)))
        for j in range(251)
    )
    return (sample * (size // len(sample) + 1))[:size]


def _measure(launch, stream, loops, trials):
    start = P()
    end = P()
    graph = P()
    instance = P()
    runtime("EventCreate", ref(start))
    runtime("EventCreate", ref(end))
    launch(0)
    runtime("StreamSynchronize", stream)
    runtime("StreamBeginCapture", stream, Int(1))
    for i in range(loops):
        launch(i)
    runtime("StreamEndCapture", stream, ref(graph))
    runtime("GraphInstantiateWithFlags", ref(instance), graph, C.c_ulonglong(0))
    for _ in range(3):
        runtime("GraphLaunch", instance, stream)
    samples = []
    for _ in range(trials):
        runtime("EventRecord", start, stream)
        for _ in range(4):
            runtime("GraphLaunch", instance, stream)
        runtime("EventRecord", end, stream)
        runtime("EventSynchronize", end)
        elapsed = C.c_float()
        runtime("EventElapsedTime", ref(elapsed), start, end)
        samples.append(elapsed.value * 1000 / (4 * loops))
    runtime("GraphExecDestroy", instance)
    runtime("GraphDestroy", graph)
    runtime("EventDestroy", start)
    runtime("EventDestroy", end)
    return samples


def _worker(rank, pipe, sizes, loops, trials):
    try:
        runtime("SetDevice", rank)
        major = Int()
        minor = Int()
        runtime("DeviceGetAttribute", ref(major), 75, rank)
        runtime("DeviceGetAttribute", ref(minor), 76, rank)
        kernel = AllReduce(rank, major.value * 10 + minor.value)
        uid = UID()
        if rank == 0:
            _nccl("GetUniqueId", ref(uid))
        pipe.send((kernel.handle, bytes(uid)))
        handles, raw = pipe.recv()
        kernel.connect(handles)
        pipe.recv()
        pipe.send((kernel.probe(), kernel.native_atomics()))
        costs, modes = pipe.recv()
        kernel.masks = choose_pairs(costs)
        comm = P()
        stream = P()
        _nccl("CommInitRank", ref(comm), 4, UID.from_buffer_copy(raw), rank)
        runtime("StreamCreateWithFlags", ref(stream), 1)
        src = allocate(max(sizes) * loops)
        dst = allocate(max(sizes) * loops)
        for size in (16, 4080, *sizes):
            data = _rounding_payload(rank, size)
            expected = _rounding_payload(-1, size)
            runtime("Memcpy", src, data, Z(size), 1)
            for impl in modes:
                runtime("Memset", dst, 0, Z(size))
                runtime("DeviceSynchronize")
                kernel.run(impl, src.value, dst.value, size, stream.value)
                runtime("StreamSynchronize", stream)
                host = C.create_string_buffer(size)
                runtime("Memcpy", host, dst, Z(size), 2)
                if host.raw != expected:
                    raise RuntimeError(f"{impl} rank {rank}, {size} bytes: BF16 rounding error")
        results = {}
        for size in sizes:
            count = size * loops
            data = b"".join(_payload(rank, size, i) for i in range(loops))
            expected = b"".join(_payload(-1, size, i) for i in range(loops))
            runtime("Memcpy", src, data, Z(count), 1)
            for impl in ("nccl", *modes):
                runtime("Memset", dst, 0, Z(count))
                runtime("DeviceSynchronize")

                def launch(n, impl=impl, size=size):
                    x = src.value + n * size
                    y = dst.value + n * size
                    if impl == "nccl":
                        _nccl("AllReduce", P(x), P(y), Z(size // 2), Int(9), Int(0), comm, stream)
                    else:
                        kernel.run(impl, x, y, size, stream.value)

                samples = _measure(launch, stream, loops, trials)
                host = C.create_string_buffer(count)
                runtime("Memcpy", host, dst, Z(count), 2)
                if host.raw != expected:
                    j = next(
                        i
                        for i, (x, y) in enumerate(zip(host.raw, expected, strict=True))
                        if x != y
                    )
                    raise RuntimeError(f"{impl} rank {rank}, {size} bytes: mismatch at byte {j}")
                results[(size, impl)] = samples
        pipe.send(results)
        pipe.recv()
        kernel.disconnect()
        pipe.send("unmapped")
        pipe.recv()
        kernel.close()
        _nccl("CommDestroy", comm)
        runtime("StreamDestroy", stream)
        runtime("Free", src)
        runtime("Free", dst)
    except BaseException:
        pipe.send(traceback.format_exc())
        raise


def run_tp(cfg, args):
    gpus = parse_gpus(args.gpus)
    if len(gpus) != 4 or args.trials < 1 or args.trials > 100:
        raise ValueError("Specify 4 GPUs and 1..100 trials")
    ensure_idle(gpus, gpu_table())
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=args.gpus,
        NCCL_IB_DISABLE="1",
        NCCL_RAS_ENABLE="0",
        NCCL_SOCKET_IFNAME="=lo",
        NCCL_P2P_LEVEL="PHB",
    )
    sizes = [n * 1024 for n in READY_KIB]
    loops = 16
    ctx = mp.get_context("spawn")
    procs = []
    pipes = []

    def recv(p):
        if not p.poll(100):
            raise TimeoutError("No response from communication rank")
        value = p.recv()
        if isinstance(value, str) and value != "unmapped":
            raise RuntimeError(value)
        return value

    try:
        for i in range(4):
            conn, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(i, child, sizes, loops, args.trials))
            proc.start()
            child.close()
            procs.append(proc)
            pipes.append(conn)
        regs = [recv(c) for c in pipes]
        for c in pipes:
            c.send(([r[0] for r in regs], regs[0][1]))
        costs, caps = [], []
        for c in pipes:
            c.send("probe")
            links, capable = recv(c)
            costs.append(links)
            caps.append(capable)
        modes = _enabled_modes(caps)
        first, second = choose_pairs(costs)
        for c in pipes:
            c.send((costs, modes))
        data = [recv(c) for c in pipes]
        for c in pipes:
            c.send(None)
        for c in pipes:
            recv(c)
        for c in pipes:
            c.send(None)
        for proc in procs:
            proc.join(20)
            if proc.exitcode != 0:
                raise RuntimeError(f"GPU rank failed: {proc.exitcode}")
        rows = []
        for size in sizes:
            row = {"bytes": size}
            for impl in ("nccl", *modes):
                samples = zip(*(rank[(size, impl)] for rank in data), strict=True)
                row[impl + "_us"] = round(statistics.median(max(s) for s in samples), 3)
            rows.append(row)
        print(
            json.dumps(
                {
                    "all_ranks_verified": True,
                    "custom_bf16_rounding_checked_bytes": [16, 4080, *sizes],
                    "native_p2p_atomics": all(caps),
                    "skipped": [m for m in CUSTOM_TP if m not in modes],
                    "ranks": gpus,
                    "peer_write_2mib_us": costs,
                    "hierarchy_gpu_pairs": [
                        [[gpus[i], gpus[i ^ mask]] for i in range(4) if i < (i ^ mask)]
                        for mask in (first, second)
                    ],
                    "nccl_p2p": "PHB",
                    "trials": args.trials,
                    "cuda_graph_nodes_requested": loops,
                    "collectives_per_trial": 4 * loops,
                    "results": rows,
                },
                indent=2,
            )
        )
    finally:
        for p in pipes:
            p.close()
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(3)
                if proc.is_alive():
                    proc.kill()
                    proc.join(3)
