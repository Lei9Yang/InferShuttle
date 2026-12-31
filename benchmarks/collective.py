"""Matched 4-rank, BF16, out-of-place CUDA graph and eager benchmarks."""

import argparse
import ctypes as C
import json
import multiprocessing as mp
import os
import random
import time
import traceback
from pathlib import Path

from infer.config import parse_gpus
from infer.engine import ensure_idle, gpu_table
from infer.operators.bench import UID, _nccl, _payload, _rounding_payload
from infer.operators.cuda import AllReduce, Int, P, Z, allocate, choose_pairs, ref, runtime

SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 262144, 1048576, 4194304)


def backends(size, sweep):
    modes = ["nccl"]
    if AllReduce.accepts(size):
        modes += ["push", "hierarchical"]
        if sweep and size in (2048, 8192, 32768):
            modes += [f"fixed-{p}{c}" for p in (1, 2, 3) for c in (1, 2, 3) if p != c]
    return modes


def schedule(size, trials, sweep, seed):
    rng = random.Random(seed + size)
    for trial in range(-1, trials):
        choices = [(m, e) for m in backends(size, sweep) for e in ("graph", "eager")]
        rng.shuffle(choices)
        for m, e in choices:
            yield trial, m, e


def _worker(rank, pipe, barrier, trials, sweep, seed):
    try:
        runtime("SetDevice", rank)
        major, minor, stream = Int(), Int(), P()
        runtime("DeviceGetAttribute", ref(major), 75, rank)
        runtime("DeviceGetAttribute", ref(minor), 76, rank)
        kernel = AllReduce(rank, major.value * 10 + minor.value)
        uid = UID()
        if not rank:
            _nccl("GetUniqueId", ref(uid))
        pipe.send((kernel.handle, bytes(uid)))
        handles, token = pipe.recv()
        kernel.connect(handles)
        barrier.wait()
        for sender in range(4):
            if sender == rank:
                pipe.send(kernel.probe())
            barrier.wait()
        masks = choose_pairs(pipe.recv())
        comm = P()
        _nccl("CommInitRank", ref(comm), 4, UID.from_buffer_copy(token), rank)
        runtime("StreamCreateWithFlags", ref(stream), 1)
        start, end = P(), P()
        runtime("EventCreate", ref(start))
        runtime("EventCreate", ref(end))
        capacity = max(SIZES) * 4
        src, dst = allocate(capacity), allocate(capacity)
        for size in (16, 4080, 32768):
            runtime("Memcpy", src, _rounding_payload(rank, size), Z(size), 1)
            for mode in ("push", "hierarchical"):
                kernel.run(mode, src.value, dst.value, size, stream.value)
                runtime("StreamSynchronize", stream)
                host = C.create_string_buffer(size)
                runtime("Memcpy", host, dst, Z(size), 2)
                if host.raw != _rounding_payload(-1, size):
                    raise RuntimeError("BF16 rounding mismatch")
        rows = []
        for size in SIZES:
            count = min(16, capacity // size)
            total = count * size
            inputs = b"".join(_payload(rank, size, j) for j in range(count))
            expected = b"".join(_payload(-1, size, j) for j in range(count))
            runtime("Memcpy", src, inputs, Z(total), 1)
            host = C.create_string_buffer(total)
            graphs = {}

            def direct(mode, n=count, length=size):
                kernel.masks = tuple(map(int, mode[-2:])) if mode.startswith("fixed-") else masks
                op = "hierarchical" if mode.startswith("fixed-") else mode
                for i in range(n):
                    x = src.value + i * length
                    y = dst.value + i * length
                    if op == "nccl":
                        _nccl(
                            "AllReduce", P(x), P(y), Z(length // 2), Int(9), Int(0), comm, stream
                        )
                    else:
                        kernel.run(op, x, y, length, stream.value)

            for mode in backends(size, sweep):
                barrier.wait()
                direct(mode)
                runtime("StreamSynchronize", stream)
                graph, instance = P(), P()
                runtime("StreamBeginCapture", stream, Int(1))
                direct(mode)
                runtime("StreamEndCapture", stream, ref(graph))
                runtime("GraphInstantiateWithFlags", ref(instance), graph, C.c_ulonglong(0))
                runtime("GraphDestroy", graph)
                graphs[mode] = instance
            for trial, mode, execution in schedule(size, trials, sweep, seed):
                runtime("MemsetAsync", dst, 0, Z(total), stream)
                runtime("StreamSynchronize", stream)
                barrier.wait()
                t0 = time.perf_counter_ns()
                runtime("EventRecord", start, stream)
                for _ in range(4):
                    if execution == "graph":
                        runtime("GraphLaunch", graphs[mode], stream)
                    else:
                        direct(mode)
                runtime("EventRecord", end, stream)
                runtime("EventSynchronize", end)
                wall = (time.perf_counter_ns() - t0) / 1000
                dt = C.c_float()
                runtime("EventElapsedTime", ref(dt), start, end)
                runtime("Memcpy", host, dst, Z(total), 2)
                if host.raw != expected:
                    raise RuntimeError(f"Mismatch at {rank=} {mode=} {size=} {trial=}")
                if trial >= 0:
                    rows.append(
                        dict(
                            rank=rank,
                            trial=trial,
                            backend=mode,
                            execution=execution,
                            bytes=size,
                            calls=count * 4,
                            gpu_us=dt.value * 1000 / (count * 4),
                            wall_us=wall / (count * 4),
                            exact=True,
                        )
                    )
            for g in graphs.values():
                runtime("GraphExecDestroy", g)
        barrier.wait()
        kernel.disconnect()
        barrier.wait()
        kernel.close()
        _nccl("CommDestroy", comm)
        runtime("Free", src)
        runtime("Free", dst)
        runtime("EventDestroy", start)
        runtime("EventDestroy", end)
        runtime("StreamDestroy", stream)
        pipe.send(rows)
    except BaseException:
        barrier.abort()
        pipe.send(traceback.format_exc())
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpus", default="0,1,2,3")
    cli.add_argument("--trials", type=int, default=21)
    cli.add_argument("--seed", type=int, default=2612)
    cli.add_argument("--p2p", choices=("auto", "PHB"), default="PHB")
    cli.add_argument("--sweep", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    gpus = parse_gpus(args.gpus)
    if len(gpus) != 4 or args.trials < 1 or args.out.exists():
        cli.error("provide 4 GPUs, positive trials and a new output directory")
    table = gpu_table()
    ensure_idle(gpus, table)
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=args.gpus,
        NCCL_IB_DISABLE="1",
        NCCL_RAS_ENABLE="0",
        NCCL_SOCKET_IFNAME="=lo",
    )
    if args.p2p == "auto":
        os.environ.pop("NCCL_P2P_LEVEL", None)
    else:
        os.environ["NCCL_P2P_LEVEL"] = args.p2p
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=100)
    pipes, procs = [], []

    def recv(c):
        if not c.poll(300):
            raise TimeoutError("rank did not reply")
        val = c.recv()
        if isinstance(val, str):
            raise RuntimeError(val)
        return val

    try:
        for rank in range(4):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker, args=(rank, child, barrier, args.trials, args.sweep, args.seed)
            )
            proc.start()
            child.close()
            pipes.append(parent)
            procs.append(proc)
        regs = [recv(c) for c in pipes]
        for c in pipes:
            c.send(([r[0] for r in regs], regs[0][1]))
        costs = [recv(c) for c in pipes]
        for c in pipes:
            c.send(costs)
        data = [recv(c) for c in pipes]
        for proc in procs:
            proc.join(25)
            if proc.exitcode != 0:
                raise RuntimeError(f"rank exit {proc.exitcode}")
        args.out.mkdir(parents=True)
        meta = dict(
            gpus=gpus,
            gpu_table=table,
            p2p=args.p2p,
            trials=args.trials,
            seed=args.seed,
            masks=choose_pairs(costs),
            directed_us=costs,
            sweep=args.sweep,
            rounding_checked=[16, 4080, 32768],
            warmup_rounds=1,
        )
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (args.out / "ranks.jsonl").open("x") as out:
            for rank in data:
                for row in rank:
                    out.write(json.dumps(row) + "\n")
        print(
            "verified ranks", len(data), "samples per rank", len(data[0]), "masks", meta["masks"]
        )
    finally:
        for p in pipes:
            p.close()
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(3)


if __name__ == "__main__":
    main()
