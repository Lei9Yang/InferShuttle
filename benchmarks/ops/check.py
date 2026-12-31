"""Eager, signed-zero, nonfinite, epoch wrap and data-varying mixed-graph gate."""

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

from benchmarks.p1.check_tp import SIZES, TYPES, check, stress
from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce, P, Z, runtime
from infer.operators.push import FIRST_SLOT, GRIDS, SLOT_BYTES, dispatch

EXACT = tuple(2048 * b for b in (*range(1, 9), 16))
BOUNDARIES = sorted(set(SIZES + EXACT + (4112, 6144 - 16, 8208, 16400, 20480, 24576, 28672)))
MODES = ("push-grid", "push-auto")


def special(kernel, rank, stream, mode, f):
    """Compare all finite signed outputs bitwise. NaN payloads need not match."""
    import torch

    pool = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    for size in EXACT:
        width = size // 2
        # Rotate all 65536 bit patterns through each word position. Include
        # all-ones send words (escape), all-zero sends, and negative zero.
        data = torch.empty((4, width), device="cuda", dtype=torch.bfloat16)
        y = torch.empty_like(data[0])
        tests = 0
        for start in range(0, len(pool) + 3 * width, width):
            if start < len(pool):
                i = torch.arange(start, start + width, device="cuda") % len(pool)
                for r in range(4):
                    data[r].copy_(pool[(i + 31003 * r) % len(pool)])
            else:
                data.view(torch.int16).fill_((0, -32768, -1)[(start - len(pool)) // width])
            kernel.run(mode, data[rank].data_ptr(), y.data_ptr(), size, stream.cuda_stream)
            a, b, c, d = data.float()
            ref = ((a + b) + (c + d)).bfloat16()
            valid = (ref.view(torch.int16) == y.view(torch.int16)) | (ref.isnan() & y.isnan())
            if not valid.all():
                raise ArithmeticError((mode, rank, size, "special", start, int((~valid).sum())))
            tests += 1
        print(
            json.dumps(
                dict(
                    test="special",
                    rank=rank,
                    backend=mode,
                    bytes=size,
                    cases=tests,
                    pass_bits=True,
                )
            ),
            file=f,
            flush=True,
        )


def worker(rank, args, tmp):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method="file://" + str(tmp / "store")
    )
    major, minor = torch.cuda.get_device_capability()
    with (args.out / f"rank{rank}.jsonl").open("x") as f:
        for mode in MODES:
            kernel = AllReduce(rank, major * 10 + minor)
            if mode == "push-auto" and not kernel.native_atomics():
                raise ValueError("The ready-word path requires native P2P on every link")
            # Force uint32 doorbells through UINT_MAX -> 0 immediately.
            for slot in range(len(GRIDS)):
                addr = kernel.local.value + FIRST_SLOT + slot * SLOT_BYTES + 262144
                runtime("Memset", P(addr), 255, Z(8 * 4 * 128))
            runtime("DeviceSynchronize")
            handles = [None] * 4
            dist.all_gather_object(handles, kernel.handle)
            kernel.connect(handles)
            dist.barrier()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                check(kernel, rank, stream, mode, f, args.seed, args.repeats, sizes=BOUNDARIES)
                special(kernel, rank, stream, mode, f)
                stream.synchronize()
                if not rank:
                    print(
                        "DIRECT BF16, guards, all bit patterns and epoch wrap", mode, flush=True
                    )
                counts = list((EXACT + (16, 2032, 4112, 8176, 16400, 24576, 32752)) * 8)
                random.Random(args.seed).shuffle(counts)
                stress(kernel, rank, stream, mode, f, args.blocks, counts)
            dist.barrier()
            kernel.disconnect()
            dist.barrier()
            kernel.close()
            if not rank:
                print("VERIFIED", mode, args.blocks * 128, "mixed calls/rank", flush=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=30130)
    args = p.parse_args()
    if args.out.exists() or min(args.blocks, args.repeats) <= 0:
        p.error("Fresh directory and positive counts required")
    ensure_idle([0, 1, 2, 3], gpu_table())
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        GLOO_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="1",
    )
    import torch.multiprocessing as mp

    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="di-check-") as tmp:
        mp.spawn(worker, args=(args, Path(tmp)), nprocs=4)
    meta = dict(
        seed=args.seed,
        blocks=args.blocks,
        repeats=args.repeats,
        patterns=TYPES,
        plans={m: {n: dispatch(m, n) for n in BOUNDARIES} for m in MODES},
    )
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
