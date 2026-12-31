"""Exact pairing reference, absolute error, and data-varying generation stress for TP4."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from infer.engine import ensure_idle, gpu_table
from infer.operators.cuda import AllReduce

SIZES = (16, 32, 240, 512, 1008, 2048, 2064, 4080, 4096, 8192, 16384, 32752, 32768)
MASKS = ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))
TYPES = ("normal", "discrete", "powers", "cancel", "mixed")


def random_case(size, pattern, g):
    import torch

    shape = (4, size // 2)

    def rand():
        return torch.randn(shape, device="cuda", generator=g)

    x = rand()
    if pattern == "discrete":
        x = (x * 48).round()
    if pattern == "powers":
        x = torch.sign(x) * torch.exp2((rand() * 7).trunc().clamp(-24, 24))
    if pattern == "cancel":
        x[0] *= 2048
        x[1] = -x[0]
        x[2] *= 0.001
        x[3] *= 2
    if pattern == "mixed":
        x *= torch.tensor([0.01, -1, 10, -100.0], device="cuda")[:, None]
    return x.bfloat16().contiguous()


def check(kernel, rank, stream, mode, f, seed, reps, sizes=SIZES):
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    for rep in range(reps):
        kernel.masks = MASKS[rep % 6]
        mask = kernel.masks[0] if mode == "hierarchical" else 1
        for size in sizes:
            for pattern in TYPES:
                inputs = random_case(size, pattern, g)
                x = inputs[rank]
                dst = torch.full((size // 2 + 16,), 43, dtype=x.dtype, device="cuda")
                y = dst[8:-8]
                kernel.run(mode, x.data_ptr(), y.data_ptr(), size, stream.cuda_stream)
                a, b, c, d = [u.float() for u in inputs]
                # Pairing can change the low bits before the single BF16 round.
                paired = {1: ((a + b) + (c + d)), 2: ((a + c) + (b + d)), 3: ((a + d) + (b + c))}[
                    mask
                ]
                ref = paired.bfloat16()
                high = inputs.double().sum(dim=0)
                error = (y.double() - high).abs()
                valid = high.abs() > 1e-6
                bad = int((y != ref).sum().item())
                guards = bool((dst[:8] == 43).all() and (dst[-8:] == 43).all())
                row = dict(
                    test="random",
                    backend=mode,
                    rank=rank,
                    trial=rep,
                    shape=pattern,
                    bytes=size,
                    masks=list(kernel.masks) if mode == "hierarchical" else [],
                    elements=y.numel(),
                    pair_errors=bad,
                    fp64_round_differences=int((y != high.bfloat16()).sum().item()),
                    guard=guards,
                    max_abs=error.max().item(),
                    relative_count=int(valid.sum().item()),
                    max_rel=(error[valid] / high[valid].abs()).max().item() if valid.any() else 0,
                    sq_error=(error**2).sum().item(),
                    sq_reference=(high**2).sum().item(),
                )
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
                if bad or not guards:
                    raise ArithmeticError(row)
        f.flush()


def stress(kernel, rank, stream, mode, f, blocks, counts=None):
    import torch

    kernel.masks = (3, 1)
    # The four sources use bounded, exactly representable nonconstant integers.
    # Every invocation and replay has a different payload from its predecessor.
    counts = counts or (2048, 8192, 32768, 4080) * 32
    widths = [n // 2 for n in counts]
    n = sum(widths)
    src = torch.empty(n, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    base = torch.arange(n, device="cuda", dtype=torch.int32).remainder_(23).sub_(11)
    slots = list(zip(src.split(widths), dst.split(widths), counts, strict=True))

    def issue():
        for x, y, size in slots:
            kernel.run(mode, x.data_ptr(), y.data_ptr(), size, stream.cuda_stream)

    src.zero_()
    issue()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    issue()
    g.capture_end()
    for j in range(blocks):
        offset = j % 97 - 48
        src.copy_(base + (offset if rank == 0 else rank))
        dst.fill_(float("nan"))
        if j % 64 == 0:
            issue()
        else:
            g.replay()
        valid = torch.equal((base * 4 + offset + 6).bfloat16(), dst)
        if not valid:
            raise ArithmeticError((mode, rank, j))
        if (j + 1) % 128 == 0 or j + 1 == blocks:
            r = dict(
                test="stress",
                backend=mode,
                rank=rank,
                block_end=j + 1,
                calls=(j + 1) * len(slots),
                checked_elements=(j + 1) * n,
                eager_blocks=j // 64 + 1,
                exact=valid,
            )
            print(json.dumps(r), file=f, flush=True)
    stream.synchronize()


def worker(rank, args, tmp):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method="file://" + str(tmp / "store")
    )
    major, minor = torch.cuda.get_device_capability()
    with (args.out / f"rank{rank}.jsonl").open("x") as f:
        for mode in ("push", "hierarchical"):
            kernel = AllReduce(rank, major * 10 + minor)
            handles = [None] * 4
            dist.all_gather_object(handles, kernel.handle)
            kernel.connect(handles)
            dist.barrier()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                check(kernel, rank, stream, mode, f, args.seed, args.repeats)
                stream.synchronize()
                if not rank:
                    print("Random references verified", mode, flush=True)
                stress(kernel, rank, stream, mode, f, args.blocks)
            dist.barrier()
            kernel.disconnect()
            dist.barrier()
            if not rank:
                print("Verified continuous calls", mode, args.blocks * 128, flush=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=271261)
    args = p.parse_args()
    if args.blocks <= 0 or args.repeats <= 0:
        p.error("Positive counts required")
    ensure_idle([0, 1, 2, 3], gpu_table())
    if any(AllReduce.accepts(b) for b in (0, 1, 15, 17, 32767, 32769, 65536)) or not all(
        AllReduce.accepts(b) for b in SIZES
    ):
        raise ValueError("Dispatch contract")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        GLOO_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="1",
    )
    import torch.multiprocessing as mp

    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="check-tp-") as tmp:
        mp.spawn(worker, args=(args, Path(tmp)), nprocs=4)
    (args.out / "meta.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                blocks=args.blocks,
                repeats=args.repeats,
                sizes=SIZES,
                patterns=TYPES,
                masks=MASKS,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
