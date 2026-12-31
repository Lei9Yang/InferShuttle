"""Exercise actual out-of-order vLLM page lists with 36 layers on one idle GPU."""

import argparse
import json
import os
from pathlib import Path

from infer.engine import ensure_idle, gpu_table


def check(quantized):
    import torch
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    from agent_kv.layout import storage
    from agent_kv.worker import PackedWorker

    torch.manual_seed(908)
    pages, layers, raw = 23, 36, 262144
    count, slot = storage(raw * layers, 512 * 1024**2, quantized)
    # Strided backing rows, with a guard at the end of every layer page.
    arena = torch.randn((layers, pages, raw // 2 + 8), device="cuda", dtype=torch.bfloat16)
    arena[0, 0, :256].zero_()
    guard = arena[:, :, -8:].clone()
    tensors = [CanonicalKVCacheTensor(t[:, :-8].view(torch.uint8), raw) for t in arena]
    kv = CanonicalKVCaches(tensors, [[CanonicalKVCacheRef(i, raw) for i in range(layers)]])
    worker = PackedWorker(kv, count, slot, quantized=quantized)
    src = [7, 3, 0, 15, 4, 1, 9, 18, 6, 16, 5, 14, 20, 17, 10, 8, 11, 2, 12]
    dst = list(reversed(src))
    host = [count - 1, 1, 2, 3, 4, 14, 15, 20, 19, 18, 17, 16, 5, 6, 7, 8, 10, 11, 12]
    expected = arena[:, src, :-8].clone()
    untouched = arena[:, [13, 19, 21, 22], :-8].clone()

    def dev(ids):
        return resolve_device_pointers(GPULoadStoreSpec(ids, [len(ids)], [0]), kv)

    def finish(job):
        worker.wait({job})
        results = worker.get_finished()
        if (
            len(results) != 1
            or not results[0].success
            or results[0].job_id != job
            or results[0].transfer_size != len(host) * slot
            or worker.get_finished()
        ):
            raise RuntimeError("Bad completion")

    try:
        worker.submit_store(1, dev(src), CPULoadStoreSpec(host))
        finish(1)
        arena[:, dst, :-8] = 0
        worker.submit_load(2, CPULoadStoreSpec(host), dev(dst))
        finish(2)
        actual = arena[:, dst, :-8].clone()
        torch.testing.assert_close(arena[:, :, -8:], guard, rtol=0, atol=0)
        torch.testing.assert_close(arena[:, [13, 19, 21, 22], :-8], untouched, rtol=0, atol=0)
        # Reuse both physical slot IDs and device pages, this time expedited.
        worker.submit_store(3, dev(dst), CPULoadStoreSpec(host))
        finish(3)
        arena[:, src, :-8] = 0
        worker.submit_load(4, CPULoadStoreSpec(host), dev(src), expedited=True)
        finish(4)
        twice = arena[:, src, :-8].clone()
        ref = expected
        if quantized:
            x = expected.float().view(-1, 256)
            scale = x.abs().amax(dim=1, keepdim=True) / 127
            scale.masked_fill_(scale == 0, 1.0)
            ref = ((x / scale).round().clamp(-127, 127) * scale).bfloat16().view_as(expected)
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        err = actual.float() - expected.float()
        return dict(
            backend="int8" if quantized else "fused",
            pages=len(host),
            layers=layers,
            values=expected.numel(),
            bytes=len(host) * slot,
            max_abs=err.abs().max().item(),
            rmse=err.square().mean().sqrt().item(),
            reference_mismatches=(actual != ref).sum().item(),
            changed_after_second=(twice != actual).sum().item(),
            guard_mismatches=(arena[:, :, -8:] != guard).sum().item(),
        )
    finally:
        worker.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ensure_idle([args.gpu], gpu_table())
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        VLLM_NO_USAGE_STATS="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )
    rows = [check(q) for q in (False, True)]
    with args.out.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    print(rows)
