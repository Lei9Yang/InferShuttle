"""Diagnostic only. Check the raw bits of real, non-contiguous vLLM pages.

Indexing is independent of the CUDA packing kernel. Keep only an ordered hash
of the validated physical rows. Never write keys, values or request content.
"""

import hashlib


def snapshot(stage, device_ids, host_ids):
    import torch

    slots = [int(i) for i in device_ids]
    host_slots = [int(i) for i in host_ids]
    if stage.quantized or not slots or len(slots) != len(host_slots):
        raise ValueError("Only nonempty lossless transfers can be validated")
    digest = hashlib.sha256()
    # Bound temporary allocations independently of the request length.
    width = max(1, (64 * 1024**2) // (stage.layers * stage.raw))
    with torch.inference_mode():
        for i in range(0, len(slots), width):
            ix = torch.tensor(slots[i : i + width], device=stage.device, dtype=torch.long)
            hx = torch.tensor(host_slots[i : i + width], device="cpu", dtype=torch.long)
            local = torch.stack(
                [
                    buf.as_strided((stage.blocks, stage.width), (buf.stride(0), 1)).index_select(
                        0, ix
                    )
                    for buf in stage.caches.values()
                ],
                dim=1,
            ).cpu()
            host = stage.arena.index_select(0, hx)
            if not torch.equal(local.view(torch.int16), host.view(torch.int16)):
                raise ArithmeticError("GPU and registered KV host pages differ")
            digest.update(memoryview(host.view(torch.uint8).numpy()))
    return dict(
        pages=len(slots), bytes=len(slots) * stage.layers * stage.raw, sha256=digest.hexdigest()
    )


def main():
    """Small GPU preflight. Test nontrivial stride, remapping and a one-bit error."""
    import torch

    from infer.operators.staging import KVStage

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose just one idle GPU")
    torch.manual_seed(61230)

    def padded():
        # Storage offset and physical stride differ from the dense page.
        return (
            torch.empty((12, 2, 64, 8, 128), device="cuda", dtype=torch.bfloat16)
            .random_(-99, 100)[1::2]
            .transpose(1, 2)
        )

    caches = {str(i): padded() for i in range(3)}
    stage = KVStage(caches)
    try:
        a, b, c = [3, 5, 0], [1, 4, 3], [5, 0, 2]
        stage.move(a, b, read_host=False)
        sent = snapshot(stage, a, b)
        for x in caches.values():
            x.zero_()
        stage.move(c, b, read_host=True)
        if snapshot(stage, c, b) != sent:
            raise ArithmeticError("Unstable KV transfer digest")
        stage.arena.view(torch.int16)[b[1], 0, 0].bitwise_xor_(1)
        try:
            snapshot(stage, c, b)
        except ArithmeticError:
            print("VERIFIED mapped rows, padded stride, one-bit error", flush=True)
        else:
            raise AssertionError("Injected error was missed")
    finally:
        stage.module.close()


if __name__ == "__main__":
    main()
