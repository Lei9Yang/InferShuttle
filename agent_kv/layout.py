"""Validate the one-group, one-page-per-slot contract before issuing any DMA."""

from infer.operators.staging import wire_bytes


def storage(raw, budget, quantized):
    size = wire_bytes(raw, quantized)
    # cudaHostAlloc backs one contiguous, mapped allocation.
    if size % 4096:
        raise ValueError("Only page-aligned host slots are supported")
    count = budget // size
    if not 0 < count < 2**31:
        raise ValueError("CPU slot count is out of range")
    return count, size


def contiguous_runs(indices):
    """Coalesce adjacent destinations while preserving GPU gather order."""
    start = 0
    for stop in range(1, len(indices) + 1):
        if stop == len(indices) or indices[stop] != indices[stop - 1] + 1:
            yield start, stop - start
            start = stop


def map_pages(addresses, raw, blocks, slots, device, host_ids, load):
    """Recover physical GPU page IDs and verify every pointer, including K/V splits."""
    import numpy as np

    n = len(host_ids)
    if (
        not n
        or tuple(device.group_block_counts) != (n,)
        or tuple(device.group_data_ref_counts) != (len(addresses),)
        or device.ptrs.size != len(addresses) * n
        or device.sizes.size != len(addresses) * n
        or not np.all(device.sizes == raw)
    ):
        raise ValueError("Expected one homogeneous full-attention group")
    host = [int(v) for v in host_ids]
    if min(host) < 0 or max(host) >= slots:
        raise ValueError("CPU slot outside allocation")
    desc = np.asarray(addresses, dtype=np.uint64)
    ptrs = device.ptrs.reshape(len(addresses), n)
    ids = (ptrs[0] - desc[0, 0]) // desc[0, 1]
    if np.any(ids >= blocks) or not np.array_equal(
        ptrs, desc[:, 0:1] + desc[:, 1:2] * ids[None, :]
    ):
        raise ValueError("Inconsistent device page descriptor")
    gpu = ids.tolist()
    if len(set(gpu if load else host)) != n:
        raise ValueError("Transfer has multiple writes to a destination")
    return gpu, host
