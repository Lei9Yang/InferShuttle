"""Deterministic dispatch. No collective tuning or CPU synchronization on the hot path."""

from functools import lru_cache
from typing import NamedTuple

SLOT_BYTES = 512 * 1024
FIRST_SLOT = 1 << 20  # Legacy doorbells, link probe and timeout flags.
GRIDS = (1, 2, 4, 8)
# Frozen after the independent search. Index by 2 KiB decode batch.
# Every entry has a private mailbox and per-lane bank selector.
READY_KIB = (2, 4, 6, 8, 10, 12, 14, 16, 32)
READY_THREADS = (64, 64, 64, 32, 32, 32, 64, 64, 128)
SCRATCH_BYTES = FIRST_SLOT + (len(GRIDS) + len(READY_KIB)) * SLOT_BYTES
CUSTOM_TP = ("push", "hierarchical", "push-grid", "push-auto")
TP_MODES = ("default", "nccl", "flashinfer", *CUSTOM_TP)


class Launch(NamedTuple):
    name: str
    blocks: int
    threads: int
    offset: int = 0


@lru_cache(maxsize=4096)
def dispatch(mode, size):
    if size <= 0 or size > 32768 or size % 16:
        raise ValueError("Expected 16-byte aligned TP4 payload within 32 KiB")
    threads = 128 if size <= 2048 else 256
    if mode == "push":
        return Launch("push4", 1, threads)
    if mode == "hierarchical":
        return Launch("pair4", 1, threads)
    if mode == "push-auto":
        if size % 1024 == 0 and size // 1024 in READY_KIB:
            i = READY_KIB.index(size // 1024)
            t = READY_THREADS[i]
            return Launch(
                "push_ready4", size // (t * 4), t, FIRST_SLOT + (len(GRIDS) + i) * SLOT_BYTES
            )
        mode = "push-grid"
    if mode == "push-grid":
        # One independent IPC ring per grid. The producer/consumer partition
        # of the buffer may change when we switch grids between graph replays.
        slot = max(0, (size - 1).bit_length() - 12)
        return Launch("push4", GRIDS[slot], threads, FIRST_SLOT + slot * SLOT_BYTES)
    raise ValueError(f"Unknown TP4 kernel {mode}")
