"""Bounded NIXL pulls. The last read alone is allowed to release the producer."""

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

MIB = 1024**2
ADAPTIVE = ("adaptive", "adaptive-window", "selective", "tail")


def split_threshold(value):
    """NIXL 1.5.2 UCX uses an unsigned descriptor count, independent of KV page size."""
    value = int(value)
    if not 1 <= value < 2**32:
        raise ValueError("UCX split batch size must be a positive 32-bit descriptor count")
    return value


def ucx_readback(agent, requested):
    """Validate initialized backend options, not the UCX plugin's defaults."""
    params = agent.get_backend_params("UCX")
    expected = split_threshold(requested)
    if str(params.get("split_batch_size")) != str(expected):
        raise RuntimeError("NIXL UCX backend did not accept the requested split_batch_size")
    if not str(params.get("num_threads", "")).isdigit() or int(params["num_threads"]) < 1:
        raise RuntimeError("NIXL UCX worker thread count is missing or zero")
    return expected, int(params["num_threads"])


def choose_read(pages, page_bytes, policy):
    """Compute a whole-page chunk from *remote misses*, never prompt length."""
    if pages < 1 or page_bytes < 1 or policy not in ADAPTIVE:
        raise ValueError("Invalid KV transfer extent or policy")
    payload = page_bytes * pages
    # Large transfers were faster split in isolation but stalled decode
    # under concurrent 1P1D requests. Keep bulk as the service control
    # outside the measured overlap region. Thresholds are in wire bytes.
    if pages == 1 or payload <= 28 * MIB or (policy == "selective" and payload > 112 * MIB):
        return pages, 1
    if policy == "tail" and payload > 112 * MIB:
        # Do not split beyond the largest extent from the wire experiment.
        # Leave 1/8 of the pages for the notification-bearing final READ.
        # Its submission follows the first completion and H2D enqueue.
        if payload > 896 * MIB:
            return pages, 1
        return pages - (pages + 7) // 8, 2
    target = (28 if payload <= 112 * MIB else 56) * MIB
    chunk = max(1, min(target // page_bytes, pages // 2))
    window = 2
    # Increase depth only when four READs fit the measured 224 MiB budget
    # and the notification-bearing tail can remain separate.
    if (
        policy == "adaptive-window"
        and payload >= 448 * MIB
        and pages > 4 * chunk
        and chunk * page_bytes * 4 <= 224 * MIB
    ):
        window = 4
    return chunk, window


def group_pages(local, blocks, layers):
    """Convert layer-major NIXL indices to complete logical pages.

    The permutation must be applied to *both* sides of the transfer.
    """
    pages = {}
    for index, desc in enumerate(local):
        layer, block = divmod(int(desc), blocks)
        if not 0 <= layer < layers:
            raise ValueError("Invalid local descriptor")
        row = pages.setdefault(block, {})
        if layer in row:
            raise ValueError("Duplicate region in NIXL request")
        row[layer] = index
    if not pages or any(len(row) != layers for row in pages.values()):
        raise ValueError("Only homogeneous full-layer KV requests are supported")
    return [(b, [row[layer] for layer in range(layers)]) for b, row in pages.items()]


@dataclass(eq=False)
class Batch:
    parts: list
    active: dict = field(default_factory=dict)
    handles: list = field(default_factory=list)
    events: dict = field(default_factory=dict)
    posted: int = 0
    started: float = 0.0
    complete: bool = False
    aborting: bool = False
    window: int = 2


class WindowedReads:
    """Use vLLM's existing NIXL agent for registration, leases and notifications."""

    def __init__(self, agent, stage, chunk_pages, *, window=2, policy="fixed", audit=False):
        if policy not in ("fixed", *ADAPTIVE) or (policy in ADAPTIVE and chunk_pages):
            raise ValueError("Choose either fixed or adaptive KV reads")
        self.policy = policy
        self.audit = audit or policy in ADAPTIVE
        self.inflight = set()
        if chunk_pages < 0 or window not in (1, 2, 4, 8):
            raise ValueError("Invalid chunk size or in-flight READ limit")
        self.window = window
        self.agent = agent
        self.stage = stage
        self.chunk = chunk_pages
        self.received = {}

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def make_prepped_xfer(self, op, lh, local, rh, remote, notif_msg=b""):
        if op != "READ" or len(local) != len(remote):
            raise ValueError("Expected matching NIXL READ descriptors")
        groups = group_pages(local, self.stage.blocks, self.stage.layers)
        if self.policy == "fixed":
            width, window = self.chunk or len(groups), self.window
        else:
            width, window = choose_read(
                len(groups), self.stage.wire * self.stage.layers, self.policy
            )
        parts = []
        for i in range(0, len(groups), width):
            piece = groups[i : i + width]
            ids = [k for _, indices in piece for k in indices]
            parts.append(([b for b, _ in piece], (op, lh, local[ids], rh, remote[ids])))
        if len(parts) == 1:
            handle = self.agent.make_prepped_xfer(*parts[0][1], notif_msg=notif_msg)
            if self.audit:
                self._record("BULK", parts, 1)
            return handle
        batch = Batch(parts, window=window)
        for i, (_, args) in enumerate(parts):
            try:
                # NIXL notifications free source pages. Post the last handle
                # only after every preceding remote read has completed.
                msg = notif_msg if i + 1 == len(parts) else b""
                batch.handles.append(self.agent.make_prepped_xfer(*args, notif_msg=msg))
            except Exception:
                self.release_xfer_handle(batch)
                raise
        return batch

    def _record(self, kind, parts, window):
        pages = sum(len(ids) for ids, _ in parts)
        size = pages * self.stage.wire * self.stage.layers
        print(
            f"DI_KV_{kind} chunks={len(parts)} window={window} pages={pages} bytes={size} width={len(parts[0][0])}",
            flush=True,
        )

    def _post(self, batch):
        while len(batch.active) < batch.window and batch.posted < len(batch.parts):
            n = batch.posted
            if n + 1 == len(batch.parts) and batch.active:
                break
            h = batch.handles[n]
            batch.active[n] = h
            try:
                status = self.agent.transfer(h)
                if status not in (None, "PROC", "DONE"):
                    raise RuntimeError(f"NIXL submit failed: {status}")
            except Exception:
                batch.aborting = True
                raise
            batch.posted += 1

    def transfer(self, h):
        if not isinstance(h, Batch):
            return self.agent.transfer(h)
        if h.aborting or h.started:
            raise RuntimeError("Cannot resubmit an active or released READ batch")
        if self.policy == "adaptive-window" and self.inflight:
            h.window = min(h.window, 2)
        self.inflight.add(h)
        h.started = time.perf_counter()
        self._post(h)
        if self.audit:
            self._record("PIPELINE", h.parts, h.window)
        else:
            print(f"DI_KV_PIPELINE chunks={len(h.parts)} window={h.window}", flush=True)
        return "PROC"

    def check_xfer_state(self, h):
        if not isinstance(h, Batch):
            return self.agent.check_xfer_state(h)
        if h.aborting:
            # vLLM retries release when the transport is still doing DMA.
            # Never post an unstarted read (especially the notification)
            # during that retry.
            return "ERR"
        if h.complete:
            return "DONE"
        if not h.started:
            raise RuntimeError("READ batch not submitted")
        try:
            for n, handle in list(h.active.items()):
                state = self.agent.check_xfer_state(handle)
                if state == "PROC":
                    continue
                if state != "DONE":
                    h.aborting = True
                    return state
                # Launch H2D immediately. It can run while the next NIXL READ
                # completes, on alternating CUDA streams owned by the staging area.
                pages = h.parts[n][0]
                event = self.stage.move(pages, pages, read_host=True, asynchronous=True)
                h.events.update(dict.fromkeys(pages, event))
                del h.active[n]
        except Exception:
            # A poll retry after an exception must never post the release
            # notification or mark a failed host-to-device copy complete.
            h.aborting = True
            raise
        self._post(h)
        if h.active:
            return "PROC"
        if h.posted != len(h.parts):
            raise RuntimeError("Incomplete NIXL pipeline")
        h.complete = True
        self.inflight.discard(h)
        return "DONE"

    def get_xfer_telemetry(self, h):
        if not isinstance(h, Batch):
            return self.agent.get_xfer_telemetry(h)
        records = [self.agent.get_xfer_telemetry(x) for x in h.handles]
        if any(r is None for r in records):
            return None
        return SimpleNamespace(
            xferDuration=(time.perf_counter() - h.started) * 1e6,
            postDuration=sum(r.postDuration for r in records),
            totalBytes=sum(r.totalBytes for r in records),
            descCount=sum(r.descCount for r in records),
        )

    def release_xfer_handle(self, h):
        if not isinstance(h, Batch):
            return self.agent.release_xfer_handle(h)
        if not h.complete or h.aborting:
            h.aborting = True
            for event in set(h.events.values()):
                event.synchronize()
        pending = []
        failure = None
        for handle in h.handles:
            try:
                self.agent.release_xfer_handle(handle)
            except Exception as exc:
                pending.append(handle)
                failure = exc
        h.handles = pending
        if failure is not None:
            h.aborting = True
            raise failure
        self.inflight.discard(h)
        if not h.aborting:
            self.received.update(h.events)
        h.events.clear()

    def drain_unclaimed(self):
        """End of one worker poll. Never retain a hit across page reuse."""
        if self.received:
            for event in set(self.received.values()):
                event.synchronize()
            self.received.clear()

    def finish_copy(self, host_ids, device_ids):
        needed = []
        ready = {}
        for src, dst in zip(host_ids, device_ids, strict=True):
            page = int(src)
            event = self.received.get(page)
            if event is not None:
                if src != dst:
                    raise ValueError("Pipelined physical pages must match")
                ready[page] = event
            else:
                needed.append((dst, src))
        # Keep all events reachable by drain_unclaimed on validation or
        # synchronization failure. Only consume them after successful waits.
        for event in set(ready.values()):
            event.synchronize()
        for page in ready:
            del self.received[page]
        if needed:
            self.stage.move([x for x, _ in needed], [y for _, y in needed], read_host=True)
