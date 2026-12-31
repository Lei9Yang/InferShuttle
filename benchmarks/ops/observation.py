"""Optional host timeline of a complete service READ. No CUDA synchronization added."""

import json
from time import perf_counter_ns

from infer.operators.pipeline import Batch, WindowedReads


class ObservedReads(WindowedReads):
    """One aggregate record per request, no ids or addresses. Homogeneous TP1 only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.open = {}
        self.finished = {}

    def make_prepped_xfer(self, op, lh, local, rh, remote, notif_msg=b""):
        start = perf_counter_ns()
        handle = super().make_prepped_xfer(op, lh, local, rh, remote, notif_msg)
        prep = perf_counter_ns() - start
        # Every full-layer transfer has a unique first destination page
        # until the parent connector has returned it to the scheduler.
        self.open[handle] = dict(
            first_page=int(local[0]) % self.stage.blocks,
            pages=len(local) // self.stage.layers,
            reads=len(handle.parts) if isinstance(handle, Batch) else 1,
            prep_us=prep / 1000,
            polls=0,
            peak_active=0,
            poll_us=0,
            max_gap_us=0,
            first_us=None,
        )
        return handle

    def transfer(self, h):
        d = self.open[h]
        d["start"] = perf_counter_ns()
        status = super().transfer(h)
        now = perf_counter_ns()
        d.update(submit_us=(now - d["start"]) / 1000, last=now)
        return status

    def check_xfer_state(self, h):
        d = self.open[h]
        start = perf_counter_ns()
        status = super().check_xfer_state(h)
        now = perf_counter_ns()
        d["polls"] += 1
        d["peak_active"] = max(d["peak_active"], len(self.open))
        d["max_gap_us"] = max(d["max_gap_us"], (start - d["last"]) / 1000)
        d["poll_us"] += (now - start) / 1000
        d["last"] = now
        if d["first_us"] is None and (status == "DONE" or (isinstance(h, Batch) and h.events)):
            d["first_us"] = (now - d["start"]) / 1000
        if status == "DONE":
            d["last_us"] = (now - d["start"]) / 1000
        return status

    def release_xfer_handle(self, h):
        super().release_xfer_handle(h)
        d = self.open.pop(h, None)
        if d and "last_us" in d:
            self.finished[d.pop("first_page")] = d

    def finish_copy(self, host_ids, device_ids):
        start = perf_counter_ns()
        super().finish_copy(host_ids, device_ids)
        done = perf_counter_ns()
        d = self.finished.pop(int(host_ids[0]))
        if len(host_ids) != d["pages"]:
            raise RuntimeError("Only complete TP1 copies can be timed")
        d.pop("last")
        d.update(wait_us=(done - start) / 1000, total_us=(done - d.pop("start")) / 1000)
        print("DI_KV_TIMING", json.dumps(d, separators=(",", ":")), flush=True)

    def drain_unclaimed(self):
        super().drain_unclaimed()
        self.finished.clear()
