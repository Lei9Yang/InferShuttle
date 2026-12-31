"""Slow byte verification only. Never use for timed comparisons."""

import json

from infer.operators.connector import NixlConnector as Normal
from infer.operators.connector import PageWorker

from .equality import snapshot


class AuditWorker(PageWorker):
    def _copy(self, src, dst, src_ids, dst_ids, direction):
        super()._copy(src, dst, src_ids, dst_ids, direction)
        if not len(src_ids):
            return
        device, host = (src_ids, dst_ids) if direction == "d2h" else (dst_ids, src_ids)
        record = snapshot(self.stage, device, host)
        record["direction"] = direction
        print("DI_KV_VERIFIED", json.dumps(record, separators=(",", ":")), flush=True)


class NixlConnector(Normal):
    worker_class = AuditWorker


NixlPullConnector = NixlConnector
