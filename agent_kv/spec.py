"""vLLM 0.35 OffloadingSpec. The native CPU manager owns all keys and eviction."""

import hashlib
import json
import time

from vllm.v1.kv_offload.base import OffloadingWorker
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec


def log_event(path, kind, ctx=None, **fields):
    if not path:
        return
    row = dict(event=kind, at=time.monotonic(), **fields)
    if ctx is not None:
        row["ref"] = hashlib.sha256(ctx.req_id.encode()).hexdigest()[:16]
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


class AgentManager(CPUOffloadingManager):
    """vLLM LRU owns slot allocation, pinning, lease expiry and all transfers."""

    def __init__(self, path, *args, reserve_fraction=0.0, **kwargs):
        self.log_path = path
        super().__init__(*args, **kwargs)
        if not 0 <= reserve_fraction < 1:
            raise ValueError("Invalid CPU reservation fraction")
        self.quota = int(self._num_chunks * reserve_fraction)

    def on_new_request(self, req_context):
        result = super().on_new_request(req_context)
        hints = req_context.kv_hints
        log_event(
            self.log_path,
            "start",
            req_context,
            actions=[a.action_type for a in hints.actions] if hints else [],
            leases=len(self._retention._leases),
        )
        return result

    def prepare_store(self, keys, req_context, *, trigger):
        if self.quota and self._retention._leases:
            self._retention.sweep_expired()
            if any(name.startswith("di.reserve.") for name in self._retention._leases):
                from .admission import admit

                original = list(keys)
                keys = admit(
                    original,
                    lookup=self._policy.get,
                    leased=self._retention._key_to_leases,
                    available=self._get_num_free_chunks() + self._num_evictable_cache_chunks,
                    quota=self.quota,
                    position=req_context.get_offload_key_position,
                )
                if len(keys) < len(original):
                    log_event(
                        self.log_path,
                        "skip",
                        req_context,
                        pages=len(original) - len(keys),
                        writing=self._num_write_pending_chunks,
                    )
        result = super().prepare_store(keys, req_context, trigger=trigger)
        if result is not None and result.evicted_keys:
            log_event(self.log_path, "evict", req_context, pages=len(result.evicted_keys))
        return result

    def complete_store(self, keys, req_context, *, trigger, success=True):
        super().complete_store(keys, req_context, trigger=trigger, success=success)
        log_event(self.log_path, "store", req_context, pages=len(keys), success=success)

    def complete_load(self, keys, req_context):
        super().complete_load(keys, req_context)
        log_event(self.log_path, "load", req_context, pages=len(keys))

    def on_request_finished(self, req_context):
        super().on_request_finished(req_context)
        if not self.log_path:
            return
        leases = self._retention._leases
        log_event(
            self.log_path,
            "finish",
            req_context,
            leases=len(leases),
            protected=sum(
                self._policy.get(k) is not None for k in self._retention._key_to_leases
            ),
            tracked=len(self._retention._key_to_leases),
            resident=self._num_chunks - self._get_num_free_chunks(),
            writing=self._num_write_pending_chunks,
        )

    def reset_cache(self):
        super().reset_cache()
        log_event(self.log_path, "reset")


class AgentOffloadingSpec(CPUOffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        self.path = self.extra_config.get("agent_events")
        self.backend = self.extra_config.get("agent_backend", "native")
        if self.backend not in ("native", "fused", "int8"):
            raise ValueError("Unsupported agent storage format")
        if self.backend != "native":
            from .layout import storage

            if (
                config.parallel.world_size != 1
                or self.blocks_per_chunk != 1
                or len(config.groups) != 1
                or config.model.dtype != "bfloat16"
                or config.groups[0].sliding_window_size_in_chunks is not None
                or config.canonical_layout
                or self.async_init
            ):
                raise ValueError("Packed KV requires TP1 BF16 full attention, one page per slot")
            if config.worker_kv_bytes_per_block:
                self.num_chunks, self.kv_bytes_per_chunk = storage(
                    config.worker_kv_bytes_per_block,
                    int(self.extra_config["cpu_bytes_to_use"]),
                    self.backend == "int8",
                )
                self.cpu_page_size_per_worker = self.kv_bytes_per_chunk
                self.cpu_info = CPUOffloadingInfo.from_config(
                    config, self.num_chunks, self.kv_bytes_per_chunk
                )

    def get_manager(self):
        if self._manager is None:
            fraction = self.extra_config.get("agent_reserve_fraction", 0.0)
            if self.path or fraction:
                if fraction and (self.eviction_policy != "lru" or len(self.config.groups) != 1):
                    raise ValueError("Reserve mode requires LRU and one full-attention group")
                self._manager = AgentManager(
                    self.path,
                    num_chunks=self.num_chunks,
                    reserve_fraction=fraction,
                    cache_policy=self.eviction_policy,
                    enable_events=self.kv_events_config.enable_kv_cache_events,
                    store_threshold=int(self.extra_config.get("store_threshold", 0)),
                    info=self.cpu_info,
                )
            else:
                super().get_manager()
            log_event(
                self.path,
                "capacity",
                backend=self.backend,
                slots=self.num_chunks,
                slot_bytes=self.kv_bytes_per_chunk,
                blocks_per_slot=self.blocks_per_chunk,
            )
        return self._manager

    def create_worker(self, kv_caches):
        if self.backend == "native":
            worker = super().create_worker(kv_caches)
        else:
            from .worker import PackedWorker

            worker = PackedWorker(
                kv_caches,
                self.num_chunks,
                self.kv_bytes_per_chunk,
                quantized=self.backend == "int8",
            )
        log_event(
            self.path,
            "worker",
            arena_bytes=self.num_chunks * self.kv_bytes_per_chunk,
            backend=self.backend,
            tensors=len(kv_caches.tensors),
            groups=len(kv_caches.group_data_refs),
            layout=[list(t.tensor.shape) for t in kv_caches.tensors[:2]],
        )
        return ObservedWorker(self.path, worker) if self.path else worker


class ObservedWorker(OffloadingWorker):
    """Timing from the transfer implementation, plus host-side completion delay."""

    def __init__(self, path, worker):
        self.path = path
        self.worker = worker
        self.jobs = {}

    def start_deferred_setup(self):
        return self.worker.start_deferred_setup()

    def is_ready(self):
        return self.worker.is_ready()

    def submit_store(self, job_id, device_ptrs, dst_spec):
        started = time.monotonic()
        ok = self.worker.submit_store(job_id, device_ptrs, dst_spec)
        if ok:
            self.jobs[job_id] = ("d2h", len(dst_spec.block_ids), started)
        return ok

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False):
        started = time.monotonic()
        ok = self.worker.submit_load(job_id, src_spec, device_ptrs, expedited)
        if ok:
            self.jobs[job_id] = ("h2d", len(src_spec.block_ids), started)
        return ok

    def wait(self, job_ids):
        self.worker.wait(job_ids)

    def get_finished(self):
        import resource

        finished = self.worker.get_finished()
        for result in finished:
            kind, pages, started = self.jobs.pop(result.job_id)
            scratch = getattr(self.worker, "scratch", {})
            log_event(
                self.path,
                kind,
                pages=pages,
                bytes=result.transfer_size,
                seconds=result.transfer_time,
                success=result.success,
                wall_s=time.monotonic() - started,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                scratch_bytes=sum(t.numel() * t.element_size() for t in scratch.values()),
            )
        return finished

    def shutdown(self):
        self.worker.shutdown()
