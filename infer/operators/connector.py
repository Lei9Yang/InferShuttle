"""External NixlConnector for homogeneous BF16 TP1 workers on vLLM 0.35.0."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlBaseConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector as BuiltinPull,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)

from .pipeline import ADAPTIVE, WindowedReads, ucx_readback
from .staging import KVStage


class PageWorker(NixlPullConnectorWorker):
    reads_class = WindowedReads

    def initialize_host_xfer_buffer(self, kv_caches):
        extra = self.kv_transfer_config.kv_connector_extra_config
        mode = extra["di_mode"]
        if (
            self.transfer_tp_size != 1
            or self.pp_size != 1
            or self.use_mla
            or self._has_mamba
            or len(self.kv_cache_config.transfer_groups) != 1
        ):
            raise ValueError("DI KV backends require uniform dense attention, TP=PP=1")
        if mode not in ("fused", "pipeline", "int8", *ADAPTIVE):
            raise ValueError("Unsupported DI transfer mode")
        requested = extra.get("ucx_backend_params", {}).get("split_batch_size")
        if requested is not None:
            threshold, threads = ucx_readback(self.nixl_wrapper, requested)
            print(f"DI_KV_UCX split_batch_size={threshold} num_threads={threads}", flush=True)
        self.stage = KVStage(kv_caches, quantized=mode == "int8")
        self.host_xfer_buffers = self.stage.host
        # Keep the native lease and compatibility checks. A stock worker or
        # a different wire format must reject this worker at handshake.
        layout = self.stage.layout
        self.compat_hash += f"|di-v1:{mode}:{self.stage.layers}:{layout}"
        self.enforce_compat_hash = True
        chunk = int(extra["di_chunk_blocks"]) if mode in ("pipeline", "int8") else 0
        self.nixl_wrapper = self.reads_class(
            self.nixl_wrapper,
            self.stage,
            chunk,
            policy=mode if mode in ADAPTIVE else "fixed",
            audit=extra.get("di_audit", False),
        )
        self.copy_blocks = self._copy

    def _wire(self, descs):
        # Preserve the registered allocation and physical stride on both sides.
        # Only the leading bytes of each row are meaningful for INT8.
        if len(descs) != self.stage.layers or not (descs[:, 1] == self.stage.raw).all():
            raise ValueError("Expected one NIXL region per layer and matching physical pages")
        if not (descs[:, 3] == self.stage.raw * self.stage.layers).all():
            raise ValueError("NIXL page stride is incompatible with the staging arena")
        descs[:, 1] = self.stage.wire
        return descs

    def _build_fa_local(self, *args, **kwargs):
        return self._wire(super()._build_fa_local(*args, **kwargs))

    def _build_fa_remote(self, *args, **kwargs):
        return self._wire(super()._build_fa_remote(*args, **kwargs))

    def set_host_xfer_buffer_ops(self, copy_operation):
        if not self.use_host_buffer:
            raise ValueError("DI KV backends require kv_buffer_device=cpu")
        self.copy_blocks = self._copy

    def get_transfer_results(self):
        # vLLM 0.35 releases completed handles before validating leases.
        # A failed lease skips sync_recved_kv_to_device. Drain such pages
        # before the scheduler can reuse them for another request.
        try:
            return super().get_transfer_results()
        finally:
            if isinstance(self.nixl_wrapper, WindowedReads):
                self.nixl_wrapper.drain_unclaimed()

    def _copy(self, src, dst, src_ids, dst_ids, direction):
        if not len(src_ids):
            return
        if set(src) != set(self.stage.keys) or set(dst) != set(self.stage.keys):
            raise ValueError("Unsupported partial-layer transfer")
        if direction == "d2h":
            self.stage.move(src_ids, dst_ids, read_host=False)
        elif direction == "h2d":
            self.nixl_wrapper.finish_copy(src_ids, dst_ids)
        else:
            raise ValueError(f"Unknown copy direction {direction}")


class NixlConnector(BuiltinPull):
    worker_class = PageWorker

    def __init__(self, vllm_config, role, kv_cache_config):
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        NixlBaseConnector.__init__(self, vllm_config, role, kv_cache_config)
        self.connector_scheduler = None
        self.connector_worker = self.worker_class(vllm_config, self.engine_id, kv_cache_config)


NixlPullConnector = NixlConnector
