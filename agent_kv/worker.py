"""A page-major CPU KV arena for the project's existing CUDA copy kernels."""

import torch
from vllm.v1.kv_offload.base import OffloadingWorker, TransferResult

from infer.operators.cuda import CudaModule, Int, P, Z, ref, runtime
from infer.operators.staging import wire_bytes

from .layout import contiguous_runs, map_pages


class PackedWorker(OffloadingWorker):
    """One dense TP1 group. A stream per direction plus an expedited load stream."""

    batch = 16

    def __init__(self, kv, slots, slot_bytes, *, quantized):
        if len(kv.group_data_refs) != 1 or not kv.group_data_refs[0]:
            raise ValueError("Expected one non-empty KV group")
        refs = kv.group_data_refs[0]
        tensors = [kv.tensors[r.tensor_idx].tensor for r in refs]
        self.blocks = tensors[0].shape[0]
        self.device = tensors[0].device
        self.raw = refs[0].page_size_bytes
        self.layers = len(refs)
        self.quantized = quantized
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.total_bytes = slots * slot_bytes
        self.host = P()
        self.mapped = P()
        self.kv = kv
        self.addresses = []
        for r, t in zip(refs, tensors, strict=True):
            if (
                r.page_size_bytes != self.raw
                or t.element_size() != 1
                or not t.is_cuda
                or t.device != self.device
                or t.shape[0] != self.blocks
                or t.stride(0) < self.raw
                or t.stride(0) % 16
                or t.data_ptr() % 16
                or t[0].numel() != self.raw
                or not t[0].is_contiguous()
            ):
                raise ValueError("Expected aligned, unpadded and homogeneous page tensors")
            self.addresses.append((t.data_ptr(), t.stride(0)))
        if (
            len(set(self.addresses)) != len(refs)
            or self.blocks >= 2**31
            or wire_bytes(self.raw, quantized) * self.layers != slot_bytes
        ):
            raise ValueError("Unsupported KV layout or slot packing")
        sm = torch.cuda.get_device_capability(self.device)
        self.module = CudaModule("kv.cu", sm[0] * 10 + sm[1])
        self.pending = {}
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(3)]
        self.rows = torch.tensor(self.addresses, dtype=torch.int64, device=self.device)
        self.scratch = {}
        try:
            # Exactly one persistent, page-aligned allocation. INT8 holds just the
            # packet and its FP32 scales, without any BF16 row tail.
            runtime("HostAlloc", ref(self.host), Z(self.total_bytes), Int(2))
            runtime("HostGetDevicePointer", ref(self.mapped), self.host, Int(0))
        except Exception:
            self.shutdown()
            raise

    def _copy_packets(self, src, slots, stream, load):
        for offset, size in contiguous_runs(slots):
            gpu = P(src.data_ptr() + offset * self.slot_bytes)
            cpu = P(self.host.value + slots[offset] * self.slot_bytes)
            dst, origin = (gpu, cpu) if load else (cpu, gpu)
            runtime(
                "MemcpyAsync",
                dst,
                origin,
                Z(size * self.slot_bytes),
                Int(1 if load else 2),
                P(stream.cuda_stream),
            )

    def _launch(self, stream, gpu, cpu, load, scratch):
        index = list(zip(gpu, range(len(gpu)) if self.quantized else cpu, strict=True))
        pairs = torch.tensor(index, dtype=torch.int32, pin_memory=True).to(
            device=self.device, non_blocking=True
        )
        if self.quantized and load:
            self._copy_packets(scratch, cpu, stream, True)
        width = self.raw // 2
        tile = 256 if self.quantized else 2048
        args = [
            P(self.rows.data_ptr()),
            P(pairs.data_ptr()),
            P(scratch.data_ptr()) if self.quantized else self.mapped,
            Int(self.layers),
            Int(width),
            Int(int(load)),
        ]
        self.module.launch(
            "quant_copy" if self.quantized else "fused_copy",
            args,
            len(gpu) * self.layers * ((width + tile - 1) // tile),
            256,
            stream.cuda_stream,
        )
        if self.quantized and not load:
            self._copy_packets(scratch, cpu, stream, False)

    def _submit(self, job_id, pointers, spec, load, expedited=False):
        if job_id in self.pending or not self.host.value:
            raise RuntimeError("Duplicate job or closed CPU arena")
        gpu, cpu = map_pages(
            self.addresses, self.raw, self.blocks, self.slots, pointers, spec.block_ids, load
        )
        queue = 2 if expedited else int(load)
        stream = self.streams[queue]
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            if self.quantized and queue not in self.scratch:
                self.scratch[queue] = torch.empty(
                    (self.batch, self.slot_bytes), dtype=torch.uint8, device=self.device
                )
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            step = self.batch if self.quantized else len(cpu)
            for i in range(0, len(cpu), step):
                self._launch(
                    stream, gpu[i : i + step], cpu[i : i + step], load, self.scratch.get(queue)
                )
            end.record(stream)
        self.pending[job_id] = (start, end, len(cpu) * self.slot_bytes)
        return True

    def submit_store(self, job_id, device_ptrs, dst_spec):
        return self._submit(job_id, device_ptrs, dst_spec, False)

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False):
        return self._submit(job_id, device_ptrs, src_spec, True, expedited)

    def get_finished(self):
        results = []
        for job, (start, end, nbytes) in list(self.pending.items()):
            if end.query():
                results.append(TransferResult(job, True, nbytes, start.elapsed_time(end) / 1000))
                del self.pending[job]
        return results

    def wait(self, job_ids):
        for job in job_ids:
            if job in self.pending:
                self.pending[job][1].synchronize()

    def shutdown(self):
        for stream in self.streams:
            stream.synchronize()
        self.pending.clear()
        self.scratch.clear()
        if self.host.value:
            runtime("FreeHost", self.host)
            self.host = P()
        self.module.close()
