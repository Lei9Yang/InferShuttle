"""Page-major CPU transfer arena shared by the CUDA kernels and NIXL."""

from .cuda import CudaModule, Int, P, Z, ref, runtime


def wire_bytes(raw_bytes, quantized):
    if raw_bytes <= 0 or raw_bytes % 16:
        raise ValueError("KV pages must be nonempty and 16-byte aligned")
    if not quantized:
        return raw_bytes
    if raw_bytes % 512:
        raise ValueError("INT8 mode needs groups of 256 BF16 values")
    return raw_bytes // 2 + 4 * (raw_bytes // 512)


class KVStage:
    def __init__(self, caches, quantized=False):
        import torch

        first = next(iter(caches.values()))
        self.device = first.device
        self.blocks = first.shape[0]
        self.layers = len(caches)
        self.width = first[0].numel()
        self.keys = tuple(caches)
        self.quantized = quantized
        self.raw = self.width * 2
        self.wire = wire_bytes(self.raw, quantized)
        # Dense rows may have a stride larger than one layer page (a shared
        # backing store). A different logical layout at the peer is rejected.
        addresses = []
        for t in caches.values():
            if (
                not t.is_cuda
                or t.device != self.device
                or t.dtype != torch.bfloat16
                or t.shape != first.shape
                or t.stride()[1:] != first.stride()[1:]
                or t.data_ptr() % 16
                or t.stride(0) < self.width
                or t.stride(0) % 8
            ):
                raise ValueError(
                    "Expected aligned BF16 pages with a homogeneous first block axis"
                )
            expected = 1
            for stride, n in sorted(zip(t.stride()[1:], t.shape[1:], strict=True)):
                if n == 1:
                    continue
                if stride != expected:
                    raise ValueError("Padded per-token KV storage is unsupported")
                expected *= n
            addresses.append((t.data_ptr(), t.stride(0) * 2))
        self.layout = (tuple(first.shape[1:]), tuple(first.stride()[1:]))
        self.caches = caches
        self.rows = torch.tensor(addresses, dtype=torch.int64, device=self.device)
        self.arena = torch.empty(
            (self.blocks, self.layers, self.width),
            device="cpu",
            dtype=torch.bfloat16,
            pin_memory=True,
        )
        self.host = {
            k: self.arena[:, j].view(self.blocks, *first.shape[1:])
            for j, k in enumerate(self.keys)
        }
        self.mapped = P()
        runtime("HostGetDevicePointer", ref(self.mapped), P(self.arena.data_ptr()), 0)
        sm = torch.cuda.get_device_capability(self.device)
        self.module = CudaModule("kv.cu", sm[0] * 10 + sm[1])
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(2)]
        self.seq = 0
        print(
            f"DI_KV_READY layers={self.layers} blocks={self.blocks} "
            f"page_bytes={self.raw} wire_bytes={self.wire}",
            flush=True,
        )

    def move(self, device_ids, host_ids, *, read_host, asynchronous=False):
        import torch

        if len(device_ids) != len(host_ids) or not len(device_ids):
            raise ValueError("Expected matching nonempty lists of physical blocks")
        pairs = [(int(x), int(y)) for x, y in zip(device_ids, host_ids, strict=True)]
        if any(not (0 <= x < self.blocks and 0 <= y < self.blocks) for x, y in pairs):
            raise ValueError("Page index exceeds registered KV storage")
        destinations = [x if read_host else y for x, y in pairs]
        if len(set(destinations)) != len(destinations):
            raise ValueError("Multiple writers for a destination page")
        stream = self.streams[self.seq % 2]
        self.seq += 1
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                target = self.mapped
                index = pairs
                if self.quantized:
                    # Over PCIe, fine-grained reads of the per-tile scales dominate
                    # execution. Keep tile math local and DMA just the encoded prefix.
                    scratch = torch.empty(
                        (len(pairs), self.layers, self.wire),
                        device=self.device,
                        dtype=torch.uint8,
                    )
                    target = P(scratch.data_ptr())
                    index = [(block, i) for i, (block, _) in enumerate(pairs)]
                    if read_host:
                        self._packets(scratch, host_ids, stream, True)
                lookup = torch.tensor(index, dtype=torch.int32, pin_memory=True).to(
                    device=self.device, non_blocking=True
                )
                tile = 256 if self.quantized else 2048
                grid = len(pairs) * self.layers * ((self.width + tile - 1) // tile)
                args = [
                    P(self.rows.data_ptr()),
                    P(lookup.data_ptr()),
                    target,
                    Int(self.layers),
                    Int(self.width),
                    Int(int(read_host)),
                ]
                self.module.launch(
                    "quant_copy" if self.quantized else "fused_copy",
                    args,
                    grid,
                    256,
                    stream.cuda_stream,
                )
                if self.quantized and not read_host:
                    self._packets(scratch, host_ids, stream, False)
                event = stream.record_event()
        except Exception:
            # The kernel may already be queued if recording its event fails.
            # Do not let a caller recycle host pages with DMA still in flight.
            stream.synchronize()
            raise
        if self.seq == 1:
            print(
                f"DI_KV_ACTIVE direction={'h2d' if read_host else 'd2h'} "
                f"blocks={len(pairs)} bytes={self.wire * self.layers * len(pairs)}",
                flush=True,
            )
        if not asynchronous:
            event.synchronize()
        return event

    def _packets(self, scratch, host_ids, stream, read_host):
        for i, page in enumerate(host_ids):
            host = P(self.arena.data_ptr() + int(page) * self.layers * self.raw)
            device = P(scratch.data_ptr() + i * self.layers * self.wire)
            dst, src = (device, host) if read_host else (host, device)
            runtime(
                "Memcpy2DAsync",
                dst,
                Z(self.wire if read_host else self.raw),
                src,
                Z(self.raw if read_host else self.wire),
                Z(self.wire),
                Z(self.layers),
                Int(1 if read_host else 2),
                P(stream.cuda_stream),
            )
