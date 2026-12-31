"""Small NVRTC bridge. All modules are built in memory in the active CUDA context."""

import ctypes as C
import math
import statistics
import sysconfig
from functools import lru_cache
from pathlib import Path

from .push import FIRST_SLOT, SCRATCH_BYTES, SLOT_BYTES, dispatch

P = C.c_void_p
Int = C.c_int
Z = C.c_size_t
ref = C.byref


@lru_cache
def library(name):
    if name == "cuda":
        return C.CDLL("libcuda.so.1")
    base = Path(sysconfig.get_path("purelib")) / "nvidia"
    filename = f"lib{name}.so"
    if name == "nccl":
        return C.CDLL(str(base / "nccl/lib/libnccl.so.2"))
    wheel = base / "cu13/lib" / (filename + ".13")
    if wheel.is_file():
        if name == "nvrtc":
            # The CUDA pip wheel does not place its companion on LD_LIBRARY_PATH.
            for path in wheel.parent.glob("libnvrtc-builtins.so.13.*"):
                C.CDLL(str(path), mode=C.RTLD_GLOBAL)
        return C.CDLL(str(wheel))
    return C.CDLL(filename + ".12")


def invoke(lib, fn, *args):
    ret = getattr(library(lib), fn)(*args)
    if ret:
        raise RuntimeError(f"{fn} failed, status={ret}")


def runtime(fn, *args):
    invoke("cudart", "cuda" + fn, *args)


def allocate(size):
    out = P()
    runtime("Malloc", ref(out), Z(size))
    return out


class IPC(C.Structure):
    _fields_ = [("bytes", C.c_ubyte * 64)]


class CudaModule:
    def __init__(self, filename, sm, extra_source=b""):
        source = Path(__file__).with_name(filename).read_bytes() + extra_source
        lib = library("nvrtc")
        program = P()
        invoke(
            "nvrtc", "nvrtcCreateProgram", ref(program), source, filename.encode(), 0, None, None
        )
        try:
            flags = (C.c_char_p * 2)(f"--gpu-architecture=sm_{sm}".encode(), b"--std=c++17")
            rc = lib.nvrtcCompileProgram(program, 2, flags)
            n = Z()
            if rc:
                lib.nvrtcGetProgramLogSize(program, ref(n))
                log = C.create_string_buffer(n.value)
                lib.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode(errors="replace"))
            invoke("nvrtc", "nvrtcGetCUBINSize", program, ref(n))
            cubin = C.create_string_buffer(n.value)
            invoke("nvrtc", "nvrtcGetCUBIN", program, cubin)
        finally:
            lib.nvrtcDestroyProgram(ref(program))
        self.module = P()
        self.loaded = {}
        invoke("cuda", "cuModuleLoadData", ref(self.module), cubin)

    def function(self, name):
        if name not in self.loaded:
            fn = P()
            invoke("cuda", "cuModuleGetFunction", ref(fn), self.module, name.encode())
            self.loaded[name] = fn
        return self.loaded[name]

    def launch(self, name, args, blocks, threads, stream):
        argv = (P * len(args))(*(C.addressof(x) for x in args))
        invoke(
            "cuda",
            "cuLaunchKernel",
            self.function(name),
            blocks,
            1,
            1,
            threads,
            1,
            1,
            0,
            P(stream),
            argv,
            None,
        )

    def close(self):
        if self.module.value:
            invoke("cuda", "cuModuleUnload", self.module)
            self.module = P()


def choose_pairs(cost):
    """Minimize the sum of the slowest directed transfer in each phase."""
    if len(cost) != 4 or any(len(row) != 4 for row in cost):
        raise ValueError("Expected a 4 by 4 TP link matrix")
    if any(
        not math.isfinite(row[j]) or row[j] <= 0
        for i, row in enumerate(cost)
        for j in range(4)
        if i != j
    ):
        raise ValueError("Each directed peer cost must be positive and finite")
    # In a group of four, XOR with each nonzero mask enumerates all
    # perfect matchings. The FP32 second exchange sends twice the bytes.
    worst = {mask: max(row[i ^ mask] for i, row in enumerate(cost)) for mask in (1, 2, 3)}
    choices = [(p, c) for p in worst for c in worst if p != c]
    return min(choices, key=lambda m: worst[m[0]] + 2 * worst[m[1]])


class AllReduce:
    """One serial CUDA stream per TP group. Exactly four local BF16 ranks."""

    capacity = 32768
    scratch = SCRATCH_BYTES
    extra_source = b""

    def __init__(self, rank, sm):
        self.rank = rank
        self.masks = (3, 1)
        self.module = CudaModule("allreduce.cu", sm, self.extra_source)
        self.local = allocate(self.scratch)
        self.peers = []
        runtime("Memset", self.local, 0, Z(self.scratch))
        runtime("DeviceSynchronize")
        h = IPC()
        runtime("IpcGetMemHandle", ref(h), self.local)
        self.handle = bytes(h)

    def connect(self, handles):
        if len(handles) != 4 or self.peers or handles[self.rank] != self.handle:
            raise ValueError("Invalid TP4 IPC group")
        for index, handle in enumerate(handles):
            if index == self.rank:
                self.peers.append(self.local)
            else:
                peer = P()
                runtime("IpcOpenMemHandle", ref(peer), IPC.from_buffer_copy(handle), Int(1))
                self.peers.append(peer)

    @classmethod
    def accepts(cls, size):
        return 0 < size <= cls.capacity and size % 16 == 0

    @staticmethod
    @lru_cache
    def native_atomics():
        """This process must see the four local devices in rank order."""
        count = Int()
        runtime("GetDeviceCount", ref(count))
        if count.value != 4:
            return False
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                ok = Int()
                # cudaDevP2PAttrNativeAtomicSupported
                runtime("DeviceGetP2PAttribute", ref(ok), Int(3), Int(i), Int(j))
                if not ok.value:
                    return False
        return True

    def probe(self):
        """Time directed 2 MiB writes on one rank while its peers wait."""
        if len(self.peers) != 4:
            raise RuntimeError("Connect IPC handles before probing")
        start, end, stream = P(), P(), P()
        runtime("StreamCreateWithFlags", ref(stream), 1)
        runtime("EventCreate", ref(start))
        runtime("EventCreate", ref(end))
        costs = [0.0] * 4
        try:
            for rank, peer in enumerate(self.peers):
                if rank == self.rank:
                    continue
                target = P(peer.value + 524288)
                samples = []
                for _ in range(6):
                    runtime("EventRecord", start, stream)
                    self.module.launch("probe_write", [target], 32, 256, stream.value)
                    runtime("EventRecord", end, stream)
                    runtime("EventSynchronize", end)
                    ms = C.c_float()
                    runtime("EventElapsedTime", ref(ms), start, end)
                    samples.append(ms.value * 1000)
                costs[rank] = round(statistics.median(samples[1:]), 3)
        finally:
            runtime("EventDestroy", start)
            runtime("EventDestroy", end)
            runtime("StreamDestroy", stream)
        return costs

    def run(self, backend, src, dst, size, stream=0):
        if len(self.peers) != 4 or not self.accepts(size) or src % 16 or dst % 16:
            raise ValueError("Expected aligned, connected TP4 input within capacity")
        self.launch(dispatch(backend, size), src, dst, size, stream)

    def launch(self, plan, src, dst, size, stream):
        name, blocks, threads, offset = plan
        if offset and (offset < FIRST_SLOT or offset + SLOT_BYTES > self.scratch):
            raise ValueError("Invalid IPC ring offset")
        bases = self.peers if not offset else [P(x.value + offset) for x in self.peers]
        if name == "push_ready4":
            if plan != dispatch("push-auto", size) or not self.native_atomics():
                raise ValueError("Invalid ready-word plan or missing native P2P support")
            bases = [bases[self.rank ^ i] for i in range(4)]
        elif name not in ("push4", "pair4"):
            raise ValueError(f"Unknown production kernel {name}")
        self._launch(plan, bases, src, dst, size, stream)

    def _launch(self, plan, bases, src, dst, size, stream):
        name, blocks, threads, _ = plan
        args = bases + [
            Int(self.rank),
            P(src),
            P(dst),
            Int(size // 16),
            P(self.local.value + 900000),
        ]
        if name == "pair4":
            args.extend(Int(x) for x in self.masks)
        self.module.launch(name, args, blocks, threads, stream)

    def disconnect(self):
        runtime("DeviceSynchronize")
        for j, peer in enumerate(self.peers):
            if j != self.rank:
                runtime("IpcCloseMemHandle", peer)
        self.peers.clear()

    def close(self):
        if self.peers:
            raise RuntimeError("Disconnect peers before releasing shared allocations")
        runtime("Free", self.local)
        self.module.close()
