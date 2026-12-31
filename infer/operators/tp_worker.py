"""Project-local vLLM worker extension for four-GPU PCIe AllReduce."""

import json
import os
import socket
from collections import Counter

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu_worker import Worker

from .cuda import AllReduce, choose_pairs
from .push import dispatch


class TPWorker(Worker):
    def init_device(self):
        super().init_device()
        group = get_tp_group()
        if group.world_size != 4 or group.device_communicator is None:
            raise RuntimeError("The custom backend needs a local four-GPU TP group")
        sm = torch.cuda.get_device_capability()
        kernel = AllReduce(group.rank_in_group, sm[0] * 10 + sm[1])
        registrations = [None] * 4
        dist.all_gather_object(
            registrations, (socket.gethostname(), kernel.handle), group=group.cpu_group
        )
        if len({name for name, _ in registrations}) != 1:
            raise RuntimeError("CUDA IPC cannot span hosts")
        kernel.connect([handle for _, handle in registrations])
        dist.barrier(group=group.cpu_group)
        self.di_kernel = kernel
        self.di_mode = os.environ["DI_TP_BACKEND"]
        self.di_effective = self.di_mode
        self.di_shapes = Counter()
        if self.di_mode == "push-auto":
            # Resolve capability once on the CPU group before capturing any
            # graphs. Never let one rank fall back independently.
            capable = [None] * 4
            dist.all_gather_object(capable, kernel.native_atomics(), group=group.cpu_group)
            if not all(capable):
                self.di_effective = "push-grid"
                print(f"DI_TP_DOWNGRADE rank={kernel.rank} effective=push-grid", flush=True)
        if self.di_mode == "hierarchical":
            # Only one sender probes at a time, before the model loads.
            for sender in range(4):
                if kernel.rank == sender:
                    row = kernel.probe()
                dist.barrier(group=group.cpu_group)
            costs = [None] * 4
            dist.all_gather_object(costs, row, group=group.cpu_group)
            kernel.masks = choose_pairs(costs)
            if kernel.rank == 0:
                print(f"DI_TP_LINKS us={costs} pair_cross_xor={kernel.masks}", flush=True)
        self.di_calls = 0
        self.di_stream = None
        self.di_fallback = group.device_communicator.all_reduce
        group.device_communicator.all_reduce = self._reduce

    def _reduce(self, tensor):
        size = tensor.numel() * tensor.element_size()
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
        if not tensor.is_cuda or tensor.dtype != torch.bfloat16 or not AllReduce.accepts(size):
            self.di_shapes[f"{phase}/{size}/fallback"] += 1
            return self.di_fallback(tensor)
        src = tensor.contiguous()
        if src.data_ptr() % 16:
            src = src.clone()
        out = torch.empty_like(src)
        stream = torch.cuda.current_stream(src.device)
        # Two alternating IPC slots are shared by all calls on this rank.
        # A switch between eager forward streams must preserve their order.
        if self.di_stream is not None and self.di_stream != stream:
            stream.wait_stream(self.di_stream)
        self.di_stream = stream
        plan = dispatch(self.di_effective, size)
        self.di_shapes[f"{phase}/{size}/{plan.name}/{plan.blocks}x{plan.threads}"] += 1
        self.di_kernel.run(
            self.di_effective,
            src.data_ptr(),
            out.data_ptr(),
            size,
            stream.cuda_stream,
        )
        if not self.di_calls:
            print(
                f"DI_TP_ACTIVE backend={self.di_mode} rank={self.di_kernel.rank} bytes={size}",
                flush=True,
            )
        self.di_calls += 1
        return out

    def shutdown(self):
        # A one-sided shutdown must not block forever in a distributed barrier.
        # IPC allocations stay owned until the rank's CUDA context exits.
        if hasattr(self, "di_kernel"):
            # These are host dispatches, not a count of runtime graph replays.
            print(
                "DI_TP_SHAPES "
                + json.dumps(
                    dict(rank=self.di_kernel.rank, dispatch=dict(self.di_shapes)),
                    separators=(",", ":"),
                ),
                flush=True,
            )
            print(
                f"DI_TP_DONE backend={self.di_mode} rank={self.di_kernel.rank} "
                f"calls={self.di_calls}",
                flush=True,
            )
        super().shutdown()
