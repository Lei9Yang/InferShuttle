"""Positive verification for vLLM's built-in TP paths. No synthetic fallback."""

import json
from collections import Counter

from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu_worker import Worker


class VerifyWorker(Worker):
    def init_device(self):
        super().init_device()
        group = get_tp_group()
        self.audit_rank = group.rank_in_group
        self.audit_calls = Counter()
        self.audit_shapes = Counter()
        comm = group.device_communicator

        def watch(name, fn):
            def wrapped(*a, **kw):
                output = fn(*a, **kw)
                if output is not None:
                    self.audit_calls[name] += 1
                    x = a[0] if a else kw.get("inp")
                    if x is not None:
                        path = name
                        if name == "fi_pcie_ipc_ar_comm":
                            config = comm.fi_pcie_ipc_ar_comm.workspace.tuned_launch_config(x)
                            path += f"/{int(config.variant)}/{config.blocks}x{config.threads}"
                        self.audit_shapes[f"{x.numel() * x.element_size()}/{path}"] += 1
                return output

            return wrapped

        for name, method in (
            ("pynccl_comm", "all_reduce"),
            ("fi_pcie_ipc_ar_comm", "all_reduce"),
            ("fi_ar_comm", "all_reduce"),
            ("ca_comm", "custom_all_reduce"),
        ):
            sub = getattr(comm, name, None)
            if sub is not None and hasattr(sub, method):
                setattr(sub, method, watch(name, getattr(sub, method)))

    def shutdown(self):
        if hasattr(self, "audit_calls"):
            print(
                "BENCH_SHAPES "
                + json.dumps(
                    dict(rank=self.audit_rank, dispatch=dict(self.audit_shapes)),
                    separators=(",", ":"),
                ),
                flush=True,
            )
            print(
                "BENCH_TP "
                + json.dumps(dict(rank=self.audit_rank, dispatch=dict(self.audit_calls))),
                flush=True,
            )
        super().shutdown()
