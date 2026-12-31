"""GPU ranges for local KV staging and host-observed in-flight NIXL READs.

Each tagged range is numerically checked after its final synchronization.
A READ interval ends when DONE is observed, not when the NIC sent its last byte.
"""

import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from benchmarks import kv, peer
from benchmarks.dual import remote
from infer.engine import ensure_idle, gpu_table
from infer.operators.pipeline import WindowedReads


def stage(args):
    ensure_idle([0], gpu_table())
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1"
    )
    import torch
    from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks

    from infer.operators.staging import KVStage

    torch.set_num_threads(1)
    torch.manual_seed(2612)
    src, dst = kv.SRC, kv.DST
    gpu = {str(i): torch.randn(kv.SHAPE, dtype=torch.bfloat16, device="cuda") for i in range(28)}
    host = {k: torch.empty_like(t, device="cpu", pin_memory=True) for k, t in gpu.items()}
    before = torch.stack(list(gpu.values()))
    qref = kv.quant_ref(before[:, src])
    paths = {"fused": KVStage(gpu), "int8": KVStage(gpu, quantized=True)}
    rng = random.Random(2712)
    modes = ["fused", "int8"] if args.counter else ["native", "fused", "int8"]
    for trial in range(-3, args.trials):
        rng.shuffle(modes)
        for mode in modes:
            for v in gpu.values():
                v[dst] = 0
            if mode == "native":
                for v in host.values():
                    v.zero_()
            else:
                paths[mode].arena.zero_()
            torch.cuda.synchronize()
            for direction in ("d2h", "h2d"):
                label = "Counters" if args.counter else f"p1/stage/0/{mode}/{direction}/{trial}"
                with torch.cuda.nvtx.range(label) if trial >= 0 else contextlib.nullcontext():
                    if mode == "native":
                        copy_kv_blocks(
                            *(
                                (gpu, host, src, src)
                                if direction == "d2h"
                                else (host, gpu, src, dst)
                            ),
                            direction,
                        )
                    elif direction == "d2h":
                        paths[mode].move(src, src, read_host=False)
                    else:
                        paths[mode].move(dst, src, read_host=True)
                    torch.cuda.synchronize()
            after = torch.stack(list(gpu.values()))
            if not (
                torch.equal(after[:, dst], qref if mode == "int8" else before[:, src])
                and torch.equal(after[:, kv.OTHER], before[:, kv.OTHER])
            ):
                raise RuntimeError("KV mismatch in " + mode)
    for obj in paths.values():
        obj.module.close()
    print("Verified KV profile", args.trials, flush=True)


class TracedAgent:
    def __init__(self, agent):
        self.agent = agent
        self.handles = {}
        self.seq = 0

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def transfer(self, handle):
        from torch.cuda import nvtx

        self.handles[id(handle)] = nvtx.range_start(f"p1/read/{self.seq}")
        self.seq += 1
        return self.agent.transfer(handle)

    def check_xfer_state(self, handle):
        from torch.cuda import nvtx

        result = self.agent.check_xfer_state(handle)
        if result == "DONE" and id(handle) in self.handles:
            nvtx.range_end(self.handles.pop(id(handle)))
        return result


class TracedReads(WindowedReads):
    current = None

    def __init__(self, agent, stage, chunk_pages):
        super().__init__(TracedAgent(agent), stage, chunk_pages)

    def make_prepped_xfer(self, *a, **kw):
        from torch.cuda import nvtx

        nvtx.range_push(self.current)
        return super().make_prepped_xfer(*a, **kw)

    def finish_copy(self, *a, **kw):
        from torch.cuda import nvtx

        result = super().finish_copy(*a, **kw)
        nvtx.range_pop()
        return result


def receiver(args):
    import torch

    orig = kv.workloads

    def tagged(modes, trials, seed):
        for trial, order, mode in orig(modes, trials, seed):
            TracedReads.current = f"p1/peer/0/{mode}/{seed - args.seed}/{trial}"
            yield trial, order, mode

    kv.workloads = tagged
    kv.WindowedReads = TracedReads
    peer.consume(args)
    torch.cuda.synchronize()
    m = args.out / "meta.json"
    m.write_text(
        json.dumps({**json.loads(m.read_text()), "cpu_source": args.cpu_source, "profiled": True})
        + "\n"
    )


def producer(args):
    # NIXL reads from CPU DRAM. In the CPU-only case, do not initialize CUDA on the sender.
    if args.cpu_source:
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            UCX_TLS="tcp,self",
            UCX_NET_DEVICES=args.device,
            OMP_NUM_THREADS="1",
        )
        import torch

        torch.set_num_threads(1)

        def sample(layers, seed):
            data = torch.empty((kv.SHAPE[0], layers, 131072), dtype=torch.bfloat16)
            return data.random_(-123, 124, generator=torch.Generator().manual_seed(seed))

        kv.host_sample = sample
    else:
        peer.prepare(args)
    peer.produce(args)


def control(args):
    import shlex

    cfg = json.loads(args.hosts.read_text())
    if cfg["prefill"]["ip"] == cfg["decode"]["ip"]:
        raise ValueError("Two distinct hosts required")

    def launch(role):
        node = cfg[role]
        argv = [
            "benchmarks.p1.profile_kv",
            "--role",
            role,
            "--trials",
            str(args.trials),
            "--device",
            node["device"],
            "--out",
            node["output"] + "/" + args.run,
        ]
        if args.cpu_source:
            argv.append("--cpu-source")
        cmd = remote(node, argv, cfg["ssh_config"])
        if role == "decode":
            name = shlex.quote("../profiles/" + args.run)
            nsys = (
                "nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=false --output="
                + name
                + " "
            )
            cmd[-1] = cmd[-1].replace(
                ".venv-engine/bin/python ", nsys + ".venv-engine/bin/python "
            )
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    with contextlib.ExitStack() as stack:
        src = stack.enter_context(launch("prefill"))
        dst = stack.enter_context(launch("decode"))
        try:
            for layers in peer.LAYERS:
                peer.write(dst.stdin, "MEMORY", peer.read(src.stdout, "MEMORY"))
                if peer.read(dst.stdout, "CONSUMED") != str(layers):
                    raise RuntimeError("READ verification")
                peer.write(src.stdin, "CONSUMED", layers)
                print("Verified profiled NIXL READs", layers, flush=True)
        finally:
            for proc in (dst, src):
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
            for proc in (dst, src):
                try:
                    for line in proc.stdout:
                        if "ERROR" in line:
                            print(line[:180], file=sys.stderr)
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.terminate()
        if src.returncode or dst.returncode:
            raise RuntimeError("Profiled remote failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=["stage", "prefill", "decode", "pair"], default="stage")
    p.add_argument("--hosts", type=Path)
    p.add_argument("--run", default="peer")
    p.add_argument("--counter", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--trials", type=int, default=11)
    p.add_argument("--seed", type=int, default=2612)
    p.add_argument("--device", default="bond0")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cpu-source", action="store_true")
    args = p.parse_args()
    if args.trials < 1 or not args.run.isidentifier():
        p.error("Invalid arguments")
    if args.role == "pair":
        control(args)
    elif args.role == "stage":
        stage(args)
    elif args.role == "prefill":
        producer(args)
    else:
        peer.prepare(args)
        receiver(args)


if __name__ == "__main__":
    main()
