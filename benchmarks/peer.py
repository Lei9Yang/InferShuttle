"""Matched NIXL READ + verified GPU scatter across two real hosts.

Only the control handshake passes through the trusted SSH controller. No memory
registrations, IPs or remote pointers are written to the result files.
"""

import argparse
import base64
import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from .dual import remote

LAYERS = (4, 28)


def read(pipe, tag):
    for line in pipe:
        if line.startswith(tag + " "):
            return line[len(tag) + 1 :].strip()
    raise RuntimeError(f"Peer closed while waiting for {tag}")


def write(pipe, tag, data):
    print(tag, data, file=pipe, flush=True)


def prepare(args):
    from infer.engine import ensure_idle, gpu_table

    ensure_idle([args.gpu], gpu_table())
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        UCX_TLS="tcp,cuda_copy",
        UCX_NET_DEVICES=args.device,
        UCX_RCACHE_MAX_UNRELEASED="1024",
    )
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)


def produce(args):
    from .kv import agent, host_sample, regions, register

    for layers in LAYERS:
        source = host_sample(layers, args.seed)
        owner = agent("di_peer_p_")
        reg = register(owner, source)
        payload = {
            "layers": layers,
            "peer": base64.b64encode(owner.get_agent_metadata()).decode("ascii"),
            "regions": regions(source),
        }
        try:
            write(sys.stdout, "MEMORY", json.dumps(payload))
            if read(sys.stdin, "CONSUMED") != str(layers):
                raise RuntimeError("Acknowledge the exact source registration")
            owner.get_new_notifs()
        finally:
            owner.deregister_memory(reg)
        del owner, source


def consume(args):
    from .kv import SHAPE, host_sample, receive

    args.out.mkdir(parents=True)
    (args.out / "meta.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                shape=SHAPE,
                gpu=args.gpu,
                trials=args.trials,
                warmups=5,
                threads=1,
                network=args.device,
                transport="UCX TCP",
                hosts=2,
            )
        )
        + "\n"
    )
    with (args.out / "samples.jsonl").open("x") as output:
        for layers in LAYERS:
            payload = json.loads(read(sys.stdin, "MEMORY"))
            if payload["layers"] != layers:
                raise RuntimeError("Mismatched source tensor")
            reference = host_sample(layers, args.seed)
            receive(
                args,
                layers,
                output,
                reference,
                base64.b64decode(payload["peer"], validate=True),
                [tuple(v) for v in payload["regions"]],
            )
            output.flush()
            write(sys.stdout, "CONSUMED", layers)


def controller(args):
    cfg = json.loads(args.hosts.read_text())
    if cfg["prefill"]["ip"] == cfg["decode"]["ip"]:
        raise ValueError("Two different hosts are required")

    def start(role):
        node = cfg[role]
        cmd = remote(
            node,
            [
                "benchmarks.peer",
                "--role",
                role,
                "--device",
                node["device"],
                "--gpu",
                str(node.get("gpu", 0)),
                "--trials",
                str(args.trials),
                "--seed",
                str(args.seed),
                "--out",
                node["output"] + "/" + args.run,
            ],
            cfg.get("ssh_config"),
        )
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    with contextlib.ExitStack() as stack:
        src = stack.enter_context(start("prefill"))
        dst = stack.enter_context(start("decode"))
        try:
            for layers in LAYERS:
                write(dst.stdin, "MEMORY", read(src.stdout, "MEMORY"))
                ack = read(dst.stdout, "CONSUMED")
                if ack != str(layers):
                    raise RuntimeError("Incorrect completion")
                write(src.stdin, "CONSUMED", ack)
                print(f"Verified peer READs, {layers} layers", flush=True)
        finally:
            for proc in (dst, src):
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
            for proc in (dst, src):
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()
        if src.returncode or dst.returncode:
            raise RuntimeError("A peer benchmark subprocess failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", type=Path)
    p.add_argument("--run", default="peer")
    p.add_argument("--role", choices=["prefill", "decode"])
    p.add_argument("--seed", type=int, default=2612)
    p.add_argument("--trials", type=int, default=31)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.trials < 1 or not args.run or Path(args.run).name != args.run or args.run == "..":
        p.error("Use a new directory name and a positive trial count")
    if not args.role:
        if not args.hosts:
            p.error("--hosts required")
        controller(args)
        return
    signal.alarm(540)
    prepare(args)
    (produce if args.role == "prefill" else consume)(args)


if __name__ == "__main__":
    main()
