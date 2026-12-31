"""Start one measured node. Reuse P0's actual serving plan and the existing workers.
Only the processes in this foreground context are managed.
"""

import argparse
import copy
import importlib.metadata
import json
import os
import select
import sys
import tempfile
import time
from pathlib import Path

from benchmarks import service
from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.config import load, parse_gpus
from infer.engine import check_startup_memory, ensure_idle, gpu_table
from infer.operators.pipeline import ADAPTIVE, split_threshold

from .monitor import monitor

TARGETS = ("a", "pd")
MODES = ("native", "fused", "pipeline", "int8-bulk", "int8", "dp2")


def settings(purpose):
    cfg = copy.deepcopy(load())
    for node in cfg["clusters"].values():
        for field in ["metrics_port", "local_port", "port", "kvcr_port"]:
            node[field] += 10000
    cfg["pd"] = {k: v + 10000 for k, v in cfg["pd"].items()}
    for name in ("port", "comparison_port", "token_port"):
        cfg["gateway"][name] += 10000
    cfg["model"].update(
        max_model_len=2048 if purpose == "gsm" else 9216,
        max_num_seqs=8,
        gpu_memory_utilization=0.28,
    )
    return cfg


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--defer", action="store_true")
    p.add_argument("--trace-reads", action="store_true")
    p.add_argument("--verify-kv", action="store_true")
    p.add_argument("--ucx-split-batch-size", type=split_threshold)
    p.add_argument("--role", choices=["prefill", "decode", "tp"], required=True)
    p.add_argument("--purpose", choices=["gsm", "boundary", "joint", "confirm"], required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--host")
    p.add_argument("--device", default="bond0")
    p.add_argument("--namespace", required=True)
    p.add_argument("--etcd")
    p.add_argument("--timeout", type=int, default=540)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.verify_kv and (
        args.trace_reads
        or args.role == "tp"
        or args.purpose != "boundary"
        or args.arm not in ("fused", "pipeline", *ADAPTIVE)
    ):
        p.error("Transfer verification requires a dedicated lossless P/D run")
    if args.role == "tp":
        if args.arm not in ("graph-nccl", "graph-push", "graph-flashinfer"):
            p.error("TP4 Graph backend required")
    elif args.arm not in (*MODES, *ADAPTIVE):
        p.error("Unknown PD backend")
    if args.out.exists():
        p.error("Fresh output directory required")
    return args


def wait_for_command(svc, busy):
    while not select.select([sys.stdin], [], [], 1)[0]:
        svc.check()
        if busy.is_set():
            raise RuntimeError("GPU memory over this deployment budget, stopping our own workers")
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("SSH controller disconnected")
    return json.loads(line)


def run(args):
    cfg = settings(args.purpose)
    gpus = parse_gpus(args.gpus)
    if args.defer:
        for line in sys.stdin:
            task = json.loads(line)["task"]
            if task == "abort":
                return
            if task == "launch":
                break
            if task != "idle":
                raise ValueError("Expected idle probe or launch")
            state = gpu_table()
            free = all(
                state[g]["used_mib"] < 100 and state[g]["gpu_util_pct"] <= 10 for g in gpus
            )
            print("P1_IDLE", "yes" if free else "no", flush=True)
        else:
            return
    table = gpu_table()
    ensure_idle(gpus, table)
    node = cfg["clusters"]["a" if args.role == "tp" else "pd"]
    front = args.role != "prefill"
    port = node["port"]
    metric = node["metrics_port"] if front else cfg["pd"]["prefill_metrics_port"]
    ports = [metric] + ([port] if front else [])
    if args.role != "tp":
        ports.append(cfg["pd"][args.role + "_side_port"])
    check_ports(ports)
    # TP4 uses four shards of the same logical 8 GiB per-engine capacity.
    cap = 2048 if args.purpose == "gsm" or args.role == "tp" else 8192
    ceiling = (
        min(table[g]["total_mib"] for g in gpus) * cfg["model"]["gpu_memory_utilization"] + 3072
    )
    args.out.mkdir(parents=True)
    meta = dict(
        arm=args.arm,
        role=args.role,
        purpose=args.purpose,
        gpus=gpus,
        devices=[table[g] for g in gpus],
        max_model_len=cfg["model"]["max_model_len"],
        max_num_seqs=8,
        kv_mib=cap,
        model=cfg["model"]["name"],
        dtype="bfloat16",
        graph=args.role == "tp",
        versions={
            k: importlib.metadata.version(k)
            for k in ("torch", "vllm", "ai-dynamo", "nixl", "flashinfer-python")
        },
    )
    if args.ucx_split_batch_size is not None:
        meta["ucx_split_batch_size"] = args.ucx_split_batch_size
    if args.verify_kv:
        meta["verify_kv"] = True
    if args.trace_reads:
        meta["trace_reads"] = True
    (args.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    def guard():
        check_startup_memory(gpus, cfg["model"]["gpu_memory_utilization"], gpu_table())

    with (
        tempfile.TemporaryDirectory(prefix="di-p1node-") as work,
        Services("p1-" + args.role, grace_period=55) as svc,
    ):
        jobs = service.plan(cfg, args, Path(work))
        for name, (cmd, env) in jobs.items():
            if name != "frontend":
                idx = cmd.index("--kv-cache-memory-bytes")
                cmd[idx + 1] = str(cap * 1024**2)
            svc.add(name, cmd, env)
        deadline = time.monotonic() + args.timeout
        if front:
            wait_ready(svc, port, meta["model"], args.timeout, guard=guard)
        while time.monotonic() < deadline:
            svc.check()
            try:
                before = service.snapshot(metric)
                if "num_requests_running" in before:
                    break
            except (OSError, ValueError, RuntimeError):
                pass
            time.sleep(0.4)
        else:
            raise TimeoutError("Worker did not register metrics")
        if front:
            time.sleep(3)
        guard()
        print("P1_READY", args.role, args.arm, flush=True)
        with (
            monitor(gpus, metric, args.out, args.purpose != "gsm", ceiling) as busy,
            (args.out / "snapshots.jsonl").open("x") as fp,
        ):
            while True:
                cmd = wait_for_command(svc, busy)
                task = cmd["task"]
                if task == "finish":
                    break
                if task == "abort":
                    raise RuntimeError("Controller stopped before completion")
                if task == "snapshot":
                    value = service.snapshot(metric)
                    guard()
                    print(
                        json.dumps(dict(label=cmd["label"], metrics=value)), file=fp, flush=True
                    )
                elif task == "gsm" and args.purpose == "gsm" and args.role == "decode":
                    from .gsm import evaluate

                    evaluate(
                        port,
                        meta["model"],
                        args.out,
                        Path(os.environ["HOME"]) / "inputs" / "gsm.jsonl",
                        cmd,
                        svc,
                    )
                elif task == "boundary" and args.purpose == "boundary" and args.role == "decode":
                    from .load import boundary

                    boundary(port, meta["model"], args.out, cmd, svc)
                else:
                    raise ValueError("Invalid experiment command")
                print("P1_DONE", task, flush=True)
        after = service.snapshot(metric)
        (args.out / "metrics.json").write_text(
            json.dumps(dict(before=before, after=after), indent=2) + "\n"
        )
    evidence = service.verify_logs(args, svc.run)
    (args.out / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if evidence["forced_kill"]:
        raise RuntimeError("Failed to drain workers")
    print("P1_VERIFIED", args.role, args.arm, flush=True)


if __name__ == "__main__":
    run(options())
