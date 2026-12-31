"""Run a single arm of the serving benchmark. No external user traffic."""

import argparse
import json
import os
import re
import select
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from infer import pd
from infer.children import Services, check_ports
from infer.client import request, wait_ready
from infer.config import load, parse_gpus
from infer.engine import (
    check_cluster,
    check_startup_memory,
    check_tp_log,
    cluster_plan,
    gpu_table,
)
from infer.operators.pipeline import ADAPTIVE
from infer.operators.push import CUSTOM_TP

from .workload import workload


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--role", choices=["tp", "prefill", "decode"], default="tp")
    p.add_argument("--host")
    p.add_argument("--device", default="bond1")
    p.add_argument("--etcd", default="http://127.0.0.1:23971")
    p.add_argument("--namespace", default="di-experiment")
    p.add_argument("--clients", type=lambda x: list(map(int, x.split(","))), default=[1, 4, 8])
    p.add_argument("--lengths", type=lambda x: list(map(int, x.split(","))), default=[128, 1024])
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--minimum", type=int, default=36)
    p.add_argument("--waves", type=int, default=9)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args()
    if (
        min(args.clients + args.lengths + [args.minimum, args.waves, args.limit, args.round]) < 1
        or max(args.clients) > 64
        or max(args.lengths) + args.limit > 2048
        or not re.fullmatch(r"[a-z0-9-]+", args.namespace)
    ):
        p.error("Invalid workload/namespace")
    return args


def decorate(cmd, env):
    # Equal capacity for native and custom modes. No limit change in the normal project.
    # Keep vLLM's automatic numactl re-exec out of the staged benchmark venv.
    cmd.append("--no-numa-bind")
    if "--kv-cache-memory-bytes" not in cmd:
        cmd.extend(["--kv-cache-memory-bytes", str(2048 * 1024**2)])
    env.update(NCCL_IB_DISABLE="1", NCCL_RAS_ENABLE="0", NCCL_SOCKET_IFNAME="=lo")
    env.setdefault("UCX_RCACHE_MAX_UNRELEASED", "1024")
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    )


def plan(cfg, args, directory):
    gpus = parse_gpus(args.gpus)
    if args.role == "tp":
        execution, mode = args.arm.split("-", 1)
        if execution not in ("eager", "graph") or (mode == "flashinfer" and execution != "graph"):
            raise ValueError("FlashInfer PCIe requires graph warmup in this engine")
        front, (cmd, env) = cluster_plan(
            cfg,
            "a",
            gpus,
            False,
            directory,
            tp=4,
            allreduce=mode,
            decode_graph=execution == "graph",
        )
        if mode not in CUSTOM_TP:
            cmd.extend(["--worker-cls", "benchmarks.dispatch.VerifyWorker"])
        decorate(cmd, env)
        if mode == "default":
            env.pop("NCCL_P2P_LEVEL", None)
        if mode == "flashinfer" and os.environ.get("DI_BENCH_FRESH_TUNE") == "1":
            env["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"] = str(directory / "autotune")
        return {"frontend": front, "worker": (cmd, env)}
    mode = args.arm
    if mode not in ("dp2", "native", "fused", "pipeline", "int8", "int8-bulk", *ADAPTIVE):
        raise ValueError("Invalid distributed arm")
    clone = argparse.Namespace(**vars(args))
    clone.transfer = {"dp2": "native", "int8-bulk": "int8"}.get(mode, mode)
    clone.conditional = clone.check = False
    clone.buffer = "cpu"
    clone.tcp = True
    clone.kv_mib = 2048
    clone.chunk_blocks = 65536 if mode == "int8-bulk" else 1
    jobs = pd.plan(cfg, clone, directory)
    for name, (cmd, env) in jobs.items():
        env["DYN_NAMESPACE"] = args.namespace
        if name == "frontend":
            continue
        decorate(cmd, env)
        if mode in ("fused", "pipeline", *ADAPTIVE):
            pos = cmd.index("--kv-transfer-config") + 1
            transfer = json.loads(cmd[pos])
            transfer["kv_connector_extra_config"]["di_audit"] = True
            if name == "decode" and getattr(args, "trace_reads", False):
                transfer["kv_connector_module_path"] = "benchmarks.ops.trace_connector"
            if getattr(args, "verify_kv", False):
                transfer["kv_connector_module_path"] = "benchmarks.ops.audit_connector"
            cmd[pos] = json.dumps(transfer)
        if mode == "dp2":
            for switch in ("--kv-transfer-config", "--disaggregation-mode"):
                i = cmd.index(switch)
                del cmd[i : i + 2]
    return jobs


def snapshot(port):
    txt = request(port, "/metrics", raw=True, timeout=5)
    data = {"nixl_bytes": int(pd.transferred(txt))}
    for key in (
        "generation_tokens_total",
        "prompt_tokens_total",
        "num_requests_running",
        "num_requests_waiting",
        "request_success_total",
        "prefix_cache_hits_total",
        "prefix_cache_queries_total",
        "nixl_bytes_transferred_count",
    ):
        values = re.findall(r"^vllm[:_]" + key + r"(?:\{[^}]*\})?\s+(\S+)", txt, re.M)
        if values:
            data[key] = sum(map(float, values))
    return data


def producer(svc, out, port, timeout):
    deadline = time.monotonic() + timeout
    # Do not rely on the frontend model list as proof that P is ready.
    while time.monotonic() < deadline:
        svc.check()
        if select.select([sys.stdin], [], [], 0)[0]:
            raise RuntimeError("Controller left before worker startup")
        try:
            start = snapshot(port)
            if "num_requests_running" in start:
                break
        except (OSError, RuntimeError, ValueError):
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("No P-side vLLM metrics")
    print("PRODUCER_READY", flush=True)
    while not select.select([sys.stdin], [], [], 1)[0]:
        svc.check()
    if sys.stdin.readline().strip() != "finish":
        raise RuntimeError("Controller stopped before run completed")
    return start, snapshot(port)


def verify_logs(args, run):
    name = "worker" if args.role == "tp" else args.role
    path = run / (name + ".log")
    txt = path.read_text(errors="replace")
    if re.search(
        r"CUDA error:|unspecified launch failure|illegal memory access|Traceback \(most recent call last\)",
        txt,
    ):
        raise RuntimeError(f"Inspect error in {path}")
    evidence = {
        "worker_exit_graceful": "all workers exited gracefully" in txt,
        "forced_kill": "force killing remaining" in txt,
    }
    if args.role == "tp":
        mode = args.arm.split("-", 1)[1]
        if mode in CUSTOM_TP:
            evidence.update(check_tp_log(path, mode))
            if args.arm == "graph-push-auto":
                captured = {
                    int(k.split("/")[1])
                    for k in evidence["host_dispatch"]
                    if k.startswith("capture/") and "/push_ready4/" in k
                }
                if evidence["downgraded"] or captured != {2048 * b for b in range(1, 9)}:
                    raise RuntimeError("Incomplete ready-word graph coverage")
            if mode == "hierarchical":
                evidence["links"] = re.findall(r"DI_TP_LINKS ([^\n]+)", txt)
        else:
            rows = [json.loads(x) for x in re.findall(r"BENCH_TP (\{[^\n]*?\}\})", txt)]
            evidence["dispatch"] = sorted(rows, key=lambda x: x["rank"])
            shapes = [json.loads(x) for x in re.findall(r"BENCH_SHAPES (\{[^\n]*?\}\})", txt)]
            if shapes:
                if sorted(x["rank"] for x in shapes) != [0, 1, 2, 3] or any(
                    x["dispatch"] != shapes[0]["dispatch"] for x in shapes
                ):
                    raise RuntimeError("Inconsistent built-in dispatch across four ranks")
                evidence["host_dispatch"] = shapes[0]["dispatch"]
            if {r["rank"] for r in rows} != set(range(4)):
                raise RuntimeError("Missing per-rank backend evidence")
            if mode == "flashinfer" and not all(
                r["dispatch"].get("fi_pcie_ipc_ar_comm") for r in rows
            ):
                raise RuntimeError("FlashInfer PCIe did not dispatch on all ranks")
            if mode == "nccl" and not all(r["dispatch"].get("pynccl_comm") for r in rows):
                raise RuntimeError("Missing NCCL dispatch")
        evidence["graph_capture"] = (
            "Graph capturing finished" in txt or "Capturing CUDA graphs" in txt
        )
        if args.arm.startswith("graph-") and not evidence["graph_capture"]:
            raise RuntimeError("No CUDA graph capture in engine log")
    else:
        evidence["chunks"] = list(map(int, re.findall(r"DI_KV_PIPELINE chunks=(\d+)", txt)))
        evidence["active"] = re.findall(r"DI_KV_ACTIVE direction=\w+ blocks=\d+ bytes=\d+", txt)
        if getattr(args, "verify_kv", False):
            evidence["kv_bytes_checked"] = [
                json.loads(v) for v in re.findall(r"DI_KV_VERIFIED (\{[^\n]+\})", txt)
            ]
            if not evidence["kv_bytes_checked"]:
                raise RuntimeError("No real KV copies verified")
        if args.role == "decode" and args.arm in ("fused", "pipeline", *ADAPTIVE):
            evidence["read_plans"] = [
                dict(
                    zip(
                        ("reads", "window", "pages", "bytes", "width"), map(int, row), strict=True
                    )
                )
                for row in re.findall(
                    r"DI_KV_(?:PIPELINE|BULK) chunks=(\d+) window=(\d+) pages=(\d+) bytes=(\d+) width=(\d+)",
                    txt,
                )
            ]
            if getattr(args, "trace_reads", False):
                evidence["read_timings"] = [
                    json.loads(v) for v in re.findall(r"DI_KV_TIMING (\{[^\n]+\})", txt)
                ]
                if len(evidence["read_timings"]) != len(evidence["read_plans"]):
                    raise RuntimeError("Missing READ timeline")
            if not evidence["read_plans"]:
                raise RuntimeError("No observed NIXL plan")
        if args.arm not in ("dp2", "native") and not evidence["active"]:
            raise RuntimeError(f"Missing {name} stage")
        if args.role == "decode" and args.arm in ("pipeline", "int8") and not evidence["chunks"]:
            raise RuntimeError("Missing chunked reads")
    return evidence


def main():
    args = options()
    cfg = load()
    gpus = parse_gpus(args.gpus)
    key = "a" if args.role == "tp" else "pd"
    node = cfg["clusters"][key]
    table = gpu_table()
    ports = check_cluster(cfg, key, gpus, False)
    if args.role == "prefill":
        ports = [cfg["pd"]["prefill_metrics_port"], cfg["pd"]["prefill_side_port"]]
    elif args.role == "decode":
        ports.append(cfg["pd"]["decode_side_port"])
    check_ports(ports)
    out = args.out
    out.mkdir(parents=True)
    meta = {k: v for k, v in vars(args).items() if k not in ("host", "out", "namespace", "etcd")}
    meta.update(
        model=cfg["model"]["name"],
        kv_mib=2048,
        gpus=gpus,
        devices=[table[i] for i in gpus],
        versions={
            pkg: version(pkg)
            for pkg in ["torch", "vllm", "ai-dynamo", "nixl", "flashinfer-python"]
        },
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="di-bench-", dir="/tmp") as temp,
        Services("bench-" + args.role, grace_period=55) as svc,
    ):
        jobs = plan(cfg, args, Path(temp))
        for name, (cmd, env) in jobs.items():
            svc.add(name, cmd, env)

        def guard():
            check_startup_memory(gpus, cfg["model"]["gpu_memory_utilization"], gpu_table())

        if args.role == "prefill":
            before, after = producer(svc, out, cfg["pd"]["prefill_metrics_port"], args.timeout)
        else:
            wait_ready(svc, node["port"], cfg["model"]["name"], args.timeout, guard=guard)
            if args.role == "decode":
                # In the DP2 control the first worker can appear in /v1/models
                # while the second worker is still loading weights.
                deadline = start + args.timeout
                while time.monotonic() < deadline:
                    svc.check()
                    try:
                        if "num_requests_running" in snapshot(node["metrics_port"]):
                            break
                    except (OSError, RuntimeError, ValueError):
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("No local worker metrics")
                time.sleep(3)
            guard()
            print("MODEL_READY", args.arm, round(time.monotonic() - start, 2), flush=True)
            before, after = workload(
                node["port"],
                cfg["model"]["name"],
                out,
                args,
                svc.check,
                lambda: snapshot(node["metrics_port"]),
            )
            # Allow the engine's periodic metrics logger to flush its last observations.
            if args.role == "decode":
                time.sleep(6)
                after = snapshot(node["metrics_port"])
                if args.arm != "dp2" and after["nixl_bytes"] <= 0:
                    raise RuntimeError("No NIXL bytes on decode node")
        if args.arm == "graph-flashinfer" and os.environ.get("DI_BENCH_FRESH_TUNE") == "1":
            paths = list((Path(temp) / "autotune").rglob("pcie_ipc_allreduce*.json"))
            if len(paths) != 1:
                raise RuntimeError(f"Expected one fresh TP4 tune cache, got {len(paths)}")
            (out / "tune.json").write_bytes(paths[0].read_bytes())
        (out / "metrics.json").write_text(
            json.dumps({"before": before, "after": after}, indent=2) + "\n"
        )
    evidence = verify_logs(args, svc.run)
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("VERIFIED", args.arm, args.role, after["nixl_bytes"], flush=True)


if __name__ == "__main__":
    main()
