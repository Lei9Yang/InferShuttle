"""Run an opt-in agent service or a self-contained real tool-loop benchmark."""

import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from infer.children import Services, check_ports
from infer.client import smoke, wait_ready
from infer.config import LOOPBACK, load
from infer.engine import check_cluster, check_startup_memory, cluster_plan, gpu_table

from .config import CPU_BUDGET
from .launch import configure


def arguments(argv=None):
    from benchmarks.agent_kv.gateway import add_arguments

    root = argparse.ArgumentParser(prog="./di", description=__doc__)
    cmd = root.add_subparsers(dest="action", required=True)
    service = cmd.add_parser("agent-serve", help="Linux single-worker Dynamo service")
    service.add_argument("--name", default="b", help="entry in clusters, default b")
    service.add_argument("--gpu", type=int, required=True, help="one idle local CUDA device")
    service.add_argument("--backend", choices=("native", "fused", "int8"), default="native")
    service.add_argument("--cpu-bytes", type=int, default=CPU_BUDGET)
    service.add_argument("--reserve-fraction", type=float, default=0.6)
    service.add_argument(
        "--plan", action="store_true", help="preview without allocating or starting"
    )
    service.add_argument(
        "--check", action="store_true", help="test ordinary chat and SSE, then stop"
    )
    service.add_argument("--timeout", type=int, default=900)
    add_arguments(
        cmd.add_parser("agent-test", help="Mac tool-loop replay through LiteLLM and Dynamo")
    )
    return root.parse_args(argv)


def plan(cfg, args, folder):
    if args.gpu < 0 or args.timeout < 1:
        raise ValueError("Expected a non-negative GPU index and a positive timeout")
    return configure(
        cluster_plan(cfg, args.name, [args.gpu], False, folder),
        args.backend,
        cpu_bytes=args.cpu_bytes,
        reserve_fraction=args.reserve_fraction,
        key=os.environ.get("DI_AGENT_BRIDGE_KEY"),
        preview=args.plan,
    )


def serve(cfg, args):
    name = args.name
    port = cfg["clusters"][name]["port"]
    model = cfg["model"]["name"]
    if args.plan:
        from infer.pd import report

        front, worker = plan(cfg, args, Path("/tmp/di-agent-plan"))
        print(json.dumps(report(dict(frontend=front, worker=worker)), indent=2))
        return
    check_ports(check_cluster(cfg, name, [args.gpu], False))

    def guard():
        check_startup_memory([args.gpu], cfg["model"]["gpu_memory_utilization"], gpu_table())

    with (
        tempfile.TemporaryDirectory(prefix="di-agent-service-", dir="/tmp") as tmp,
        Services("agent-" + name, grace_period=35) as services,
    ):
        front, worker = plan(cfg, args, Path(tmp))
        services.add("frontend", *front)
        services.add("worker", *worker)
        wait_ready(services, port, model, args.timeout, guard=guard)
        guard()
        print(f"READY  http://{LOOPBACK}:{port}/v1  model={model}", flush=True)
        if args.check:
            print(json.dumps(smoke(port, model), ensure_ascii=False), flush=True)
        else:
            services.wait()


def main():
    args = arguments()
    if args.action == "agent-test":
        from benchmarks.agent_kv.gateway import main as replay

        replay(args)
    else:
        serve(load(), args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        RuntimeError,
        KeyError,
        ValueError,
        OSError,
        http.client.HTTPException,
        subprocess.SubprocessError,
    ) as exc:
        sys.exit(f"distributed-infer: {exc}")
