"""InferShuttle | Run GPU workers, serve multiple pools and verify failover."""

import argparse
import http.client
import json
import shutil
import subprocess
import sys
import tempfile
from importlib import import_module, metadata
from pathlib import Path

from .children import Services, check_ports
from .client import smoke, wait_ready
from .config import LOOPBACK, load, parse_gpus, target_names
from .engine import check_cluster, check_startup_memory, cluster_plan, gpu_table
from .gateway import STRATEGIES, backends, local_key, start_proxies
from .operators.push import CUSTOM_TP, TP_MODES

COMMANDS = {
    "serve": ("infer.platform.server", "serve OpenAI chat across inference pools"),
    "admin": ("infer.platform.admin", "check health, inspect traces or manage drains"),
    "fleet-check": ("infer.platform.check", "compare direct gateways before maintenance"),
    "init-domain": ("infer.platform.bootstrap", "initialize or verify a shared Redis domain"),
    "catalog": ("infer.platform.catalog", "manage versioned pool definitions"),
    "verify-pool": ("infer.platform.compat", "check a pool against its serving contract"),
    "drill": ("benchmarks.drill.cli", "run a local fault drill without a GPU"),
    "capacity": ("benchmarks.capacity.cli", "measure SLO-qualified capacity"),
    "resilience": ("benchmarks.resilience.cli", "evaluate capacity with one pool offline"),
    "release-gate": ("benchmarks.release_gate.cli", "check workload regressions"),
}


def arguments():
    p = argparse.ArgumentParser(prog="./di", description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description)
    tunnels = commands.add_parser("tunnels", help="supervise independent SSH forwards")
    tunnels.add_argument("--targets", default="a,b")
    tunnels.add_argument("--no-metrics", action="store_true")
    commands.add_parser("doctor", help="report versions and visible GPUs without allocating VRAM")
    gpu = commands.add_parser("cluster", help="Linux: start a Dynamo frontend + a DP vLLM worker")
    gpu.add_argument("--name", default="a")
    gpu.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    gpu.add_argument(
        "--allreduce",
        default="default",
        choices=TP_MODES,
    )
    gpu.add_argument(
        "--decode-graph",
        action="store_true",
        help="Capture TP decode batches 1-8, matching the serving benchmark",
    )
    gpu.add_argument("--plan", action="store_true", help="inspect parallelism without a GPU")
    gpu.add_argument("--gpus", required=True, help="Explicit list of idle local GPUs, e.g. 0,1")
    gpu.add_argument("--kvcr", action="store_true", help="enable KVCR peer transfers for DP>=2")
    gpu.add_argument("--timeout", type=int, default=600)
    gpu.add_argument(
        "--check",
        action="store_true",
        help="check chat, SSE and optional KVCR transfer, then stop",
    )
    from .pd import register as register_pd

    register_pd(commands)
    ops = commands.add_parser("operators", help="Check the offline report or run GPU validations")
    ops.add_argument(
        "kind",
        choices=("allreduce", "kv", "report"),
        help="report is read-only and does not use a GPU",
    )
    ops.add_argument("--gpus", help="four for AllReduce, one for KV tests")
    ops.add_argument("--trials", type=int, help="GPU benchmark repetitions (default 7)")
    proxy = commands.add_parser("gateway", help="Mac: start a local LiteLLM gateway")
    proxy.add_argument("--strategy", choices=STRATEGIES, default="baseline")
    proxy.add_argument(
        "--trace", action="store_true", help="save decisions without prompts or keys"
    )
    proxy.add_argument("--targets", default="a", help="a, a,b, pd or a,pd")
    proxy.add_argument("--tunnels", action="store_true", help="manage SSH -L in this process")
    proxy.add_argument(
        "--check", action="store_true", help="smoke test and stop instead of serving"
    )
    proxy.add_argument(
        "--no-health-checks", action="store_true", help="disable background probes"
    )
    metrics = commands.add_parser(
        "metrics", help="inspect live per-rank vLLM gauges from the Mac"
    )
    metrics.add_argument("--targets", default="a,b")
    metrics.add_argument("--tunnels", action="store_true")
    compare = commands.add_parser("compare", help="paired benchmark on two live clusters")
    compare.add_argument("--tunnels", action="store_true")
    compare.add_argument("--sessions", type=int, default=40, help="sessions per arm and repeat")
    compare.add_argument("--turns", type=int, default=3)
    compare.add_argument("--concurrency", type=int, default=4)
    compare.add_argument(
        "--repeats", type=int, default=2, help="alternate the order on each repeat"
    )
    compare.add_argument(
        "--scenarios", default="balanced", help="comma list: balanced,busy-b,busy-a"
    )
    compare.add_argument(
        "--follow-sessions",
        action="store_true",
        help="reuse each arm's sessions and prompt prefixes across successive scenarios",
    )
    compare.add_argument(
        "--pressure-per-rank",
        type=int,
        default=12,
        help="additional clients on the busy cluster, per rank",
    )
    mixed = commands.add_parser(
        "compare-mixed", help="compare all three strategies with mixed-length streaming requests"
    )
    mixed.add_argument("--tunnels", action="store_true")
    mixed.add_argument(
        "--co-located",
        action="store_true",
        help="forward B to the same SSH host as A, preserving separate engines",
    )
    mixed.add_argument(
        "--requests", type=int, default=120, help="per strategy, concurrency level and repeat"
    )
    mixed.add_argument(
        "--concurrency", default="8,24", help="comma-separated closed-loop client counts"
    )
    mixed.add_argument("--repeats", type=int, default=6)
    mixed.add_argument("--long-percent", type=int, default=25)
    mixed.add_argument(
        "--common-cap",
        action="store_true",
        help="set both output limits to 128 and let the short answer finish naturally",
    )
    mixed.add_argument("--seed", type=int, default=20261226)
    test = commands.add_parser("smoke", help="validate model discovery, chat and streaming")
    test.add_argument("--target", default="gateway", help="gateway, a or b (direct Linux port)")
    test.add_argument("--base-url", help="platform or compatible /v1 endpoint (with --model)")
    test.add_argument("--model", help="model alias on the platform endpoint")
    test.add_argument("--key-env", help="platform API key variable (default INFER_API_KEY)")
    bench = commands.add_parser("bench", help="run a small closed-loop SSE session workload")
    bench.add_argument("--target", default="gateway", help="gateway or direct Linux cluster")
    bench.add_argument("--sessions", type=int, default=4)
    bench.add_argument("--turns", type=int, default=2)
    bench.add_argument("--concurrency", type=int, default=2)
    kv = commands.add_parser("kv-test", help="Linux: verify actual KV transfer between DP ranks")
    kv.add_argument("--name", default="a")
    args = p.parse_args()
    if args.action == "operators":
        if args.kind == "report":
            if args.gpus is not None or args.trials is not None:
                ops.error("report reads the archived results and takes no GPU options")
        elif not args.gpus:
            ops.error("--gpus is required for allreduce and kv")
        elif args.trials is None:
            args.trials = 7
    return args


def doctor(cfg):
    report = {"python": sys.version.split()[0], "packages": {}, "model": cfg["model"]["name"]}
    for name in ["litellm", "ai-dynamo", "ai-dynamo-runtime", "vllm", "kvcr", "nixl", "torch"]:
        try:
            report["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report["packages"][name] = None
    if path := cfg["model"].get("path"):
        report["model_config_found"] = (Path(path) / "config.json").is_file()
    if shutil.which("nvidia-smi"):
        report["gpus"] = gpu_table()
    print(json.dumps(report, indent=2))


def announce(port, name):
    print(f"READY  http://{LOOPBACK}:{port}/v1  model={name}", flush=True)


def serve_cluster(cfg, args):
    gpus = parse_gpus(args.gpus)
    key = args.name
    cluster = cfg["clusters"][key]
    model = cfg["model"]["name"]
    port = cluster["port"]
    if args.plan:
        from .pd import report

        f, w = cluster_plan(
            cfg,
            key,
            gpus,
            args.kvcr,
            Path("/tmp/di-plan"),
            tp=args.tp,
            allreduce=args.allreduce,
            decode_graph=args.decode_graph,
        )
        print(json.dumps(report({"frontend": f, "worker": w}), indent=2))
        return
    check_ports(check_cluster(cfg, key, gpus, args.kvcr))

    def guard():
        check_startup_memory(gpus, cfg["model"]["gpu_memory_utilization"], gpu_table())

    # Dynamo file discovery needs a local filesystem. Never reuse stale endpoints.
    with (
        tempfile.TemporaryDirectory(prefix=f"di-{key}-", dir="/tmp") as tmp,
        Services(key, grace_period=35 if args.tp > 1 else 0) as services,
    ):
        front, worker = cluster_plan(
            cfg,
            key,
            gpus,
            args.kvcr,
            Path(tmp),
            tp=args.tp,
            allreduce=args.allreduce,
            decode_graph=args.decode_graph,
        )
        services.add("frontend", *front)
        services.add("worker", *worker)
        wait_ready(services, port, model, args.timeout, guard=guard)
        guard()
        announce(port, model)
        if args.check:
            print(json.dumps(smoke(port, model), ensure_ascii=False), flush=True)
            if args.kvcr:
                from .kvcheck import verify_transfer

                print(json.dumps(verify_transfer(cfg, key), indent=2), flush=True)
        else:
            services.wait()
    if args.check and args.allreduce in CUSTOM_TP:
        from .engine import check_tp_log

        print(json.dumps(check_tp_log(services.run / "worker.log", args.allreduce)), flush=True)


def serve_gateway(cfg, args):
    targets = target_names(cfg, args.targets)
    port = cfg["gateway"]["port"]
    alias = cfg["model"]["alias"]
    with backends(
        cfg, targets, tunnels=args.tunnels, metrics=args.strategy != "baseline", managed=True
    ) as (services, _):
        token = start_proxies(
            services,
            cfg,
            targets,
            {args.strategy: port},
            checks=not args.no_health_checks,
            trace=args.trace,
        )
        announce(port, alias)
        if args.check:
            print(json.dumps(smoke(port, alias, token), ensure_ascii=False), flush=True)
        else:
            services.wait()


def main():
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        return import_module(COMMANDS[sys.argv[1]][0]).main(sys.argv[2:])
    if sys.argv[1:2] == ["smoke"] and any(
        arg.partition("=")[0] in {"--base-url", "--model", "--key-env"}
        for arg in sys.argv[2:]
    ):
        return import_module("infer.platform.smoke").main(sys.argv[2:])
    args = arguments()
    if args.action == "operators" and args.kind == "report":
        from benchmarks.ops.report import OUTPUT, build

        build(OUTPUT, check=True)
        return
    cfg = load()
    if args.action == "doctor":
        doctor(cfg)
    elif args.action == "tunnels":
        from .gateway import serve_tunnels

        serve_tunnels(cfg, target_names(cfg, args.targets), metrics=not args.no_metrics)
    elif args.action == "cluster":
        serve_cluster(cfg, args)
    elif args.action == "pd":
        from .pd import serve

        serve(cfg, args)
    elif args.action == "operators":
        if args.kind == "allreduce":
            from .operators.bench import run_tp

            run_tp(cfg, args)
        else:
            from .operators.kv_bench import run_kv

            run_kv(cfg, args)
    elif args.action == "compare":
        from .compare import compare

        compare(cfg, args)
    elif args.action == "compare-mixed":
        from .mixed import compare_mixed

        compare_mixed(cfg, args)
    elif args.action == "metrics":
        targets = target_names(cfg, args.targets)
        with backends(cfg, targets, tunnels=args.tunnels, metrics=True) as (_, collector):
            print(json.dumps(collector.current(), indent=2))
    elif args.action == "gateway":
        serve_gateway(cfg, args)
    elif args.action in ("smoke", "bench"):
        if args.target == "gateway":
            dest = (cfg["gateway"]["port"], cfg["model"]["alias"], local_key())
        else:
            dest = (cfg["clusters"][args.target]["port"], cfg["model"]["name"], None)
        if args.action == "smoke":
            result = smoke(*dest)
        else:
            from .bench import bench

            result = bench(
                *dest, sessions=args.sessions, turns=args.turns, concurrency=args.concurrency
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("failed"):
            sys.exit(1)
    elif args.action == "kv-test":
        from .kvcheck import verify_transfer

        result = verify_transfer(cfg, args.name)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        sys.exit(main())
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
