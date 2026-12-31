"""One Dynamo route, one prefill worker and one decode worker, each with TP=DP=1."""

import ipaddress
import json
import math
import re
import tempfile
import time
import uuid
from importlib import metadata
from pathlib import Path

from .children import Services, check_ports
from .client import chat, request, wait_ready
from .config import LOOPBACK, parse_gpus
from .engine import check_cluster, check_startup_memory, cluster_plan, gpu_table
from .operators.pipeline import ADAPTIVE, choose_read, split_threshold


def register(commands):
    p = commands.add_parser("pd", help="Linux: local or cross-host Dynamo 1P1D")
    p.add_argument("--role", choices=("pair", "prefill", "decode"), default="pair")
    p.add_argument("--gpus", required=True, help="pair: P,D indices; split: one local index")
    p.add_argument("--host", help="split: this worker's peer-reachable IPv4 address")
    p.add_argument("--etcd", help="split: shared etcd endpoint, e.g. http://10.0.0.1:2379")
    p.add_argument("--device", help="UCX network interface, e.g. bond1 or eth0")
    p.add_argument("--buffer", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--transfer",
        choices=("native", "fused", "pipeline", "int8", *ADAPTIVE),
        default="native",
        help="NIXL backend. INT8 is lossy",
    )
    p.add_argument(
        "--chunk-blocks",
        type=int,
        default=1,
        help="fixed physical pages per READ for pipeline/int8",
    )
    p.add_argument("--kv-mib", type=int, default=2048, help="custom backend per-worker KV budget")
    p.add_argument(
        "--ucx-split-batch-size",
        type=split_threshold,
        help="UCX thread-pool threshold in NIXL descriptors per READ (default: plugin setting)",
    )
    p.add_argument("--tcp", action="store_true", help="force UCX TCP + cuda_copy")
    p.add_argument(
        "--conditional", action="store_true", help="experimental Dynamo hybrid routing"
    )
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--plan", action="store_true", help="show commands only, no GPU access")
    p.add_argument(
        "--check", action="store_true", help="require a nonempty NIXL transfer and exit"
    )


def _validate(args):
    gpus = parse_gpus(args.gpus)
    pair = args.role == "pair"
    if len(gpus) != (2 if pair else 1):
        raise ValueError("pair requires exactly two GPUs; each split role requires one")
    if pair and (args.host or args.etcd):
        raise ValueError("pair uses local discovery; omit --host and --etcd")
    if not pair:
        if not args.host or not args.etcd:
            raise ValueError("split workers require --host and --etcd")
        addr = ipaddress.IPv4Address(args.host)
        if addr.is_loopback or addr.is_unspecified or addr.is_multicast:
            raise ValueError("--host must reach the other worker")
        if not re.fullmatch(r"https?://[A-Za-z0-9.-]+:[0-9]{1,5}", args.etcd):
            raise ValueError("use http(s)://host:port for --etcd")
        if not 1 <= int(args.etcd.rsplit(":", 1)[1]) <= 65535:
            raise ValueError("invalid etcd port")
    if args.role == "prefill" and (args.check or args.conditional):
        raise ValueError("run --check or --conditional on the frontend (decode) side")
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    if args.transfer != "native" and args.buffer != "cpu":
        raise ValueError("Fused, pipelined and INT8 backends require --buffer cpu")
    if args.transfer in ADAPTIVE and args.chunk_blocks != 1:
        raise ValueError("--chunk-blocks only controls fixed chunking")
    if args.chunk_blocks < 1 or args.kv_mib < 64:
        raise ValueError("Provide positive chunk size and at least 64 MiB KV")
    return gpus


def plan(cfg, args, directory: Path):
    """Keep the gateway's public HTTP and metrics endpoints on the decode host."""
    gpus = _validate(args)
    commands = {}
    for role, gpu in zip(
        ("prefill", "decode") if args.role == "pair" else (args.role,), gpus, strict=True
    ):
        (front, fe), (cmd, env) = cluster_plan(cfg, "pd", [gpu], False, directory)
        # Separate the NIXL worker's lifetime from the EngineCore signal loop,
        # even with one GPU. The engine can then drain and close its IPC.
        cmd.extend(["--distributed-executor-backend", "mp", "--shutdown-timeout", "20"])
        env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "15")
        env.setdefault("UCX_RCACHE_MAX_UNRELEASED", "1024")
        # Both host-local bridges publish to one Dynamo namespace. Their vLLM
        # event sockets must be distinct even when the workers share a server.
        events = json.loads(cmd[cmd.index("--kv-events-config") + 1])
        events["endpoint"] = f"ipc://{directory}/{role}-inproc"
        cmd[cmd.index("--kv-events-config") + 1] = json.dumps(events)
        if args.role != "pair":
            for e in (fe, env):
                e.pop("DYN_FILE_KV", None)
                e.update(
                    DYN_DISCOVERY_BACKEND="etcd",
                    ETCD_ENDPOINTS=args.etcd,
                    DYN_TCP_RPC_HOST=args.host,
                    DYN_TCP_RESPONSE_STREAM_HOST=args.host,
                    DYN_EVENT_PLANE_HOST=args.host,
                )
        env.update(
            VLLM_HOST_IP=args.host or LOOPBACK,
            VLLM_NIXL_SIDE_CHANNEL_HOST=args.host or LOOPBACK,
            VLLM_NIXL_SIDE_CHANNEL_PORT=str(cfg["pd"][role + "_side_port"]),
        )
        if args.device:
            env["UCX_NET_DEVICES"] = args.device
        if args.tcp:
            env["UCX_TLS"] = "tcp,cuda_copy,self"
        connector = {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_producer" if role == "prefill" else "kv_consumer",
            "kv_buffer_device": args.buffer,
        }
        if args.transfer != "native":
            env["PYTHONPATH"] = (
                str(Path(__file__).resolve().parents[1]) + ":" + env.get("PYTHONPATH", "")
            )
            connector.update(
                kv_connector_module_path="infer.operators.connector",
                kv_connector_extra_config={
                    "di_mode": args.transfer,
                    "di_chunk_blocks": args.chunk_blocks,
                },
            )
            cmd.extend(["--kv-cache-memory-bytes", str(args.kv_mib * 1024**2)])
        threshold = getattr(args, "ucx_split_batch_size", None)
        if threshold is not None:
            extra = connector.setdefault("kv_connector_extra_config", {})
            extra["ucx_backend_params"] = {"split_batch_size": str(split_threshold(threshold))}
            if args.check and role == "decode" and args.transfer == "fused":
                extra["di_audit"] = True
        cmd.extend(["--disaggregation-mode", role, "--kv-transfer-config", json.dumps(connector)])
        if role == "prefill":
            env["DYN_SYSTEM_PORT"] = str(cfg["pd"]["prefill_metrics_port"])
        else:
            if args.conditional:
                front.append("--router-conditional-disagg")
            commands["frontend"] = front, fe
        commands[role] = cmd, env
    return commands


def report(commands):
    keys = (
        "CUDA_VISIBLE_DEVICES",
        "DYN_NAMESPACE",
        "DYN_FILE_KV",
        "DYN_DISCOVERY_BACKEND",
        "DYN_TCP_RPC_HOST",
        "DYN_SYSTEM_PORT",
        "ETCD_ENDPOINTS",
        "VLLM_NIXL_SIDE_CHANNEL_HOST",
        "VLLM_NIXL_SIDE_CHANNEL_PORT",
        "UCX_TLS",
        "UCX_NET_DEVICES",
        "DI_TP_BACKEND",
        "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
        "NCCL_P2P_LEVEL",
    )
    return {
        k: {"command": c, "env": {x: e[x] for x in keys if x in e}}
        for k, (c, e) in commands.items()
    }


def transferred(text):
    """Read only the sum, never histogram buckets, descriptor counts or log text."""
    total = 0.0
    for line in text.splitlines():
        match = re.match(r"^vllm[:_]nixl_bytes_transferred_sum(?:\{[^}]*\})?\s+(\S+)", line)
        if match:
            value = float(match[1])
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid NIXL counter")
            total += value
    return total


def check_ucx_log(directory, threshold, *, pair):
    """Collect initialized backend settings from the workers on this host."""
    observed = {}
    for role in ("prefill", "decode") if pair else ("decode",):
        log = (directory / (role + ".log")).read_text(errors="replace")
        rows = re.findall(r"DI_KV_UCX split_batch_size=(\d+) num_threads=(\d+)", log)
        if len(rows) != 1 or int(rows[0][0]) != threshold or int(rows[0][1]) < 1:
            raise RuntimeError(f"Missing or incorrect UCX backend parameters on {role}")
        observed[role] = dict(split_batch_size=int(rows[0][0]), num_threads=int(rows[0][1]))
    if pair and observed["prefill"] != observed["decode"]:
        raise RuntimeError("P/D UCX backend parameters disagree")
    return observed


def check_kv_log(directory, mode, received, chunk_blocks, *, pair, threshold=None):
    """A successful chat alone cannot prove a custom data path was active."""
    from .operators.staging import wire_bytes

    decode = (directory / "decode.log").read_text(errors="replace")
    shape = re.search(
        r"DI_KV_READY layers=(\d+) blocks=\d+ page_bytes=(\d+) wire_bytes=(\d+)", decode
    )
    if not shape or "DI_KV_ACTIVE direction=h2d" not in decode:
        raise RuntimeError(f"Missing custom KV decode activity. See {directory}")
    layers, raw, wire = map(int, shape.groups())
    if wire != wire_bytes(raw, mode == "int8") or layers <= 0:
        raise RuntimeError(f"Unexpected {mode} KV wire format. See {directory}")
    pages, remainder = divmod(received, layers * wire)
    if pages < 1 or remainder:
        raise RuntimeError(f"Transfer did not cover complete KV pages. See {directory}")
    if pair:
        prefill = (directory / "prefill.log").read_text(errors="replace")
        if "DI_KV_ACTIVE direction=d2h" not in prefill:
            raise RuntimeError(f"Missing custom prefill gather. See {directory}")
    if mode in ("pipeline", "int8") and pages > chunk_blocks:
        if "DI_KV_PIPELINE chunks=" not in decode:
            raise RuntimeError(f"No chunked NIXL reads observed. See {directory}")
    result = {"pages": pages, "uncompressed_bytes": pages * layers * raw}
    if threshold is not None:
        result["observed_ucx"] = check_ucx_log(directory, threshold, pair=pair)
    if mode in ADAPTIVE or (mode == "fused" and threshold is not None):
        choices = re.findall(
            r"DI_KV_(?:PIPELINE|BULK) chunks=(\d+) window=(\d+) pages=(\d+) bytes=(\d+) width=(\d+)",
            decode,
        )
        plans = []
        for row in choices:
            count, depth, n, size, chunk = map(int, row)
            if n < 1 or n * layers * wire != size:
                raise RuntimeError("Invalid adaptive KV wire size")
            width, window = (n, 1) if mode == "fused" else choose_read(n, layers * wire, mode)
            if (
                chunk != width
                or count != (n + width - 1) // width
                or depth not in ({2, 4} if window == 4 else {window})
            ):
                raise RuntimeError("Invalid adaptive KV plan")
            plans.append(dict(pages=n, reads=count, width=chunk, window=depth))
        if not plans or sum(x["pages"] for x in plans) != pages:
            raise RuntimeError("Adaptive KV plans and NIXL counters disagree")
        result["read_plans"] = plans
    return result


def verify(cfg, services, timeout=45, *, transfer="native", extended=False):
    node = cfg["clusters"]["pd"]
    model = cfg["model"]["name"]

    def read():
        return transferred(request(node["metrics_port"], "/metrics", raw=True, timeout=5))

    before = read()
    repeats = 800 if transfer == "tail" else 480 if extended or transfer in ADAPTIVE else 90
    prompt = uuid.uuid4().hex + " " + "green blue " * repeats + "Name one color. /no_think"
    result = chat(node["port"], model, uuid.uuid4().hex, stream=True, prompt=prompt)
    until = time.monotonic() + timeout
    while True:
        services.check()
        delta = read() - before
        if delta > 0:
            return {
                "received_bytes": int(delta),
                "ttft_ms": result["ttft_ms"],
                "chunks": result["chunks"],
                "model": model,
            }
        if time.monotonic() >= until:
            raise RuntimeError("No verified decode-side NIXL bytes. Check both worker logs.")
        time.sleep(0.5)


def serve(cfg, args):
    gpus = _validate(args)
    if args.plan:
        print(json.dumps(report(plan(cfg, args, Path("/tmp/di-pd-plan"))), indent=2))
        return
    try:
        metadata.version("nixl")
    except metadata.PackageNotFoundError as e:
        raise RuntimeError("NIXL missing; install requirements/engine.txt") from e
    check_cluster(cfg, "pd", gpus, False)
    node = cfg["clusters"]["pd"]
    model = cfg["model"]
    ports = []
    if args.role != "prefill":
        ports += [node["port"], node["metrics_port"], cfg["pd"]["decode_side_port"]]
    if args.role != "decode":
        ports += [cfg["pd"]["prefill_metrics_port"], cfg["pd"]["prefill_side_port"]]
    check_ports(ports)

    def guard():
        check_startup_memory(gpus, model["gpu_memory_utilization"], gpu_table())

    with (
        tempfile.TemporaryDirectory(prefix="di-pd-", dir="/tmp") as temp,
        Services("pd", grace_period=45) as svc,
    ):
        commands = plan(cfg, args, Path(temp))
        for label in ("frontend", "prefill", "decode"):
            if label in commands:
                svc.add(label, *commands[label])
        if "frontend" not in commands:
            svc.wait()
            return
        wait_ready(svc, node["port"], model["name"], args.timeout, guard=guard)
        guard()
        print(f"READY  http://{LOOPBACK}:{node['port']}/v1  model={model['name']}", flush=True)
        if args.check:
            threshold = getattr(args, "ucx_split_batch_size", None)
            result = verify(
                cfg,
                svc,
                transfer=args.transfer,
                extended=threshold is not None and args.transfer == "fused",
            )
            result["transfer"] = args.transfer
            if threshold is not None:
                result["ucx_split_batch_size"] = threshold
            if args.transfer != "native":
                result.update(
                    check_kv_log(
                        svc.run,
                        args.transfer,
                        result["received_bytes"],
                        args.chunk_blocks,
                        pair=args.role == "pair",
                        threshold=threshold,
                    )
                )
            print(json.dumps(result, indent=2), flush=True)
        else:
            svc.wait()
