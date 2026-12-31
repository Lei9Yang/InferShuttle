"""Per-host Dynamo runtime. No global multi-node tensor-parallel process group."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .config import LOOPBACK, ROOT
from .operators.push import CUSTOM_TP, TP_MODES


def gpu_table():
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi missing. Run the cluster on a Linux GPU host.")
    fields = "index,name,memory.total,memory.used,utilization.gpu"
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        timeout=12,
        text=True,
    )
    result = {}
    for line in output.splitlines():
        idx, name, total, used, utilization = (col.strip() for col in line.split(","))
        result[int(idx)] = {
            "name": name,
            "total_mib": int(total),
            "used_mib": int(used),
            "gpu_util_pct": int(utilization),
        }
    return result


def ensure_idle(gpus, table):
    for idx in gpus:
        row = table.get(idx)
        if row is None:
            raise ValueError(f"GPU {idx} is not visible to nvidia-smi")
        if row["used_mib"] > 1024 or row["gpu_util_pct"] > 10:
            raise RuntimeError(f"GPU {idx} appears busy ({row}). Pick an idle GPU.")


def check_startup_memory(gpus, fraction, table):
    """Catch occupancy changes during long imports. Never stop other jobs."""
    for idx in gpus:
        row = table[idx]
        # Allow for the context, workspaces and sampling during profiling.
        limit = row["total_mib"] * fraction + 3072
        if row["used_mib"] > limit:
            raise RuntimeError(
                f"GPU {idx} now uses {row['used_mib']} MiB, over this launch's "
                f"budget plus headroom ({limit:.0f} MiB). Stopping this launch."
            )


def kv_config(cluster, count):
    if count < 2:
        raise ValueError("KVCR peer-transfer demo requires at least two local ranks")
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 2_000_000_000,
            "self_describing_kv_events": True,
            "secondary_tiers": [
                {
                    "type": "kvcr",
                    "router_capabilities": ["router_hint"],
                    "control_ports": [cluster["kvcr_port"] + i for i in range(count)],
                    "control_host": LOOPBACK,
                    "control_advertise_host": LOOPBACK,
                    "secondary_g2_slots": 256,
                    "enable_telemetry": True,
                }
            ],
        },
    }


def cluster_plan(
    cfg, key, gpus, use_kvcr, discovery: Path, *, tp=1, allreduce="default", decode_graph=False
):
    node = cfg["clusters"][key]
    model = cfg["model"]
    if tp not in (1, 2, 4) or len(gpus) % tp:
        raise ValueError("GPU count must be divisible by TP (1, 2, 4)")
    if use_kvcr and tp != 1:
        raise ValueError("The KVCR demo uses separate TP1 ranks")
    if allreduce not in TP_MODES:
        raise ValueError("Unknown AllReduce implementation")
    if allreduce != "default" and tp == 1:
        raise ValueError("TP1 does not run tensor-parallel AllReduce")
    if allreduce in CUSTOM_TP and tp != 4:
        raise ValueError("Custom PCIe kernels require TP4")
    count = len(gpus) // tp
    path = model.get("path", model["name"])
    env = os.environ.copy()
    env.update(
        DYN_DISCOVERY_BACKEND="file",
        DYN_FILE_KV=str(discovery / "registry"),
        DYN_NAMESPACE=f"di-{key}",
        DYN_REQUEST_PLANE="tcp",
        DYN_RESPONSE_PLANE="tcp",
        DYN_EVENT_PLANE="zmq",
        DYN_SYSTEM_HOST=LOOPBACK,
        DYN_SYSTEM_PORT="-1",
        DYN_TCP_RPC_HOST=LOOPBACK,
        DYN_TCP_RESPONSE_STREAM_HOST=LOOPBACK,
        DYN_EVENT_PLANE_HOST=LOOPBACK,
        PYTHONHASHSEED="0",
        VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        XDG_CACHE_HOME=str(ROOT / ".cache" / "runtime"),
        FLASHINFER_WORKSPACE_BASE=str(ROOT),
        FLASHINFER_CACHE_DIR=str(ROOT / ".cache" / "flashinfer"),
        VLLM_USE_FLASHINFER_SAMPLER=os.getenv("VLLM_USE_FLASHINFER_SAMPLER", "0"),
        CUDA_CACHE_PATH=str(ROOT / ".cache" / "cuda"),
        TRITON_CACHE_DIR=str(ROOT / ".cache" / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(ROOT / ".cache" / "torchinductor"),
        VLLM_CACHE_ROOT=str(ROOT / ".cache" / "vllm"),
        VLLM_CONFIG_ROOT=str(ROOT / ".cache" / "config"),
        HF_HOME=str(ROOT / ".cache" / "hf"),
        VLLM_HOST_IP=LOOPBACK,
        TMPDIR=str(discovery.parent),
    )
    if "path" in model:
        env["HF_HUB_OFFLINE"] = "1"
    front_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    worker_env = {
        **env,
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "DYN_SYSTEM_PORT": str(node["metrics_port"]),
    }
    events = {
        "publisher": "zmq",
        "topic": "kv-events",
        "enable_kv_cache_events": True,
        # vLLM 0.35 connects (doesn't bind) for explicit TCP loopback.
        # A private Unix socket binds locally. Both vLLM and Dynamo use
        # offset_endpoint_port, which adds a DP suffix for "inproc" names.
        "endpoint": f"ipc://{discovery}/kv-inproc",
    }
    front = [
        sys.executable,
        "-m",
        "dynamo.frontend",
        "--router-mode",
        "kv",
        "--http-host",
        LOOPBACK,
        "--http-port",
        str(node["port"]),
    ]
    worker = [
        sys.executable,
        "-m",
        "dynamo.vllm",
        "--model",
        path,
        "--served-model-name",
        model["name"],
        "--data-parallel-size",
        str(count),
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        str(model["max_model_len"]),
        "--max-num-seqs",
        str(model["max_num_seqs"]),
        "--gpu-memory-utilization",
        str(model["gpu_memory_utilization"]),
        "--block-size",
        str(model["block_size"]),
        "--dtype",
        "bfloat16",
        "--attention-backend",
        model["attention_backend"],
        "--enforce-eager",
        "--enable-prefix-caching",
        "--kv-events-config",
        json.dumps(events),
    ]
    if tp > 1:
        # Let vLLM drain its work queue and shut down CUDA IPC users together.
        worker_env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "15")
        worker.extend(["--shutdown-timeout", "10"])
    if allreduce != "default":
        worker_env.setdefault("NCCL_P2P_LEVEL", "PHB")
        worker_env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = str(int(allreduce == "flashinfer"))
        if allreduce == "flashinfer":
            worker.remove("--enforce-eager")
        else:
            worker.append("--disable-custom-all-reduce")
        if allreduce in CUSTOM_TP:
            worker_env["DI_TP_BACKEND"] = allreduce
            worker.extend(["--worker-cls", "infer.operators.tp_worker.TPWorker"])
    if decode_graph:
        if tp == 1:
            raise ValueError("Decode graph option requires tensor parallelism")
        if "--enforce-eager" in worker:
            worker.remove("--enforce-eager")
        sizes = list(range(1, min(8, model["max_num_seqs"]) + 1))
        graph = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": sizes,
        }
        worker.extend(["--compilation-config", json.dumps(graph)])
    if use_kvcr:
        front_env["DYN_ROUTER_WORKER_SELECTION_POLICY"] = "kvcr"
        worker.extend(["--kv-transfer-config", json.dumps(kv_config(node, count))])
    return (front, front_env), (worker, worker_env)


def check_tp_log(log, mode):
    text = log.read_text(errors="replace")
    ranks = set(re.findall(rf"DI_TP_ACTIVE backend={re.escape(mode)} rank=(\d+) bytes=\d+", text))
    if ranks != {"0", "1", "2", "3"}:
        raise RuntimeError(f"Missing {mode} dispatch on one or more ranks. See {log}")
    if re.search(
        r"CUDA error:|AcceleratorError:|unspecified launch failure|illegal memory access", text
    ):
        raise RuntimeError(f"GPU error during {mode} check or shutdown. See {log}")
    finished = dict(
        re.findall(rf"DI_TP_DONE backend={re.escape(mode)} rank=(\d+) calls=(\d+)", text)
    )
    if set(finished) != ranks or len(set(finished.values())) != 1 or "0" in finished.values():
        raise RuntimeError(f"Incomplete or inconsistent {mode} rank shutdown. See {log}")
    evidence = {
        "backend": mode,
        "active_ranks": sorted(map(int, ranks)),
        "calls_per_rank": int(finished["0"]),
    }
    traces = [json.loads(x) for x in re.findall(r"DI_TP_SHAPES (\{[^\n]*?\}\})", text)]
    if traces or mode in ("push-auto", "push-grid"):
        if sorted(x["rank"] for x in traces) != [0, 1, 2, 3] or any(
            x["dispatch"] != traces[0]["dispatch"] for x in traces
        ):
            raise RuntimeError("Missing or inconsistent rank dispatch shapes")
        evidence.update(host_dispatch=traces[0]["dispatch"], downgraded="DI_TP_DOWNGRADE" in text)
    return evidence


def check_cluster(cfg, key, gpus, kvcr):
    from importlib.metadata import PackageNotFoundError, version

    packages = ["ai-dynamo", "vllm"] + (["kvcr", "nixl"] if kvcr else [])
    for name in packages:
        try:
            version(name)
        except PackageNotFoundError as exc:
            raise RuntimeError(f"Missing {name}. Run scripts/install.sh engine.") from exc
    model = cfg["model"]
    if "path" in model and not (Path(model["path"]) / "config.json").is_file():
        raise ValueError("Expected a local model directory with config.json: " + model["path"])
    ensure_idle(gpus, gpu_table())
    node = cfg["clusters"][key]
    ports = [node["port"], node["metrics_port"]]
    if kvcr:
        ports.extend([node["kvcr_port"] + i for i in range(len(gpus))])
        if shutil.disk_usage("/dev/shm").free < 3_000_000_000 * len(gpus):
            raise RuntimeError("KVCR demo needs at least 3 GB free /dev/shm per rank")
    return ports
