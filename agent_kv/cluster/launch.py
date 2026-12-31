"""Single-host DP supervisor. The controller goes away with this deployment."""

import json
import os
import secrets
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path

from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.config import LOOPBACK, ROOT
from infer.engine import check_cluster, check_startup_memory, cluster_plan, ensure_idle, gpu_table
from infer.pd import report

from . import ClusterKV
from .directory import Directory
from .rpc import RankEndpoint, controller, rank_rpc

DEFAULT_PORT = 19400


def idle(gpus):
    """An idle utilization reading alone cannot exclude another running job."""
    ensure_idle(gpus, gpu_table())
    if processes(gpus):
        raise RuntimeError("Selected GPU has active compute processes")


def processes(gpus):
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )

    indices = {
        int(i): uuid.strip()
        for i, uuid in (line.split(",") for line in query("gpu", "index,uuid").splitlines())
    }
    selected = {indices[idx] for idx in gpus}
    return {
        int(pid)
        for line in query("compute-apps", "gpu_uuid,pid").splitlines()
        for uuid, pid in [line.split(",")]
        if uuid.strip() in selected
    }


def belongs_to(pid, supervisors):
    """Consider child workers with their own process group. Only read parent PIDs."""
    seen = set()
    while pid > 1 and pid not in seen:
        if pid in supervisors:
            return True
        seen.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            return True  # Already exited.
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return False


class GuardedServices(Services):
    """Give the cards back if work outside this deployment arrives."""

    def __init__(self, gpus):
        super().__init__("agent-cluster", grace_period=35)
        self.gpus = gpus
        self.next_guard = 0

    def check(self):
        super().check()
        if time.monotonic() >= self.next_guard:
            supervisors = {p.pid for p, _ in self.procs}
            if any(not belongs_to(pid, supervisors) for pid in processes(self.gpus)):
                raise RuntimeError("Another job appeared. Stopping this deployment only.")
            self.next_guard = time.monotonic() + 5


def plan(cfg, args, root, key=None, audit=None):
    gpus = args.gpus
    if not (2 <= len(gpus) <= 4 and len(gpus) == len(set(gpus))):
        raise ValueError("Provide 2-4 distinct local GPU indices")
    if not 0 <= args.fraction < 1 or args.cpu_bytes <= 0 or args.pool_slots < 0:
        raise ValueError("Invalid primary or secondary budget")
    if not 1024 <= args.control_port <= 65535:
        raise ValueError("Expected a valid local control port")
    node = cfg["clusters"][args.name]
    if not 0 < node["metrics_port"] <= 32767:
        raise ValueError("Dynamo 1.8 requires a metrics port between 1 and 32767")
    ports = [
        args.control_port,
        node["port"],
        node["metrics_port"],
        *(node["kvcr_port"] + i for i in range(len(gpus))),
    ]
    if len(ports) != len(set(ports)) or not all(0 < port <= 65535 for port in ports):
        raise ValueError("Use distinct, valid model, metrics, control and KVCR ports")
    (front, fe), (worker, we) = cluster_plan(cfg, args.name, gpus, True, root)
    worker[worker.index("dynamo.vllm")] = "agent_kv.cluster.worker"
    slot = worker.index("--kv-transfer-config") + 1
    transfer = json.loads(worker[slot])
    extra = transfer["kv_connector_extra_config"]
    extra.update(
        spec_name="AgentTieringSpec",
        spec_module_path="agent_kv.cluster.tier",
        cpu_bytes_to_use=args.cpu_bytes,
        offload_prompt_only=True,
        eviction_policy="lru",
        agent_ipc_dir=str(root),
        agent_reserve_fraction=args.fraction,
    )
    # When the tool response extends the prompt, opportunistic lookups also
    # request new blocks which the source never computed. Limit transfers to
    # advertised hashes for the audited run. Keep the native behavior opt-in.
    extra["secondary_tiers"][0].update(
        secondary_g2_slots=args.pool_slots,
        opportunistic_query=args.opportunistic_query,
    )
    if audit:
        extra["agent_rank_audit"] = str(audit)
    worker[slot] = json.dumps(transfer)
    if args.gpu_blocks:
        from benchmarks.pressure.serve import BLOCK_BYTES

        if not args.qwen8b or args.gpu_blocks < 132:
            raise ValueError("Fixed pages require the Qwen3-8B profile and at least 132 pages")
        worker.extend(
            [
                "--kv-cache-memory-bytes",
                str(args.gpu_blocks * BLOCK_BYTES),
                "--max-num-batched-tokens",
                "8192",
            ]
        )
    for env in (we, fe):
        env.update(DYN_NAMESPACE="di-agent-cluster-" + args.name)
        for k in (
            "DI_AGENT_CONTROL_TOKEN",
            "DI_AGENT_BRIDGE_KEY",
            "DI_AGENT_EVENTS",
            "DI_AGENT_OFFER_DIR",
        ):
            env.pop(k, None)
    if key:
        we["DI_AGENT_BRIDGE_KEY"] = key.hex()
    if args.lease_fetch:
        we["DI_AGENT_OFFER_DIR"] = str(root)
    if audit:
        we["DI_AGENT_EVENTS"] = str(audit)
    for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        we[k] = str(Path(we[k]) / "cluster-kv")
    return dict(frontend=(front, fe), worker=(worker, we))


def profile(args):
    if args.qwen8b:
        from benchmarks.pressure.serve import profile as qwen

        cfg = qwen()
        cfg["model"]["path"] = str((ROOT / ".cache/pressure-Qwen3-8B").resolve())
        # Dynamo 1.8 parses DYN_SYSTEM_PORT as i16. Keep the engine ports below 32768.
        for field in ("port", "local_port", "metrics_port", "kvcr_port"):
            cfg["clusters"][args.name][field] += 1000
        cfg["gateway"]["port"] += 3500
    else:
        from infer.config import load

        cfg = load()
    return cfg


def serving_profile(args):
    """Settings that must agree across the gateway and the actual GPU host."""
    return {
        k: getattr(args, k)
        for k in (
            "name",
            "gpus",
            "gpu_blocks",
            "cpu_bytes",
            "fraction",
            "pool_slots",
            "opportunistic_query",
            "lease_fetch",
            "control_port",
            "qwen8b",
        )
    }


def preview(args):
    cfg = profile(args)
    details = report(plan(cfg, args, Path("/tmp/di-agent-preview")))
    print(
        json.dumps(
            {
                "controller": f"{LOOPBACK}:{args.control_port}",
                "profile": serving_profile(args),
                **details,
            },
            indent=2,
        )
    )


@contextmanager
def deployment(args, token, *, audit=None):
    cfg = profile(args)
    if args.qwen8b:
        from benchmarks.pressure.serve import check_tokenizer

        check_tokenizer(Path(cfg["model"]["path"]) / "tokenizer.json")
    for pkg, expected in [("vllm", "0.35.0"), ("ai-dynamo", "1.8.0"), ("kvcr", "0.2.1")]:
        if version(pkg) != expected:
            raise ValueError(f"Expected {pkg} {expected}")
    gpus = args.gpus
    if not token or len(token) != 64 or len(bytes.fromhex(token)) != 32:
        raise ValueError("Use 32 fresh random bytes encoded as hex for DI_AGENT_CONTROL_TOKEN")
    check_ports([*check_cluster(cfg, args.name, gpus, True), args.control_port])
    idle(gpus)
    node = cfg["clusters"][args.name]

    def guard():
        check_startup_memory(gpus, cfg["model"]["gpu_memory_utilization"], gpu_table())

    key = secrets.token_bytes(32)
    with tempfile.TemporaryDirectory(prefix="di-dp-", dir="/tmp") as tmp:
        root = Path(tmp)
        commands = plan(cfg, args, root, key, audit.resolve() if audit else None)
        directory = Directory(len(gpus), rank_rpc(root), key)
        with (
            controller(directory, args.control_port, token),
            closing(RankEndpoint(root, -1, directory.offer))
            if args.lease_fetch
            else nullcontext(),
            GuardedServices(gpus) as svc,
        ):
            idle(gpus)
            for label, command in commands.items():
                svc.add(label, *command)
            wait_ready(svc, node["port"], cfg["model"]["name"], args.timeout, guard=guard)
            guard()
            api = ClusterKV(args.control_port, token)
            deadline = time.monotonic() + 30
            while not all(r["reachable"] for r in api.health()["ranks"]):
                if time.monotonic() > deadline:
                    raise TimeoutError("Some DP controllers did not register")
                svc.check()
                time.sleep(0.2)
            print(
                f"READY {LOOPBACK}:{node['port']} DP{len(gpus)} controller={args.control_port}",
                flush=True,
            )
            yield cfg, api, svc


def arguments(p):
    from infer.config import parse_gpus

    p.add_argument("--name", choices=("a", "b"), default="a")
    p.add_argument("--gpus", type=parse_gpus, required=True)
    p.add_argument(
        "--qwen8b", action="store_true", help="Use the public project 8B profile and cached model"
    )
    p.add_argument(
        "--gpu-blocks", type=int, default=0, help="8B profile only. 0 uses engine sizing"
    )
    p.add_argument(
        "--pool-slots",
        type=int,
        default=256,
        help="KVCR secondary blocks per rank. 0 for peer-only tests",
    )
    p.add_argument(
        "--opportunistic-query",
        action="store_true",
        help="Allow KVCR to query beyond advertised hashes (vLLM default)",
    )
    p.add_argument(
        "--lease-fetch",
        action="store_true",
        help="If Dynamo supplies no hints, ask a live lease owner for its ready prefix",
    )
    p.add_argument("--fraction", type=float, default=0.60)
    p.add_argument("--cpu-bytes", type=int, default=2000000000, help="Primary CPU bytes per rank")
    p.add_argument("--control-port", type=int, default=DEFAULT_PORT)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--plan", action="store_true")


def run(args):
    if args.plan:
        return preview(args)
    token = os.environ.pop("DI_AGENT_CONTROL_TOKEN", "")
    with deployment(args, token) as (_, _, svc):
        svc.wait()
