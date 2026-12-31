"""One ephemeral Dynamo + vLLM service, driven by the gateway process over SSH."""

import argparse
import os
import select
import sys
import tempfile
import time
from pathlib import Path

from agent_kv.launch import configure
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, check_tokenizer, profile
from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.config import ROOT
from infer.engine import check_cluster, check_startup_memory, cluster_plan, gpu_table


def config():
    data = profile()
    for field in ("port", "local_port", "metrics_port"):
        data["clusters"]["b"][field] += 2300
    data["gateway"]["port"] += 2300
    return data


def serve(args):
    key = sys.stdin.readline().strip()
    if len(bytes.fromhex(key)) != 32:
        raise ValueError("Start with the agent gateway driver")
    cfg = config()
    cfg["model"]["path"] = str(args.model.resolve())
    check_tokenizer(args.model / "tokenizer.json")
    check_ports(check_cluster(cfg, "b", [args.gpu], False))
    with tempfile.TemporaryDirectory(prefix="di-agent-http-", dir="/tmp") as tmp:
        events = Path(tmp) / "events.jsonl"
        try:
            with Services("agent-http", grace_period=15) as svc:
                plan = cluster_plan(cfg, "b", [args.gpu], False, Path(tmp))
                (front, fe), (worker, we) = configure(plan, args.backend, events=events, key=key)
                for env in (fe, we):
                    env["DYN_NAMESPACE"] = "di-agent-http"
                we["TRITON_CACHE_DIR"] = str(ROOT / ".cache/triton/agent-http")
                we["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / ".cache/torchinductor/agent-http")
                worker.extend(
                    [
                        "--kv-cache-memory-bytes",
                        str(136 * BLOCK_BYTES),
                        "--max-num-batched-tokens",
                        "8192",
                    ]
                )
                svc.add("frontend", front, fe)
                svc.add("worker", worker, we)

                def guard():
                    check_startup_memory([args.gpu], 0.5, gpu_table())

                wait_ready(svc, cfg["clusters"]["b"]["port"], MODEL, 900, guard=guard)
                print("AGENT_READY", flush=True)
                end = time.monotonic() + args.lifetime
                while time.monotonic() < end and not (svc.run / "STOP").exists():
                    svc.check()
                    if select.select([sys.stdin], [], [], 1)[0]:
                        if sys.stdin.readline().strip() in ("stop", ""):
                            break
        finally:
            if events.exists():
                for line in events.read_text().splitlines():
                    print("AGENT_EVENT " + line)
                sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / ".cache/pressure-Qwen3-8B")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--backend", choices=("native", "fused", "int8", "gpu"), default="native")
    parser.add_argument("--lifetime", type=int, default=1800)
    os.umask(0o077)
    serve(parser.parse_args())
