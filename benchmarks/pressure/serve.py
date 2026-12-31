"""Two host Qwen3 stress profile. Run on each GPU host with a distinct name."""

import argparse
import hashlib
import os
import tempfile
import time
import tomllib
from pathlib import Path

from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.config import ROOT, parse_gpus
from infer.engine import check_cluster, check_startup_memory, cluster_plan, gpu_table

TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
MODEL = "Qwen/Qwen3-8B"
BLOCK_BYTES = 36 * 2 * 8 * 128 * 2 * 64


def profile():
    cfg = tomllib.loads((ROOT / "configs/lab.toml").read_text())
    cfg["model"].update(
        name=MODEL,
        alias="qwen3-8b",
        max_model_len=8384,
        gpu_memory_utilization=0.50,
        max_num_seqs=8,
        block_size=64,
    )
    for target in ("a", "b"):
        for port in ("port", "local_port", "metrics_port", "kvcr_port"):
            cfg["clusters"][target][port] += 12000
    for name in ("port", "comparison_port", "token_port"):
        cfg["gateway"][name] += 12000
    return cfg


def check_tokenizer(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Expected the Qwen3-8B tokenizer from the experiment")


def serve(args):
    cfg = profile()
    key = args.name
    gpus = parse_gpus(args.gpus)
    if len(gpus) != cfg["clusters"][key]["weight"] or args.blocks < 132:
        raise ValueError("Use DP2 on a, DP1 on b, and at least 132 blocks per replica")
    path = args.model.resolve()
    check_tokenizer(path / "tokenizer.json")
    cfg["model"]["path"] = str(path)
    kvcr = key == "a"
    check_ports(check_cluster(cfg, key, gpus, kvcr))

    def guard():
        check_startup_memory(gpus, cfg["model"]["gpu_memory_utilization"], gpu_table())

    with (
        tempfile.TemporaryDirectory(prefix="di-pr-", dir="/tmp") as tmp,
        Services("pressure-" + key, grace_period=15) as group,
    ):
        front, (worker, env) = cluster_plan(cfg, key, gpus, kvcr, Path(tmp))
        worker.extend(
            [
                "--kv-cache-memory-bytes",
                str(args.blocks * BLOCK_BYTES),
                "--max-num-batched-tokens",
                "8192",
            ]
        )
        # Separate compilation caches across the two physical nodes sharing NFS.
        for field in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            env[field] = str(Path(env[field]) / ("pressure-" + key))
        group.add("frontend", *front)
        group.add("worker", worker, env)
        port = cfg["clusters"][key]["port"]
        wait_ready(group, port, MODEL, 900, guard=guard)
        guard()
        print(
            f"READY {key} {MODEL} DP{len(gpus)} KV={args.blocks} blocks, {group.run.name}",
            flush=True,
        )
        end = time.monotonic() + args.lifetime
        while time.monotonic() < end and not (group.run / "STOP").exists():
            group.check()
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=("a", "b"))
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--model", type=Path, default=ROOT / ".cache/pressure-Qwen3-8B")
    parser.add_argument("--blocks", type=int, default=136)
    parser.add_argument("--lifetime", type=int, default=10800)
    os.umask(0o077)
    serve(parser.parse_args())
