"""Retrieve only named P1 JSON/JSONL measurements and compare SHA-256 digests."""

import argparse
import base64
import gzip
import hashlib
import json
import shlex
import subprocess
import time
from pathlib import Path

from benchmarks.dual import ssh_prefix
from benchmarks.fetch import EXPORT

from .control import require_name
from .stats import RAW, read, require

BASIC = ("config.json", "metrics.json", "snapshots.jsonl", "evidence.json")
LOAD = ("warmup.jsonl", "requests.jsonl", "blocks.jsonl")
AUX = {
    "tp": [
        *("profileTP/" + n + ".jsonl" for n in ("graph", "range", "grid8")),
        *(d + "/" + k for d in ("dec_r2", "dec_r3") for k in ("meta.json", "ranks.jsonl")),
        *(
            d + "/" + k
            for d in ("grid", "grid_r2", "grid_r3", "accuracy/tp")
            for k in ("meta.json", *(f"rank{x}.jsonl" for x in range(4)))
        ),
    ],
    "prefill": [],
    "decode": [
        "profile/kv-ncu.jsonl",
        "profile/kv-network.jsonl",
        "profile/kv-stage.jsonl",
        "peerfinal/meta.json",
        "peerfinal/samples.jsonl",
        "accuracy/kv.jsonl",
        "accuracy/quality/meta.json",
        "accuracy/quality/pairs.jsonl",
    ],
}


def files(role, task, runs):
    if task == "profiles":
        return {k: k for k in AUX[role]}
    if role == "tp" and task != "gateway":
        return {}
    names = list(BASIC)
    if task != "gsm":
        names.append("samples.jsonl")
    if role == "decode" and task == "gsm":
        names += ["calibration.json", "gsm.jsonl"]
    if role == "decode" and task == "boundary":
        names += LOAD
    return {
        f"{require_name(run)}/{k}": f"services/{role}/{run}/{k}" for run in runs for k in names
    }


def retrieve(cfg, root, role, paths, verify=False):
    if not paths:
        return
    node = cfg[role]
    cmd = ssh_prefix(node.get("ssh_config", cfg.get("ssh_config")), node["host"]) + [
        shlex.join(["python3", "-B", "-c", EXPORT])
    ]
    src = json.dumps(dict(root=node["output"], paths=sorted(paths))).encode()
    for _ in range(4):
        result = subprocess.run(cmd, input=src, capture_output=True, timeout=240)
        if result.returncode != 255:
            break
        time.sleep(2)
    require(result.returncode == 0, ("export failed", role, result.returncode))
    content = json.loads(gzip.decompress(result.stdout))
    require(content.keys() == paths.keys(), "incomplete file list")
    for key, (digest, data) in content.items():
        blob = base64.b64decode(data, validate=True)
        require(hashlib.sha256(blob).hexdigest() == digest, "transfer integrity " + key)
        dst = (root / paths[key]).resolve()
        require(root in dst.parents, "out of scope")
        if verify or dst.exists():
            require(dst.read_bytes() == blob, "file differs " + str(dst))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as f:
                f.write(blob)
    print("MATCH", role, len(content), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", type=Path, required=True)
    p.add_argument("--root", type=Path, default=RAW)
    p.add_argument("--verify", action="store_true")
    p.add_argument("task", choices=("profiles", "gateway", "gsm", "boundary"))
    p.add_argument("runs", nargs="*")
    args = p.parse_args()
    if (args.task == "profiles") == bool(args.runs):
        p.error("Supply one or more completed deployment names for service results only")
    cfg = read(args.hosts)
    root = args.root.resolve()
    for role in ("tp", "prefill", "decode"):
        for i in range(0, max(1, len(args.runs)), 4):
            retrieve(cfg, root, role, files(role, args.task, args.runs[i : i + 4]), args.verify)


if __name__ == "__main__":
    main()
