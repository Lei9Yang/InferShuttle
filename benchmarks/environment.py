"""Capture reproducibility metadata without recording addresses or private paths."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from infer.config import load


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=20).strip()


def matrix(*args):
    rows = []
    for line in smi("topo", *args).splitlines():
        if re.match(r"^GPU\d+\s", line.strip()):
            rows.append(line.split()[1:])
    return [row[: len(rows)] for row in rows]


def snapshot(device):
    cpu = Path("/proc/cpuinfo").read_text()
    model = load()["model"]
    root = Path(model["path"])

    def checksum(file):
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    fields = "name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max"
    gpus = smi("--query-gpu=" + fields, "--format=csv,noheader,nounits")
    data = dict(
        collected_utc=datetime.now(UTC).isoformat(),
        os=platform.system(),
        python=platform.python_version(),
        arch=platform.machine(),
        cpu=re.search(r"model name\s*:\s*([^\n]+)", cpu).group(1).strip(),
        gpus=[
            dict(zip(fields.split(","), row.split(", "), strict=True))
            for row in gpus.splitlines()
        ],
        versions={
            p: version(p)
            for p in [
                "torch",
                "vllm",
                "ai-dynamo",
                "nixl",
                "flashinfer-python",
                "nvidia-nccl-cu13",
            ]
        },
        model=model["name"],
        model_sha256={
            p.name: checksum(p)
            for p in sorted(root.iterdir())
            if p.name in {"tokenizer.json", "config.json"} or p.suffix == ".safetensors"
        },
    )
    if len(data["gpus"]) == 4:
        data.update(
            topology=matrix("-m"), peer_read=matrix("-p2p", "r"), peer_write=matrix("-p2p", "w")
        )
    if device:
        data["device"] = device
        for item in ("speed", "mtu"):
            try:
                data[item] = int((Path("/sys/class/net") / device / item).read_text())
            except (OSError, ValueError):
                data[item] = None
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.device and not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.:-]*", args.device):
        p.error("Supply a network interface name")
    data = snapshot(args.device)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print("Wrote", args.out.name, "with", len(data["gpus"]), "GPU records", file=sys.stderr)


if __name__ == "__main__":
    main()
