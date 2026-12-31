"""Pull the allowlisted, completed P0 records over SSH. Never fetch logs or private configs."""

import argparse
import base64
import gzip
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from .dual import ssh_prefix
from .summary import ARMS, PD, REPS

# This short program runs with the remote's standard Python interpreter.
EXPORT = """
import base64,gzip,hashlib,json,sys
from pathlib import Path
selection=json.load(sys.stdin)
base=Path(selection["root"]).resolve(strict=True)
out={}
for key in selection["paths"]:
    path=(base/key).resolve()
    if base not in path.parents or path.suffix not in (".json",".jsonl"):
        raise ValueError("Invalid path")
    if path.name=="startup.jsonl" and not path.exists():
        continue
    if not path.is_file() or path.stat().st_size > 32*1024**2:
        raise ValueError("Incomplete or oversized measurement "+key)
    data=path.read_bytes()
    out[key]=[hashlib.sha256(data).hexdigest(),base64.b64encode(data).decode("ascii")]
sys.stdout.buffer.write(gzip.compress(json.dumps(out,separators=(",",":")).encode(),compresslevel=2))
"""


def selected(role, node, jobs, extras):
    paths = {}
    if extras:
        paths[f"hardware/{role}.json"] = f"hardware/{role}.json"
        micro = {"tp": ["tp_auto", "tp_phb", "decode"], "prefill": ["kv"], "decode": ["peer"]}[
            role
        ]
        for trial in micro:
            for key in ("meta.json", "ranks.jsonl" if role == "tp" else "samples.jsonl"):
                paths[f"{trial}/{key}"] = f"micro/{trial}/{key}"
    folder = "tp" if role == "tp" else "pd/" + role
    default = "tp" if role == "tp" else "pd"
    for job in jobs:
        name, rep = job.rsplit("-", 1)
        if name not in (*ARMS, *PD) or rep not in tuple(map(str, REPS)):
            raise ValueError("Unknown arm or repetition " + job)
        if (role == "tp") != (name in ARMS):
            continue
        run = node.get("overrides", {}).get(job, node.get("run", default))
        if not run or run == ".." or Path(run).name != run:
            raise ValueError("Invalid experiment directory")
        keys = ["config.json", "evidence.json", "metrics.json"]
        if role != "prefill":
            keys.extend(["blocks.jsonl", "requests.jsonl", "warmup.jsonl", "startup.jsonl"])
        for key in keys:
            paths[f"{run}/{job}/{key}"] = f"{folder}/{job}/{key}"
    return paths


def retrieve(role, cfg, jobs, extras, root, verify):
    node = cfg[role]
    paths = selected(role, node, jobs, extras)
    if not paths:
        return
    config = node.get("ssh_config", cfg.get("ssh_config"))
    cmd = ssh_prefix(config, node["host"]) + [shlex.join(["python3", "-B", "-c", EXPORT])]
    request = json.dumps(dict(root=node["output"], paths=sorted(paths))).encode()
    result = subprocess.run(cmd, check=False, input=request, stdout=subprocess.PIPE, timeout=240)
    if result.returncode:
        raise RuntimeError(
            f"Export failed on {role}. Check SSH and confirm that the complete arm has finished."
        )
    data = json.loads(gzip.decompress(result.stdout))
    expected = {s for s in paths if not s.endswith("/startup.jsonl")}
    if not expected <= data.keys() <= paths.keys():
        raise ValueError("Unexpected set of results")
    records = {}
    for source, (digest, encoded) in data.items():
        blob = base64.b64decode(encoded, validate=True)
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Checksum mismatch in " + source)
        dest = (root / paths[source]).resolve()
        if root not in dest.parents:
            raise ValueError("Invalid output path")
        if verify or dest.exists():
            if dest.read_bytes() != blob:
                raise FileExistsError(
                    "Local result differs; use a new directory for " + str(dest)
                )
        else:
            records[dest] = blob
    for dest, blob in records.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(blob)
    print(f"{role} · {len(data)} files verified · {len(records)} new", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", required=True, type=Path)
    p.add_argument(
        "--root", type=Path, required=True, help="A new report root; records go under raw/"
    )
    p.add_argument(
        "--verify", action="store_true", help="Compare remote files to a local capture"
    )
    p.add_argument("--roles", default="tp,prefill,decode")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--jobs", help="Only collect completed deployment IDs, comma separated")
    subset.add_argument(
        "--micro", action="store_true", help="Only collect hardware and microbenchmarks"
    )
    args = p.parse_args()
    cfg = json.loads(args.hosts.read_text())
    jobs = [] if args.micro else [f"{arm}-{rep}" for arm in (*ARMS, *PD) for rep in REPS]
    if args.jobs:
        jobs = args.jobs.split(",")
    for role in args.roles.split(","):
        if role not in ("tp", "prefill", "decode"):
            p.error("Unknown role")
        retrieve(role, cfg, jobs, not args.jobs, (args.root / "raw").resolve(), args.verify)


if __name__ == "__main__":
    main()
