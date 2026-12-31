"""Optional Mac proxy for the same isolated DP replay. SSH forwards three local ports."""

import argparse
import contextlib
import json
import os
import secrets
import select
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from importlib.metadata import version
from pathlib import Path

from agent_kv.cluster import ClusterKV
from agent_kv.cluster.launch import arguments, deployment, profile, serving_profile
from benchmarks.pressure.serve import check_tokenizer
from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.config import LOOPBACK, ROOT
from infer.gateway import proxy_command, tunnel_command

from .experiment import capture, runtime
from .trial import padding


def server():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    arguments(p)
    args = p.parse_args()
    token = sys.stdin.readline().strip()
    with tempfile.TemporaryDirectory(prefix="di-agent-run-", dir="/tmp") as tmp:
        events = Path(tmp) / "events.jsonl"
        try:
            with deployment(args, token, audit=events) as (_, _, svc):
                print(
                    "DI_META "
                    + json.dumps(dict(**runtime(args), settings=serving_profile(args))),
                    flush=True,
                )
                end = time.monotonic() + 7200
                while time.monotonic() < end:
                    svc.check()
                    if select.select([sys.stdin], [], [], 1)[
                        0
                    ] and sys.stdin.readline().strip() in ("stop", ""):
                        break
        finally:
            if events.exists():
                with events.open() as stream:
                    for line in stream:
                        print("DI_EVENT " + line, end="")
                sys.stdout.flush()


def command(args, node):
    node = dict(node, ssh_host=args.host, ssh_config=args.ssh_config)
    cmd = tunnel_command(args.name, node, metrics=True)
    cmd.remove("-N")
    cmds = [
        ".venv-engine/bin/python",
        "-B",
        "-u",
        "-m",
        __spec__.name,
        "--qwen8b",
        "--gpus",
        ",".join(map(str, args.gpus)),
    ]
    for key in (
        "name",
        "gpu_blocks",
        "pool_slots",
        "fraction",
        "cpu_bytes",
        "control_port",
        "timeout",
    ):
        cmds.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    if args.lease_fetch:
        cmds.append("--lease-fetch")
    if args.opportunistic_query:
        cmds.append("--opportunistic-query")
    cmd[-1:-1] = ["-L", f"{LOOPBACK}:{args.control_port}:{LOOPBACK}:{args.control_port}"]
    cmd.append("cd " + shlex.quote(args.remote_dir) + " && exec " + shlex.join(cmds))
    return cmd


@contextlib.contextmanager
def connect(args, node, token):
    ready = threading.Event()
    meta = {}
    proc = subprocess.Popen(
        command(args, node), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )

    def pump():
        try:
            with (args.out / "events.jsonl").open("x") as out:
                for line in proc.stdout:
                    if line.startswith("DI_EVENT "):
                        out.write(line.removeprefix("DI_EVENT "))
                    elif line.startswith("DI_META "):
                        meta.update(json.loads(line.removeprefix("DI_META ")))
                        ready.set()
                    else:
                        print(line, end="", flush=True)
        finally:
            ready.set()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        proc.stdin.write(token + "\n")
        proc.stdin.flush()
        if not ready.wait(args.timeout + 75) or not meta or proc.poll() is not None:
            raise RuntimeError("Remote cluster failed to become ready")
        if meta.pop("settings", None) != serving_profile(args):
            raise RuntimeError("Remote serving settings differ from benchmark parameters")
        yield meta
    finally:
        with contextlib.suppress(OSError):
            proc.stdin.write("stop\n")
            proc.stdin.close()
        try:
            code = proc.wait(100)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(10)
            raise
        reader.join(10)
        proc.stdout.close()
        if code and sys.exc_info()[0] is None:
            raise RuntimeError(f"Remote supervisor exited with {code}")


def through_proxy(args, cases, *, replay=capture):
    cfg = profile(args)
    node = cfg["clusters"][args.name]
    tok = Path(
        os.environ.get("DI_TOKENIZER_FILE", ROOT / ".cache/tokenizers/qwen3-0.6b/tokenizer.json")
    )
    check_tokenizer(tok)
    pads = padding(tok)
    check_ports(
        [node["local_port"], node["metrics_port"], args.control_port, cfg["gateway"]["port"]]
    )
    key = "sk-" + secrets.token_hex(32)
    token = secrets.token_hex(32)
    gateway = dict(
        port=cfg["gateway"]["port"],
        model=cfg["model"]["alias"],
        token=key,
        deployment=f"cluster-{args.name}",
    )
    with Services("dp-agent-gateway") as svc:
        cmd, env = proxy_command(cfg, [args.name], svc.run, key, checks=False)
        for name in ("DI_AGENT_BRIDGE_KEY", "DI_AGENT_CONTROL_TOKEN"):
            env.pop(name, None)
        svc.add("litellm", cmd, env)
        wait_ready(svc, gateway["port"], gateway["model"], 150, token=key)
        with connect(args, node, token) as meta:
            api = ClusterKV(args.control_port, token)
            meta["versions"]["litellm"] = version("litellm")
            node["port"] = node["local_port"]
            replay(args, cfg, api, svc, cases, gateway=gateway, meta=meta, pads=pads)


if __name__ == "__main__":
    server()
