"""Run two independent GPU hosts. The controller only brokers private discovery."""

import argparse
import contextlib
import json
import os
import queue
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from .tp import matrix


def ssh_prefix(cfg, host, reverse=None):
    if host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("Use an SSH alias or user@address")
    cmd = [
        "ssh",
        "-T",
        "-S",
        "none",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=16",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=6",
    ]
    if cfg:
        cmd += ["-F", os.path.expanduser(cfg)]
    if reverse:
        cmd += ["-R", f"127.0.0.1:{reverse}:127.0.0.1:{reverse}"]
    return [*cmd, host]


def remote(node, argv, ssh_config, port=None):
    # project, optional model and artifact directory are paths on that SSH host.
    root = shlex.quote(node["project"])
    env = [
        "PYTHONDONTWRITEBYTECODE=1",
        "VLLM_NO_USAGE_STATS=1",
        "DO_NOT_TRACK=1",
        "OMP_NUM_THREADS=1",
    ]
    if node.get("model"):
        env += ["DI_MODEL_PATH=" + node["model"], "HF_HUB_OFFLINE=1"]
    if node.get("scratch"):
        env += ["HOME=" + node["scratch"], "XDG_CACHE_HOME=" + node["scratch"]]
    command = shlex.join(
        [
            "env",
            *env,
            "timeout",
            "-k",
            "70s",
            "1650s",
            ".venv-engine/bin/python",
            "-u",
            "-B",
            "-m",
            *argv,
        ]
    )
    return [
        *ssh_prefix(ssh_config, node["host"], port),
        "umask 077; cd " + root + " && " + command,
    ]


@contextlib.contextmanager
def discovery(binary, port):
    url = f"http://127.0.0.1:{port}"
    peer = f"http://127.0.0.1:{port + 1}"
    with tempfile.TemporaryDirectory(prefix="di-discovery-") as tmp:
        with open(Path(tmp) / "logs", "wb") as logs:
            for testport in (port, port + 1):
                with socket.socket() as check:
                    check.bind(("127.0.0.1", testport))
            proc = subprocess.Popen(
                [
                    binary,
                    "--name",
                    "di",
                    "--data-dir",
                    str(Path(tmp) / "etcd"),
                    "--listen-client-urls",
                    url,
                    "--advertise-client-urls",
                    url,
                    "--listen-peer-urls",
                    peer,
                    "--initial-advertise-peer-urls",
                    peer,
                    "--initial-cluster",
                    "di=" + peer,
                    "--log-level",
                    "warn",
                ],
                stdout=logs,
                stderr=logs,
            )
            try:
                for _ in range(100):
                    if proc.poll() is not None:
                        raise RuntimeError("etcd exited before becoming ready")
                    try:
                        with urllib.request.urlopen(url + "/health", timeout=1) as f:
                            if json.load(f)["health"] in (True, "true"):
                                break
                    except OSError:
                        pass
                    time.sleep(0.15)
                else:
                    raise TimeoutError("etcd readiness")
                yield url
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def reader(proc, q, name):
    for line in proc.stdout:
        line = line.rstrip()
        print(name, line, flush=True)
        if line == "PRODUCER_READY":
            q.put("ready")
    q.put(name + "-eof")


def run(cfg, args, arm, rep, url):
    namespace = "di-" + uuid.uuid4().hex[:14]

    def command(role):
        node = cfg[role]
        out = node["output"] + "/" + args.run + "/" + arm + "-" + str(rep)
        params = [
            "benchmarks.service",
            "--arm",
            arm,
            "--gpus",
            str(node.get("gpu", 0)),
            "--role",
            role,
            "--host",
            node["ip"],
            "--device",
            node["device"],
            "--namespace",
            namespace,
            "--round",
            str(rep),
            "--etcd",
            url,
            "--out",
            out,
            "--clients",
            args.clients,
            "--lengths",
            args.lengths,
            "--limit",
            str(args.limit),
            "--minimum",
            str(args.minimum),
            "--waves",
            str(args.waves),
        ]
        return remote(node, params, cfg.get("ssh_config"), args.port)

    q = queue.Queue()
    producer = subprocess.Popen(
        command("prefill"), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    threading.Thread(target=reader, args=(producer, q, "prefill"), daemon=True).start()
    success = False
    try:
        state = q.get(timeout=610)
        if state != "ready":
            raise RuntimeError(f"P-side startup failed ({producer.wait()})")
        # All timed clients run on the decode host; the Mac never proxies the model traffic.
        subprocess.run(command("decode"), check=True, timeout=1740, stdin=subprocess.DEVNULL)
        success = True
    finally:
        if producer.poll() is None:
            try:
                producer.stdin.write("finish\n" if success else "abort\n")
                producer.stdin.close()
            except BrokenPipeError:
                pass
            try:
                producer.wait(timeout=110)
            except subprocess.TimeoutExpired:
                producer.terminate()
                producer.wait(timeout=12)
        if success and producer.returncode:
            raise RuntimeError(f"P-side failed to release cleanly ({producer.returncode})")
    print("PAIR_OK", arm, rep, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", type=Path, required=True)
    p.add_argument("--etcd-bin", required=True)
    p.add_argument("--port", type=int, default=23971)
    p.add_argument("--run", required=True)
    p.add_argument("--arms", default="native,fused,pipeline,int8-bulk,int8,dp2")
    p.add_argument("--start", help="Start at this <arm>-<round> in a new run directory")
    p.add_argument("--rounds", default="1,2,3")
    p.add_argument("--clients", default="1,4,8")
    p.add_argument("--lengths", default="128,1024")
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--minimum", type=int, default=36)
    p.add_argument("--waves", type=int, default=9)
    args = p.parse_args()
    cfg = json.loads(args.hosts.read_text())
    if cfg["decode"]["ip"] == cfg["prefill"]["ip"]:
        raise ValueError("Configure distinct P and D addresses")
    if not args.run or Path(args.run).name != args.run or args.run == "..":
        p.error("Use one directory name for --run")
    modes = args.arms.split(",")
    if set(modes) - {"native", "fused", "pipeline", "int8-bulk", "int8", "dp2"} or len(
        modes
    ) != len(set(modes)):
        p.error("Unknown or duplicate modes")
    jobs = list(matrix(modes, map(int, args.rounds.split(","))))
    if args.start:
        labels = [f"{mode}-{r}" for r, mode in jobs]
        if args.start not in labels:
            p.error("Unknown --start job")
        jobs = jobs[labels.index(args.start) :]
    with discovery(str(Path(args.etcd_bin).resolve()), args.port) as url:
        for rep, mode in jobs:
            run(cfg, args, mode, rep, url)
            time.sleep(3)


if __name__ == "__main__":
    main()
