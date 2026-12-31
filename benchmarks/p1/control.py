"""Foreground SSH experiment controller. Existing services are never stopped.
Data-plane traffic runs on the GPU hosts except in joint gateway experiments.
"""

import argparse
import contextlib
import json
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

from benchmarks.dual import discovery, remote

from .load import LEVELS, PROFILES
from .node import MODES, settings


def log(*args):
    print(*args, flush=True)


def require_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
        raise ValueError("Use a single run label")
    return name


def check_ready(nodes, deadline):
    """Probe through the already authenticated controller channels."""
    count = 0
    while time.monotonic() < deadline:
        for node in nodes.values():
            node.send("idle")
        states = [node.wait("P1_IDLE ", 40) for node in nodes.values()]
        count = count + 1 if all(x == "P1_IDLE yes" for x in states) else 0
        if count >= 2:
            return
        time.sleep(3 if count else 15)
    raise TimeoutError("Nodes busy. No existing service was modified.")


class Node:
    def __init__(self, cfg, role, arm, purpose, run, url, port):
        node = cfg[role]
        params = [
            "benchmarks.p1.node",
            "--defer",
            "--arm",
            arm,
            "--role",
            role,
            "--gpus",
            "0,1,2,3" if role == "tp" else str(node.get("gpu", 0)),
            "--purpose",
            purpose,
            "--namespace",
            "di-pd",
            "--out",
            node["output"] + "/" + require_name(run),
        ]
        if role != "tp":
            params += ["--device", node["device"], "--host", node["ip"], "--etcd", url]
        if role == "decode" and node.get("trace_reads", False):
            params.append("--trace-reads")
        if role != "tp" and node.get("ucx_split_batch_size") is not None:
            params += ["--ucx-split-batch-size", str(node["ucx_split_batch_size"])]
        if node.get("verify_kv", False):
            params.append("--verify-kv")
        if node.get("guard_gpus", False):
            gpu_list = params[params.index("--gpus") + 1]
            params = [
                "benchmarks.ops.guard",
                "--gpus",
                gpu_list,
                "--timeout",
                "5100",
                ".venv-engine/bin/python",
                "-Bu",
                "-m",
                *params,
            ]
        line = remote(
            node,
            params,
            node.get("ssh_config", cfg.get("ssh_config")),
            None if role == "tp" else port,
        )
        line[-1] = "echo P1_CONNECTED && " + line[-1].replace("1650s", "5400s")
        if purpose in ("joint", "confirm") and role in ("tp", "decode"):
            cluster = settings(purpose)["clusters"]["a" if role == "tp" else "pd"]
            forwards = ["-C"]
            for local, dist in (("local_port", "port"), ("metrics_port", "metrics_port")):
                forwards += ["-L", f"127.0.0.1:{cluster[local]}:127.0.0.1:{cluster[dist]}"]
            line[-2:-2] = forwards
        self.role = role
        self.events = queue.Queue()
        # Retry only a failed SSH handshake, before the remote command is accepted.
        for attempt in range(12):
            self.proc = subprocess.Popen(
                line, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
            )
            first = self.proc.stdout.readline().strip()
            if first:
                if first != "P1_CONNECTED":
                    self.events.put(first)
                break
            if self.proc.wait(timeout=15) != 255 or attempt == 11:
                raise RuntimeError("SSH connection to " + role + " failed before startup")
            time.sleep(min(2 + attempt, 10))
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.proc.stdout:
            if line.startswith("P1_"):
                log(self.role, line.strip())
            self.events.put(line.strip())
        self.events.put(None)

    def wait(self, tag, timeout):
        deadline = time.monotonic() + timeout
        while True:
            line = self.events.get(timeout=max(0, deadline - time.monotonic()))
            if line is None:
                raise RuntimeError(
                    f"{self.role} closed before {tag} ({self.proc.wait(timeout=25)})"
                )
            if line.startswith(tag):
                return line

    def send(self, task, **data):
        self.proc.stdin.write(json.dumps(dict(task=task, **data)) + "\n")
        self.proc.stdin.flush()

    def call(self, task, **data):
        self.send(task, **data)
        self.wait("P1_DONE " + task, 4800)

    def close(self, complete):
        try:
            if self.proc.poll() is None:
                self.send("finish" if complete else "abort")
                self.proc.stdin.close()
                if complete:
                    self.wait("P1_VERIFIED", 160)
        except BrokenPipeError:
            if complete:
                raise
        finally:
            try:
                self.proc.wait(timeout=160)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=15)
        if complete and self.proc.returncode:
            raise RuntimeError(f"Failed to cleanly drain {self.role}")


@contextlib.contextmanager
def servers(cfg, args, purpose, run, arm, tp=None):
    require_name(run)
    roles = ["prefill", "decode"] + (["tp"] if tp else [])
    if cfg["prefill"]["ip"] == cfg["decode"]["ip"]:
        raise ValueError("Need two physical hosts")
    log("WAIT_IDLE", run, *roles)
    nodes = {}
    with (
        discovery(str(args.etcd_bin.resolve()), args.port) as url,
        contextlib.ExitStack() as cleanup,
    ):
        success = False

        def stop(node):
            node.close(success)

        def start(role):
            node = Node(cfg, role, tp if role == "tp" else arm, purpose, run, url, args.port)
            nodes[role] = node
            cleanup.callback(stop, node)

        for role in reversed(roles):
            start(role)
        check_ready(nodes, time.monotonic() + args.idle_wait)
        nodes["prefill"].send("launch")
        if tp:
            nodes["tp"].send("launch")
        nodes["prefill"].wait("P1_READY", 630)
        nodes["decode"].send("launch")
        for role in ["decode"] + (["tp"] if tp else []):
            nodes[role].wait("P1_READY", 630)
        yield nodes
        # Flush asynchronous engine statistics before reading the final counters.
        time.sleep(7)
        for n in nodes.values():
            n.call("snapshot", label="drained")
        success = True
    log("VERIFIED", run)


def base_options(p):
    p.add_argument("--hosts", type=Path, required=True)
    p.add_argument("--etcd-bin", type=Path, required=True)
    p.add_argument("--port", type=int, default=23981)
    p.add_argument("--idle-wait", type=int, default=2400)
    p.add_argument("--run", required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_options(parser)
    parser.add_argument("--purpose", choices=["gsm", "boundary"], required=True)
    parser.add_argument("--arms", default="native,fused,int8-bulk")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--rounds", default="1")
    parser.add_argument("--suite", choices=["scout", "sweep"], default="sweep")
    parser.add_argument("--rates", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.hosts.read_text())
    arms = args.arms.split(",")
    if set(arms) - set(MODES) or not 1 <= args.count <= 128:
        parser.error("Bad arm/count")
    rounds = list(map(int, args.rounds.split(",")))
    if args.purpose == "gsm" and (rounds != [1] or "dp2" in arms):
        parser.error("GSM8K takes one pass per PD backend")
    if len(arms) != len(set(arms)) or len(set(rounds)) != len(rounds) or min(rounds) < 1:
        parser.error("Expected unique backends and positive distinct repetitions")
    rates = json.loads(args.rates.read_text()) if args.rates else None
    if args.purpose == "boundary":
        if args.suite == "scout":
            if rates is not None or arms != ["dp2"] or rounds != [1]:
                parser.error("Use --arms dp2 --rounds 1 and no rates in the scout")
        elif (
            not rates
            or set(rates) != set(PROFILES)
            or any(
                len(v) != len(LEVELS) or sorted(set(v)) != v or not 0 < min(v) <= max(v) <= 1000
                for v in rates.values()
            )
        ):
            parser.error("--rates must supply three distinct increasing rates for each profile")
    for rnd in rounds:
        order = arms if rnd % 2 else arms[::-1]
        for arm in order:
            run = f"{args.run}-{arm}-{rnd}"
            with servers(cfg, args, args.purpose, run, arm) as nodes:
                for n in nodes.values():
                    n.call("snapshot", label="registered")
                if args.purpose == "gsm":
                    nodes["decode"].call("gsm", count=args.count)
                else:
                    nodes["decode"].call("boundary", suite=args.suite, rnd=rnd, rates=rates)
    log("COMPLETE", args.purpose)


if __name__ == "__main__":
    main()
