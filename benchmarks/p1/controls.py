"""Paired controls for unsaturated first-token latency and unequal output lengths.

The extra client runs alone in a new Python process on the same Decode host.
It reuses the measured HTTP client and leaves the original sweep unchanged.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from . import load
from .node import MODES, settings

ISOLATED = ("chat", "qa", "rag", "document")
REPLAY = ("generation", "mixed")
ORDER = ("dp2", "native", "fused", "pipeline", "int8-bulk", "int8")
SERIAL_OUTPUT = 128
REPLAY_OUTPUT = 384


def design(rnd, rates):
    """Serial measurements and replay IDs are disjoint, warmup IDs are separate."""
    if rnd not in (1, 2, 3):
        raise ValueError("Expected a sweep round")
    single, paired = [], []
    for k in ISOLATED:
        first = 310000000 + rnd * 1000000 + load.PROFILES.index(k) * 10000
        single.append((k, first, None, 12))
    for k in REPLAY:
        for j, rate in enumerate(rates[k]):
            first = 100000000 + rnd * 1000000 + load.PROFILES.index(k) * 10000 + j * 100
            paired.append((k, first, rate, 40))
    rng = random.Random(17981 + rnd)
    rng.shuffle(single)
    rng.shuffle(paired)
    return single + paired


def expected_shapes(profile, count, rnd, rate):
    base = load.workloads(profile, count, rnd)
    if rate is None:
        return [(i, SERIAL_OUTPUT) for i, _ in base]
    return [(i, REPLAY_OUTPUT if o == 1024 else o) for i, o in base]


def driver(folder, rnd, rates):
    cfg = settings("boundary")
    port = cfg["clusters"]["pd"]["port"]
    model = cfg["model"]["name"]
    if not (folder / "config.json").is_file() or any(
        (folder / f).exists() for f in ("warmup.jsonl", "blocks.jsonl", "requests.jsonl")
    ):
        raise RuntimeError("Expected a new, registered service")
    print("CONTROL_CONNECTED", flush=True)
    overhead = load.calibrate(port, model, None, 888000000 + rnd * 1000, 8192, folder)
    # This dedicated, single-job client has its own shape table. Restore it
    # before deriving the next job. Each HTTP thread receives a prepared body.
    default = load.SHAPES
    for i, (k, first, rate, n) in enumerate(design(rnd, rates), 1):
        expected = expected_shapes(k, n, rnd, rate)
        try:
            if rate is None:
                load.SHAPES = {**default, k: (default[k][0], SERIAL_OUTPUT)}
            else:
                load.SHAPES = {**default, "generation": (128, REPLAY_OUTPUT)}
            if load.workloads(k, n, rnd) != expected:
                raise RuntimeError("Unexpected control workload")
            h, _ = load.run_point(
                folder,
                port,
                model,
                k,
                rnd,
                first,
                overhead,
                n,
                clients=1 if rate is None else None,
                rate=rate,
            )
        finally:
            load.SHAPES = default
        print(
            "BLOCK", folder.name, i, k, rate, h["successful"], round(h["seconds"], 3), flush=True
        )
        time.sleep(1)


def client(cfg, run, rnd, rates):
    from benchmarks.dual import remote

    node = cfg["decode"]
    cmd = remote(
        node,
        [
            "benchmarks.p1.controls",
            "client",
            "--out",
            node["output"] + "/" + run,
            "--round",
            str(rnd),
            "--plan",
            json.dumps(rates, separators=(",", ":")),
        ],
        node.get("ssh_config", cfg.get("ssh_config")),
    )
    for k in range(8):
        # Only retry an SSH handshake, never a started measurement.
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            first = proc.stdout.readline().strip()
            if not first:
                if proc.wait(timeout=20) == 255 and k < 7:
                    time.sleep(2 + k)
                    continue
                raise RuntimeError("No measurement client")
            if first != "CONTROL_CONNECTED":
                raise RuntimeError("Invalid client preamble")
            for line in proc.stdout:
                print(line.strip(), flush=True)
            if proc.wait(timeout=30):
                raise RuntimeError("Control client failed")
            return


def main():
    if sys.argv[1:2] == ["client"]:
        p = argparse.ArgumentParser()
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--round", type=int, required=True)
        p.add_argument("--plan", type=json.loads, required=True)
        args = p.parse_args(sys.argv[2:])
        driver(args.out, args.round, args.plan)
        return

    from .control import base_options, log, require_name, servers

    parser = argparse.ArgumentParser(description=__doc__)
    base_options(parser)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--rounds", default="1,2,3")
    parser.add_argument("--arms", default=",".join(ORDER))
    args = parser.parse_args()
    hosts = json.loads(args.hosts.read_text())
    rounds = list(map(int, args.rounds.split(",")))
    arms = args.arms.split(",")
    rates = json.loads(args.rates.read_text())
    if (
        set(rounds) - {1, 2, 3}
        or set(arms) - set(MODES)
        or any(
            len(rates[k]) != 3 or not 0 < rates[k][0] < rates[k][1] < rates[k][2] <= 1000
            for k in REPLAY
        )
    ):
        parser.error("Invalid arms, rounds or plan")
    for rnd in rounds:
        order = arms if rnd % 2 else arms[::-1]
        for arm in order:
            run = require_name(f"{args.run}-{arm}-{rnd}")
            with servers(hosts, args, "boundary", run, arm) as nodes:
                for node in nodes.values():
                    node.call("snapshot", label="registered")
                client(hosts, run, rnd, rates)
    log("COMPLETE", "controls")


if __name__ == "__main__":
    main()
