"""TP4 run matrix with separate process lifetimes for every repetition."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ARMS = (
    "eager-default",
    "eager-nccl",
    "eager-push",
    "eager-hierarchical",
    "graph-default",
    "graph-nccl",
    "graph-flashinfer",
    "graph-push",
    "graph-hierarchical",
)


def matrix(modes, rounds):
    for rep in rounds:
        order = list(modes)
        if rep % 2 == 0:
            order.reverse()
        if rep == 3:
            mid = len(order) // 2
            order = order[mid:] + order[:mid]
        for mode in order:
            yield rep, mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--rounds", default="1,2,3")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--clients", default="1,4,8")
    p.add_argument("--lengths", default="128,1024")
    p.add_argument("--minimum", type=int, default=36)
    p.add_argument("--waves", type=int, default=9)
    p.add_argument("--limit", type=int, default=64)
    args = p.parse_args()
    modes = args.arms.split(",")
    rounds = list(map(int, args.rounds.split(",")))
    supported = set(ARMS) | {
        "graph-push-auto",
        "graph-push-grid",
        "eager-push-auto",
        "eager-push-grid",
    }
    if set(modes) - supported or len(modes) != len(set(modes)) or len(rounds) != len(set(rounds)):
        p.error("Specify distinct supported arms and repetitions")
    args.out.mkdir(parents=True, exist_ok=True)
    for rep, arm in matrix(modes, rounds):
        out = args.out / f"{arm}-{rep}"
        if out.exists():
            raise FileExistsError(f"Choose an unused run directory: {out}")
        print("START", arm, rep, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "benchmarks.service",
                "--role",
                "tp",
                "--arm",
                arm,
                "--round",
                str(rep),
                "--gpus",
                args.gpus,
                "--out",
                str(out),
                "--minimum",
                str(args.minimum),
                "--waves",
                str(args.waves),
                "--limit",
                str(args.limit),
                "--clients",
                args.clients,
                "--lengths",
                args.lengths,
            ],
            check=True,
        )
        time.sleep(3)


if __name__ == "__main__":
    main()
