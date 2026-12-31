"""Serve or verify one cluster of Dynamo/vLLM replicas."""

import argparse
import os
import sys
from pathlib import Path

from .launch import arguments, run


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(prog="./di")
    commands = cli.add_subparsers(dest="command", required=True)
    arguments(
        commands.add_parser("agent-cluster", help="DP2-4, KVCR + shared Agent lease controller")
    )
    test = commands.add_parser("agent-cluster-test", help="Replay controlled agent handoffs")
    arguments(test)
    test.add_argument("--out", type=Path, required=True)
    test.add_argument("--host", help="Use LiteLLM here and launch DP2 on this SSH host")
    test.add_argument("--ssh-config")
    test.add_argument("--remote-dir", default="distributed-infer")
    test.add_argument("--rounds", type=int, default=1)
    test.add_argument(
        "--cases",
        default="switch,pressure,bounce",
        help="Comma-separated switch,pressure,bounce,rollback,auto,expire,cancel,isolate,local",
    )
    test.add_argument("--distractors", type=int, default=3)
    test.add_argument("--settle", type=float, default=1.0)
    test.set_defaults(qwen8b=True, gpu_blocks=136)
    args = cli.parse_args()
    if args.command == "agent-cluster" or args.plan:
        return run(args)
    from benchmarks.cluster_kv.experiment import main as replay

    return replay(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
