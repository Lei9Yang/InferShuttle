"""Guarded subset of the P1 matched 1P1D replay, with the original offered rates."""

import argparse
import json

from benchmarks.p1.control import base_options, log, servers
from benchmarks.p1.stats import ROOT
from infer.operators.pipeline import ADAPTIVE, split_threshold

ARMS = ("fused", "pipeline", *ADAPTIVE)
MAIN = ("adaptive", "fused", "pipeline", "adaptive-window")
PROFILES = ("chat", "qa", "rag", "document")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base_options(p)
    p.add_argument("--rounds", default="1,2,3")
    p.add_argument("--arms", default=",".join(MAIN))
    p.add_argument(
        "--profiles",
        default=",".join(PROFILES),
        help="Comma-separated chat, qa, rag, document, or the P1 mixed workload",
    )
    p.add_argument(
        "--trace-reads",
        action="store_true",
        help="Time WAIT and polling in separate unscored service runs",
    )
    p.add_argument(
        "--verify-kv",
        action="store_true",
        help="Compare each GPU page to host storage before reporting completion. Untimed only.",
    )
    p.add_argument(
        "--levels",
        help="Optional zero-based arrival levels, e.g. 2 for the original high-load case",
    )
    p.add_argument("--ucx-split-batch-size", type=split_threshold)
    args = p.parse_args()
    if args.verify_kv and args.trace_reads:
        p.error("Run byte checks separately from timing instrumentation")
    cfg = json.loads(args.hosts.read_text())
    for role in ("prefill", "decode"):
        cfg[role]["guard_gpus"] = True
        cfg[role]["verify_kv"] = args.verify_kv
        cfg[role]["ucx_split_batch_size"] = args.ucx_split_batch_size
    if args.trace_reads:
        cfg["decode"]["trace_reads"] = True
    rates = json.loads((ROOT / "plan.json").read_text())
    arms = args.arms.split(",")
    rounds = list(map(int, args.rounds.split(",")))
    profiles = args.profiles.split(",")
    if (
        set(arms) - set(ARMS)
        or set(profiles) - {*PROFILES, "mixed"}
        or not 1 <= min(rounds) <= max(rounds) <= 99
        or any(len(x) != len(set(x)) for x in (arms, profiles, rounds))
    ):
        p.error("Specify distinct valid arms, profiles and rounds")
    extra = {}
    if args.levels:
        levels = list(map(int, args.levels.split(",")))
        if (
            len(levels) != len(set(levels))
            or min(levels) < 0
            or max(levels) >= min(len(rates[k]) for k in profiles)
        ):
            p.error("Invalid arrival level")
        extra["levels"] = levels
    for rnd in rounds:
        order = arms if rnd % 2 else arms[::-1]
        if rnd % 3 == 0:
            order = order[2:] + order[:2]
        for arm in order:
            run = f"{args.run}-{arm}-{rnd}"
            with servers(cfg, args, "boundary", run, arm) as nodes:
                for n in nodes.values():
                    n.call("snapshot", label="registered")
                nodes["decode"].call(
                    "boundary", suite="sweep", rnd=rnd, rates=rates, profiles=profiles, **extra
                )
    log("COMPLETE", args.run)


if __name__ == "__main__":
    main()
