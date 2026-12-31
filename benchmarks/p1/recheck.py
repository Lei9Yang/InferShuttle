"""A length-sensitive repeat of only the reference six-GPU generation point.

Reuse each policy's prefix IDs, its scheduled arrivals and the same NCCL/native
configuration. This standalone process sets a lower output limit for its client.
"""

import argparse
from pathlib import Path

from . import load
from .control import base_options, log, require_name, servers
from .control_results import compare
from .controls import REPLAY_OUTPUT
from .joint import PAIRS, test
from .node import settings
from .serving import gain, gateway, policy_rollup
from .stats import RAW, aggregate, blocks, read, require


def point(plan):
    require(
        plan and plan[0]["profile"] == "generation",
        "Expected generation at index 0 for identical request IDs",
    )
    require(0 < plan[0]["rate"] <= 1000, "invalid arrival rate")
    return plan[:1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base_options(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--confirm", type=Path, required=True)
    p.add_argument("--rounds", default="4,5,6")
    args = p.parse_args()
    args.count = 96
    rounds = list(map(int, args.rounds.split(",")))
    if set(rounds) - {4, 5, 6} or len(rounds) != len(set(rounds)):
        p.error("Expected distinct confirmation rounds 4, 5 or 6")
    cases = point(read(args.confirm))
    hosts = read(args.hosts)
    cfg = settings("confirm")
    default = load.SHAPES
    try:
        load.SHAPES = {**default, "generation": (128, REPLAY_OUTPUT)}
        for rnd in rounds:
            run = require_name(f"{args.run}-ref-{rnd}")
            folder = args.out / run
            folder.mkdir(parents=True)
            with servers(hosts, args, "confirm", run, *PAIRS["ref"]) as nodes:
                test(args, cfg, nodes, folder, "ref", rnd, cases, list(load.STRATEGIES))
            (folder / "complete.json").write_text('{"verified": true}\n')
    finally:
        load.SHAPES = default
    log("COMPLETE", "recheck")


def tables(raw=RAW):
    plan = point(read(raw.parent / "confirmation.json"))
    sub = raw / "recheck"
    source = {}
    for f in sorted((raw / "gateway").glob("*/complete.json")):
        cfg = read(f.parent / "config.json")
        if cfg["pair"] == "ref" and cfg["arrival"] == "open":
            require(cfg["cases"][:1] == plan, "original recheck point mismatch")
            source[cfg["round"]] = f.parent
    require(set(source) == {4, 5, 6}, "incomplete original reference")
    runs, proofs, paired, route, targets, gpus = [], [], [], [], [], []
    seen = set()
    for f in sorted((sub / "gateway").glob("*/complete.json")):
        folder = f.parent
        cfg = read(folder / "config.json")
        rnd = cfg["round"]
        require(
            cfg["cases"] == plan
            and cfg["pair"] == "ref"
            and cfg["strategies"] == list(load.STRATEGIES)
            and rnd in source
            and rnd not in seen,
            "unexpected capped run",
        )
        seen.add(rnd)
        group, decisions, mon, proof = gateway(sub, folder, targets, capped=True)
        require(
            len(group) == 3 and all(x["n"] == 96 for x in group), "length recheck window count"
        )
        runs.extend(group)
        proofs.append(proof)
        route.extend(decisions)
        gpus.extend(mon)
        for row in group:
            strategy = row["strategy"]
            src = next(
                (h, b) for h, b in blocks(source[rnd] / strategy) if h["profile"] == "generation"
            )
            [(h, b)] = list(blocks(folder / strategy))
            pair = compare(src, h, b, row)
            require(pair["changed_caps"] == 96, "incorrect recheck cap count")
            paired.append(
                dict(
                    run=folder.name, source=source[rnd].name, round=rnd, strategy=strategy, **pair
                )
            )
    require(seen == {4, 5, 6} and len(paired) == 9, "incomplete length recheck")
    for role in ("tp", "prefill", "decode"):
        names = {x.name for x in (sub / "services" / role).iterdir() if x.is_dir()}
        require(names == {r["run"] for r in proofs}, "recheck service ledger")
    for k in ("slo", "ok", "generated_tokens"):
        require(sum(r[k] for r in runs) == sum(r[k] for r in targets), "recheck attribution")
    return {
        "recheck-runs": runs,
        "recheck-paired": paired,
        "recheck": aggregate(runs, ("pair", "strategy", "case", "rate")),
        "recheck-policy": gain(runs, ("pair", "case", "rate"), "strategy", "baseline"),
        "recheck-routes": policy_rollup(runs),
        "recheck-decisions": route,
        "recheck-targets": targets,
        "recheck-gpu": gpus,
        "recheck-deployments": proofs,
    }


if __name__ == "__main__":
    main()
