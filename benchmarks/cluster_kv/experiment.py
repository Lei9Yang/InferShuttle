"""Run serial, isolated DP2 handoffs, save redacted raw measurements and exit."""

import itertools
import json
import math
import secrets
import time
from importlib.metadata import version
from pathlib import Path

from agent_kv.cluster.directory import MODES
from agent_kv.cluster.launch import deployment
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA
from infer.engine import gpu_table

from .measure import Endpoint, diff, reconciled, stable
from .trial import CASES, episode, padding


def schedule(cases, rounds):
    yield "switch", 0, "plain"  # Warm both ranks. Exclude from the measured matrix.
    orders = list(itertools.permutations(MODES))
    for repeat in range(1, rounds + 1):
        for j, case in enumerate(cases):
            for mode in orders[(repeat - 1 + j) % len(orders)]:
                yield case, repeat, mode


def runtime(args):
    gpu_info = gpu_table()
    return dict(
        gpus=[gpu_info[i]["name"] for i in args.gpus],
        versions={pkg: version(pkg) for pkg in ("ai-dynamo", "vllm", "kvcr", "nixl")},
    )


def capture(args, cfg, api, svc, cases, *, gateway=None, meta=None, pads=None):
    if pads is None:
        pads = padding(Path(cfg["model"]["path"]) / "tokenizer.json")
    endpoint = Endpoint(cfg, args.name, gateway=gateway)
    stable(api)
    config = dict(
        model=MODEL,
        tokenizer_sha256=TOKENIZER_SHA,
        gpu_blocks=args.gpu_blocks,
        cpu_bytes=args.cpu_bytes,
        fraction=args.fraction,
        pool_slots=args.pool_slots,
        opportunistic_query=args.opportunistic_query,
        lease_fetch=args.lease_fetch,
        block=cfg["model"]["block_size"],
        block_bytes=BLOCK_BYTES,
        rounds=args.rounds,
        settle=args.settle,
        noise=args.distractors,
        cases=cases,
        proxy=bool(gateway),
        engines=[{k: r[k] for k in ("rank", "slots", "quota")} for r in api.health()["ranks"]],
        **(meta or runtime(args)),
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (args.out / "episodes.jsonl").open("x", buffering=1) as stream:
        begin = endpoint.metrics()
        for case, repeat, mode in schedule(cases, args.rounds):
            svc.check()
            trial = episode(
                endpoint, api, pads, case, repeat, mode, args.settle, args.distractors
            )
            stream.write(json.dumps(trial, separators=(",", ":"), allow_nan=False) + "\n")
            print(
                "RUN",
                case,
                repeat,
                mode,
                trial["ok"],
                [
                    (
                        r["rank"],
                        r["owner"],
                        r["fetch"],
                        r["promoted"],
                        r["resident"],
                        r["skipped"],
                    )
                    for r in trial["rows"]
                ],
                diff(trial["before"], trial["after"]),
                flush=True,
            )
    end = time.monotonic() + 20
    while True:
        svc.check()
        after = endpoint.metrics()
        delta = diff(begin, after)
        if reconciled(delta) and any(x["remote_deliver"] for x in delta):
            break
        if time.monotonic() > end:
            break
        time.sleep(0.5)
    (args.out / "totals.json").write_text(
        json.dumps(dict(before=begin, after=after, final=stable(api)), indent=2) + "\n"
    )
    print("KVCR", delta, flush=True)


def main(args):
    cases = args.cases.split(",")
    if (
        len(args.gpus) != 2
        or len(set(cases)) != len(cases)
        or not set(cases) <= set(CASES)
        or args.rounds < 1
        or not math.isfinite(args.settle)
        or not 0 <= args.settle <= 15
        or not 1 <= args.distractors <= 12
    ):
        raise ValueError(
            f"Expected two GPUs, positive rounds, settle in [0,15], 1-12 distractors, cases in {CASES}"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    if args.host:
        from .gateway import through_proxy

        through_proxy(args, cases)
    else:
        with deployment(args, secrets.token_hex(32), audit=args.out / "events.jsonl") as (
            cfg,
            api,
            svc,
        ):
            capture(args, cfg, api, svc, cases)
    # Release the GPUs before validating or summarizing the run.
    from .report import build

    build(args.out)
