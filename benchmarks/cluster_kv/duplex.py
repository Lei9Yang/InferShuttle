"""Two active tool chains transfer in opposite directions, then one is cancelled.

A correctness test with G2 disabled. HTTP windows may overlap without both
NIXL operations being simultaneous. Timings are not a throughput benchmark.
"""

import argparse
import gzip
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from agent_kv.cluster.launch import arguments, deployment, serving_profile
from benchmarks.agent_kv.audit import read_rows, require, restore
from benchmarks.agent_kv.chain import setup, tool_response
from benchmarks.agent_kv.workload import Task
from benchmarks.pressure.report import table
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA

from .experiment import runtime
from .measure import Endpoint, diff, reconciled, stable
from .report import clean
from .trial import append_result, padding, record


def play(api, endpoint, inputs, repeat, guard, *, settle=1.0):
    seed = 821640 + 2 * repeat
    work = [setup(seed + i, inputs[0]) for i in range(2)]
    sessions = [
        api.session(f"duplex-{repeat}-{i}", w[0].tag, mode="reserve", ttl_s=90)
        for i, w in enumerate(work)
    ]
    origin = time.monotonic()
    rows = []

    def invoke(i, stage, barrier=None, noise=None):
        task, jobs, body = work[i]
        session = sessions[i]
        target = i if stage == 0 else 1 - i
        if noise is not None:
            other = Task.make(seed + 1000 + 10 * i + noise, "Z")
            body = other.messages(padding=inputs[1])
            session = api.session(f"noise-{repeat}-{i}-{noise}", other.tag, mode="plain")
        expected = None
        if noise is None:
            expected = (
                dict(name="lookup_test", arguments={"job": jobs[stage]})
                if stage < len(jobs)
                else task.answer
            )
        want = isinstance(expected, dict)
        ticket = session.begin(expect_tool=want, results=[f"call_{stage}"] if stage else [])
        if barrier is not None:
            barrier.wait(timeout=12)
        start = time.monotonic()
        result = endpoint.send(ticket, target, body, 16 if noise is not None else 64, start)
        end = time.monotonic()
        if (
            expected is not None
            and (result["call"] if want else result["text"].strip()) != expected
        ):
            session.abort(ticket)
            raise ValueError("Incorrect tool or answer. No tool dispatched.")
        committed = session.finish(ticket, calls=[f"call_{stage + 1}"] if want else [])
        return record(
            dict(
                **result,
                client=i,
                stage=stage,
                noise=noise,
                index=ticket.index,
                start_ms=1000 * (start - origin),
                end_ms=1000 * (end - origin),
                expected=expected,
                source=committed["source"],
                owner=committed["owner"],
                acquired=committed["acquired"],
                closed=committed["closed"],
            ),
            committed["receipt"],
        )

    def snapshot():
        state = stable(api, active=2, allow_other=True)
        state["owners"] = []
        state["usable"] = []
        for session in sessions:
            view = session.inspect()
            require(view["reachable"] and view["usable"] > 0, "missing protected prefix")
            state["owners"].append(view["rank"])
            state["usable"].append(view["usable"])
        return state

    def execute(row):
        i, stage = row["client"], row["stage"]
        task, jobs, messages = work[i]
        value = tool_response(task, jobs, stage, row["call"])
        append_result(messages, row["call"], f"call_{stage + 1}", value)

    before = endpoint.metrics()
    with ThreadPoolExecutor(max_workers=2) as pool:

        def both(stage, noise=None):
            guard()
            barrier = Barrier(2)
            items = list(pool.map(lambda i: invoke(i, stage, barrier, noise), range(2)))
            rows.extend(items)
            return items

        first = both(0)
        opened = snapshot()
        for j in range(2):
            both(0, noise=j)
        held = snapshot()
        for item in first:
            execute(item)
        time.sleep(settle)
        swapped = both(1)
        moved = snapshot()

    cancelled = (repeat - 1) % 2
    survivor = 1 - cancelled
    sessions[cancelled].cancel()
    after_cancel = stable(api, owner=cancelled, active=1)
    renew = sessions[survivor].inspect(renew=True)
    require(renew["renewed"] and renew["rank"] == cancelled, "the wrong session survived")
    execute(swapped[survivor])
    guard()
    third = invoke(survivor, 2)
    rows.append(third)
    execute(third)
    rows.append(invoke(survivor, 3))
    final = stable(api)
    return dict(
        repeat=repeat,
        rows=rows,
        opened=opened,
        held=held,
        moved=moved,
        cancelled=cancelled,
        after_cancel=after_cancel,
        renewed_rank=renew["rank"],
        final=final,
        before=before,
        after=endpoint.metrics(),
    )


def capture(args, cfg, api, svc):
    from tokenizers import Tokenizer

    path = Path(cfg["model"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    main, noise, _ = padding(path)
    # Fit two distinct agents on each CPU tier even during simultaneous arrival.
    inputs = (tok.decode(tok.encode(main, add_special_tokens=False).ids[:3600]), noise)
    endpoint = Endpoint(cfg, args.name)
    stable(api)
    config = dict(
        model=MODEL,
        tokenizer_sha256=TOKENIZER_SHA,
        block=64,
        block_bytes=BLOCK_BYTES,
        rounds=args.rounds,
        profile=serving_profile(args),
        **runtime(args),
    )
    (args.out / "config.json").write_text(json.dumps(config))
    with (args.out / "episodes.jsonl").open("x", buffering=1) as output:
        for repeat in range(1, args.rounds + 1):
            ep = play(api, endpoint, inputs, repeat, svc.check)
            output.write(json.dumps(ep, allow_nan=False) + "\n")
            print(
                "DUPLEX",
                repeat,
                ep["held"]["usable"],
                ep["moved"]["owners"],
                [(r["lease_fetch"], r["promoted"]) for r in ep["rows"][6:8]],
                diff(ep["before"], ep["after"]),
                flush=True,
            )
    end = time.monotonic() + 15
    while True:
        svc.check()
        after = endpoint.metrics()
        lines = read_rows(args.out / "episodes.jsonl")
        if sum(d["remote_deliver"] for d in diff(lines[0]["before"], after)) == sum(
            row["promoted"] for ep in lines for row in ep["rows"]
        ):
            break
        if time.monotonic() > end:
            raise TimeoutError("Transfer counters did not settle")
        time.sleep(0.25)
    (args.out / "totals.json").write_text(json.dumps(dict(after=after, final=stable(api))))


def evaluate(data):
    cfg = data["config"]
    profile = cfg["profile"]
    require(
        cfg["model"] == MODEL
        and cfg["tokenizer_sha256"] == TOKENIZER_SHA
        and cfg["block"] == 64
        and cfg["block_bytes"] == BLOCK_BYTES
        and cfg["rounds"] >= 1
        and len(profile["gpus"]) == 2
        and profile["pool_slots"] == 0
        and not profile["opportunistic_query"]
        and profile["lease_fetch"],
        "wrong duplex profile",
    )
    events = data["events"]
    signed = [e for e in events if e["event"] == "bridge"]
    by_id = {e["request"]: e for e in signed}
    episodes = data["episodes"]
    flat = [row for ep in episodes for row in ep["rows"]]
    refs = {r["ref"] for r in flat}
    stats = [e for e in events if e["event"] == "prefill" and e["ref"] in refs]
    by_ref = {e["ref"]: e for e in stats}
    require(
        len(episodes) == cfg["rounds"]
        and len(flat)
        == len(refs)
        == len(stats)
        == len(by_ref)
        == len(signed)
        == len(by_id)
        == len({r["request"] for r in flat}),
        "one receipt per request",
    )
    clean(data["totals"]["final"])
    delta = diff(episodes[0]["before"], data["totals"]["after"])
    require(reconciled(delta), "transport failure or partial")
    report = []
    for t, ep in enumerate(episodes, 1):
        victim = (t - 1) % 2
        survivor = 1 - victim
        require(ep["repeat"] == t and ep["cancelled"] == victim, "cancel order")
        clean(ep["final"])
        for key in ("opened", "held", "moved"):
            st = ep[key]
            require(
                st["owners"] == ([1, 0] if key == "moved" else [0, 1])
                and st["sessions"] == 2
                and st["leases"] == [1, 1]
                and min(st["usable"]) > 0
                and not (st["pending"] or st["revoking"]),
                "wrong joint lease state",
            )
        left = ep["after_cancel"]
        require(
            left["leases"] == [int(victim == i) for i in range(2)]
            and left["sessions"] == 1
            and not (left["pending"] or left["revoking"])
            and ep["renewed_rank"] == victim,
            "wrong lease after cancel",
        )
        layout = [(i, 0, noise) for noise in (None, 0, 1) for i in range(2)]
        layout.extend([(0, 1, None), (1, 1, None), (survivor, 2, None), (survivor, 3, None)])
        for row, (i, stage, noise) in zip(ep["rows"], layout, strict=True):
            p = by_ref[row["ref"]]
            who = by_id[row["request"]]
            require(
                (row["client"], row["stage"], row["noise"]) == (i, stage, noise)
                and row["rank"] == (1 - i if stage else i)
                and row["index"] == stage + 1 == who["index"]
                and who["session_forwarded"],
                "wrong request, session or route",
            )
            require(
                p["gpu"] + p["cpu"] + p["computed"] == p["prompt"] == row["prompt"]
                and p["cpu"] == cfg["block"] * row["loaded"]
                and not row["writing"],
                "bad token total",
            )
            want = stage < 3 and noise is None
            source = None if stage == 0 else i if stage == 1 else 1 - i
            require(
                who["actions"] == (["cpu.retain"] if want else [])
                and row["source"] == source
                and row["owner"] == (row["rank"] if want else None)
                and row["acquired"] == want == row["retain"]
                and row["closed"] != want,
                "bad transfer",
            )
            if noise is None:
                task, jobs, _ = setup(821640 + 2 * t + i, "")
                expected = (
                    dict(name="lookup_test", arguments={"job": jobs[stage]})
                    if want
                    else task.answer
                )
                require(
                    row["expected"] == expected == (row["call"] if want else row["text"].strip()),
                    "invalid tool chain",
                )
            if stage == 1:
                require(
                    p["gpu"] == 0
                    and 0
                    < row["promoted"]
                    == row["loaded"]
                    == row["fetch"]
                    <= ep["held"]["usable"][i]
                    and row["lease_fetch"] in (0, row["fetch"]),
                    "missing peer load",
                )
            else:
                require(row["promoted"] == row["lease_fetch"] == 0, "unexpected transfer")
        a, b = ep["rows"][6:8]
        overlap = min(a["end_ms"], b["end_ms"]) - max(a["start_ms"], b["start_ms"])
        require(overlap > 0, "return requests did not overlap")
        report.append(
            dict(
                repeat=t,
                overlap_ms=overlap,
                cancelled=victim,
                renewed_rank=victim,
                promoted_to_1=a["promoted"],
                promoted_to_0=b["promoted"],
                offered_to_1=a["lease_fetch"],
                offered_to_0=b["lease_fetch"],
                computed_on_1=by_ref[a["ref"]]["computed"],
                computed_on_0=by_ref[b["ref"]]["computed"],
            )
        )
    for i in range(2):
        require(
            sum(r[f"promoted_to_{i}"] for r in report) == delta[i]["remote_deliver"],
            "bidirectional totals disagree",
        )
    return table(report)


def build(path, verify):
    file = path / "duplex.json.gz"
    if verify:
        data = restore(file)
    else:
        data = dict(
            config=json.loads((path / "config.json").read_text()),
            episodes=read_rows(path / "episodes.jsonl"),
            events=read_rows(path / "events.jsonl"),
            totals=json.loads((path / "totals.json").read_text()),
        )
    result = evaluate(data)
    if verify:
        require((path / "duplex.csv").read_text() == result, "duplex report differs")
    else:
        file.write_bytes(
            gzip.compress(
                json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0
            )
        )
        (path / "duplex.csv").write_text(result)
    print(result, end="")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run")
    arguments(run)
    run.set_defaults(qwen8b=True, lease_fetch=True, gpu_blocks=136, pool_slots=0)
    run.add_argument("--rounds", type=int, default=6)
    run.add_argument("--out", type=Path, required=True)
    audit = modes.add_parser("verify")
    audit.add_argument("out", type=Path, nargs="?", default=Path("docs/cluster-kv"))
    args = parser.parse_args()
    if args.action == "run":
        if len(args.gpus) != 2 or args.rounds < 1 or args.pool_slots or args.opportunistic_query:
            raise ValueError("Two GPUs, one or more rounds, G2 and speculative lookups disabled")
        if args.plan:
            from agent_kv.cluster.launch import preview

            return preview(args)
        args.out.mkdir(parents=True, exist_ok=False)
        with deployment(args, secrets.token_hex(32), audit=args.out / "events.jsonl") as (
            cfg,
            api,
            svc,
        ):
            capture(args, cfg, api, svc)
    build(args.out, args.action == "verify")


if __name__ == "__main__":
    main()
