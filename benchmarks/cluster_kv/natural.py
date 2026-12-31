"""No-placement replay. Dynamo independently routes every turn and every interfering job."""

import argparse
import itertools
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from agent_kv.cluster.launch import arguments, deployment, preview
from agent_kv.lifecycle import _scope
from benchmarks.agent_kv.http_trial import issue_sse
from benchmarks.agent_kv.workload import Task
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA

from .experiment import runtime
from .measure import Endpoint, diff, stable
from .trial import append_result, padding, record

ARMS = ("native", "reserve", "agent")
STANDARD_CASES = ("quiet", "serial3", "waves6", "busy")
GAPS = {
    "quiet": (),
    "serial3": (1, 1, 1),
    "waves6": (2, 2, 2),
    "busy": (2, 2),
    "lagged": (2, 2),
    # 28 waves of two ~6k prompts exceed the combined GPU KV capacity at
    # this model's 50% memory setting. The router still selects every rank.
    "waves56": (2,) * 28,
}
OVERLAP = {"busy": 0.0, "lagged": 0.25}
MODES = tuple(itertools.permutations(ARMS))


def schedule(cases, rounds):
    # Every placement, including warmup and other tenants, goes through the same frontend.
    yield "waves6", 0, "native"
    yield "quiet", 0, "agent"
    for n in range(1, rounds + 1):
        for j, case in enumerate(cases):
            for arm in MODES[(n - 1 + j) % len(MODES)]:
                yield case, n, arm


def issue(endpoint, ticket, tenant, messages, limit, started):
    # Allowlist the model fields. No worker, rank, session affinity, priority or routing keys.
    # The cache namespace isolates identical prompts in different arms of the experiment.
    salt = _scope(tenant)
    body = {"nvext": {"cache_salt": salt}}
    request_id = secrets.token_hex(16)
    if ticket is not None:
        options = ticket.options["extra_body"]
        if options["nvext"] != body["nvext"]:
            raise ValueError("Unexpected namespace")
        body["vllm_xargs"] = options["vllm_xargs"]
        request_id = ticket.request
    proxy = endpoint.proxy
    fields = dict(extra_headers={}, extra_body=body)
    result = issue_sse(
        proxy["port"] if proxy else endpoint.node["port"],
        proxy["model"] if proxy else endpoint.model,
        request_id,
        fields,
        messages,
        limit,
        started,
        token=proxy["token"] if proxy else None,
        expected=proxy["deployment"] if proxy else None,
    )[0]
    result.update(extra_fields=sorted(body), routing_headers=[], namespace=salt[:16])
    return result


def play(endpoint, api, pads, case, n, arm, settle, *, check=None):
    if arm not in ARMS or case not in GAPS:
        raise ValueError("Bad scenario")
    task = Task.make(756310 + n, "A")
    messages = task.messages(padding=pads[0])
    tenant = f"natural-{case}-{n}-{arm}"
    blocks = []
    before = endpoint.metrics()
    origin = time.monotonic()
    session = None
    if arm != "native":
        session = api.session(
            tenant, task.tag, mode="reserve", ttl_s=90, allow_fetch=arm == "agent"
        )
    opened = time.monotonic()

    def send(role, body, group, barrier=None, number=-1):
        if barrier is not None:
            barrier.wait(timeout=30)
            # Tool execution continues while the last two inference requests are
            # already in flight. Charge this interval to the task, before TTFT.
            if role == "return" and OVERLAP[case]:
                time.sleep(OVERLAP[case])
        start = time.monotonic()
        managed = session is not None and role != "other"
        first = role == "start"
        ticket = None
        if managed:
            ticket = session.begin(expect_tool=first, results=[] if first else ["tool"])
        issued = time.monotonic()
        try:
            row = issue(endpoint, ticket, group, body, 16 if role == "other" else 64, start)
        except Exception:
            if managed:
                session.cancel(ticket)
            raise
        received = time.monotonic()
        ok = (
            None
            if role == "other"
            else (row["call"] == task.call if first else row["text"].strip() == task.answer)
        )
        receipt = None
        if managed:
            if not ok:
                session.abort(ticket)
                session.cancel()
            else:
                result = session.finish(ticket, calls=["tool"] if first else [])
                receipt = record({}, result["receipt"])
                receipt.update(
                    owner=result["owner"], source=result["source"], acquired=result["acquired"]
                )
        end = time.monotonic()
        row.update(
            role=role,
            number=number,
            managed=managed,
            ok=ok,
            receipt=receipt,
            start_ms=(start - origin) * 1000,
            end_ms=(end - origin) * 1000,
            begin_ms=(issued - start) * 1000,
            commit_ms=(end - received) * 1000,
        )
        if barrier is not None:
            row["stream_end_ms"] = (received - origin) * 1000
        return row

    def interference(i, pos):
        other = Task.make(756411 + n + i, "Z")
        # Concurrent requests have disjoint token lengths so the raw prefill trace
        # can be matched without adding a request id or a route header to the wire.
        pad = pads[1] if pos == 0 else pads[1][:-160]
        return (other.messages(padding=pad), tenant + f"-background-{i}")

    initial = send("start", messages, tenant)
    blocks.append([initial])
    executed = []
    if initial["ok"]:
        output = task.lookup(initial["call"])
        executed.append(task.job)
        append_result(messages, initial["call"], "tool", output)
        idx = 0
        with ThreadPoolExecutor(max_workers=3) as pool:
            for width in GAPS[case]:
                if check:
                    check()  # Re-check co-tenancy during long tool gaps, outside the TTFT window.
                jobs = [interference(idx + j, j) for j in range(width)]
                if width == 1:
                    rows = [send("other", *jobs[0], number=idx)]
                else:
                    bar = Barrier(width)
                    futures = [
                        pool.submit(send, "other", *job, bar, idx + j)
                        for j, job in enumerate(jobs)
                    ]
                    rows = [f.result() for f in futures]
                blocks.append(rows)
                idx += width
            time.sleep(settle)
            if case in OVERLAP:
                barrier = Barrier(3)
                peers = [
                    pool.submit(send, "other", *interference(idx + j, j), barrier, idx + j)
                    for j in range(2)
                ]
                returned = send("return", messages, tenant, barrier)
                blocks.append([returned, *(f.result() for f in peers)])
            else:
                returned = send("return", messages, tenant)
                blocks.append([returned])
        success = returned["ok"]
        task_ms = returned["end_ms"]
    else:
        success = False
        task_ms = initial["end_ms"]
    final = stable(api)
    return dict(
        case=case,
        repeat=n,
        arm=arm,
        open_ms=1000 * (opened - origin),
        task_ms=task_ms,
        ok=success,
        blocks=blocks,
        executed=executed,
        before=before,
        after=endpoint.metrics(),
        final=final,
    )


def capture(args, cfg, api, svc, cases, *, gateway=None, meta=None, pads=None):
    endpoint = Endpoint(cfg, args.name, gateway=gateway, breakdown=True)
    if pads is None:
        pads = padding(Path(cfg["model"]["path"]) / "tokenizer.json")
    stable(api)
    config = dict(
        model=MODEL,
        block=64,
        block_bytes=BLOCK_BYTES,
        tokenizer_sha256=TOKENIZER_SHA,
        cases=cases,
        rounds=args.rounds,
        settle=args.settle,
        proxy=bool(gateway),
        policy="kvcr",
        lease_fetch=args.lease_fetch,
        opportunistic_query=args.opportunistic_query,
        gpu_blocks=args.gpu_blocks,
        cpu_bytes=args.cpu_bytes,
        pool_slots=args.pool_slots,
        engines=[{k: r[k] for k in ("rank", "slots", "quota")} for r in api.health()["ranks"]],
        **(meta or runtime(args)),
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = endpoint.metrics()
    with (args.out / "episodes.jsonl").open("x", buffering=1) as out:
        for case, n, arm in schedule(cases, args.rounds):
            svc.check()
            ep = play(
                endpoint,
                api,
                pads,
                case,
                n,
                arm,
                args.settle,
                check=svc.check if case == "waves56" else None,
            )
            out.write(json.dumps(ep, separators=(",", ":"), allow_nan=False) + "\n")
            tail = ep["blocks"][-1][0]
            first = ep["blocks"][0][0]
            print(
                "DYNAMO",
                case,
                n,
                arm,
                ep["ok"],
                round(tail["return_ttft_ms"], 1),
                [
                    (r["receipt"]["rank"], r["receipt"]["lease_fetch"], r["receipt"]["loaded"])
                    for r in (first, tail)
                    if r["receipt"]
                ],
                [(r["remote_deliver"], r["errors"]) for r in diff(ep["before"], ep["after"])],
                flush=True,
            )
            if not gateway and n == 0:
                events = (args.out / "events.jsonl").read_text()
                if '"event":"route"' not in events:
                    raise RuntimeError("Missing unpinned rank observation")
    # A run with zero transfers is an important valid outcome under autonomous routing.
    time.sleep(1)
    (args.out / "totals.json").write_text(
        json.dumps(dict(before=start, after=endpoint.metrics(), final=stable(api)), indent=2)
        + "\n"
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument(
        "--cases",
        default=",".join(STANDARD_CASES),
        help="Comma-separated scenarios: " + ", ".join(GAPS),
    )
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--host")
    p.add_argument("--ssh-config")
    p.add_argument("--remote-dir", default="distributed-infer")
    p.set_defaults(qwen8b=True, gpu_blocks=136, lease_fetch=True)
    args = p.parse_args()
    cases = args.cases.split(",")
    if (
        len(args.gpus) != 2
        or not 1 <= args.rounds <= 200
        or not 0 <= args.settle <= 15
        or not set(cases) <= set(GAPS)
        or len(set(cases)) != len(cases)
    ):
        p.error("Expected DP2, unique cases, 1-200 rounds and 0-15 seconds settle time")
    if args.plan:
        return preview(args)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.host:
        from .gateway import through_proxy

        through_proxy(args, cases, replay=capture)
    else:
        with deployment(args, secrets.token_hex(32), audit=args.out / "events.jsonl") as (
            cfg,
            api,
            svc,
        ):
            capture(args, cfg, api, svc, cases)


if __name__ == "__main__":
    main()
