"""Serial tool-loop episodes on one replica. No cross-request routing."""

import asyncio
import itertools
import json
import random
import time

from agent_kv import AgentKV

from .workload import BLOCK, Task, common_prefix, parse_call

CASES = {
    "hot": (),
    "room": (68,),
    "pressure": (96, 96),
    "wrong": (96, 96),
    "expire": (96, 96),
    "cancel": (96, 96),
    "drift": (96, 96),
    "deep": (96, 96, 96, 96),
    "burst": (96, 96),
}


def plans(args):
    cases = args.cases.split(",")
    if len(set(cases)) != len(cases) or not set(cases) <= CASES.keys():
        raise ValueError(f"Choose scenarios from {tuple(CASES)}")
    orders = list(itertools.permutations(("plain", "lease", "reserve")))
    for i in range(args.first - 1, args.first - 1 + args.repeats):
        order = cases.copy()
        random.Random(args.seed + i).shuffle(order)
        for case in order:
            seed = args.seed + i * len(CASES) + list(CASES).index(case)
            modes = (
                ("plain",) if args.backend == "gpu" else orders[(i + list(CASES).index(case)) % 6]
            )
            for mode in modes:
                yield i, case, mode, seed


async def episode(runtime, case, mode, seed):
    manager = AgentKV(ttl_s=0.1 if case == "expire" else 30.0, protect=mode == "reserve")
    tasks = {}
    sessions = {}
    receipts = []
    target = "B" if case in ("wrong", "cancel") else "A"
    for i, pages in enumerate((126, *CASES[case])):
        label = chr(ord("A") + i)
        task = Task.make(seed, label)
        first, padding = task.prepare(runtime.tokenizer, pages)
        tasks[label] = (task, first, padding)
        sessions[label] = manager.session("lab", task.tag)

    await runtime.reset()
    start = time.monotonic()
    for name, (task, first, _) in tasks.items():
        session = sessions[name]
        turn = session.begin(expect_tool=(name == "A" and mode != "plain"))
        is_tool = name in ("A", target)
        limit = 1 if case == "burst" else 16
        text, r = await runtime.generate(turn, first, limit=48 if is_tool else limit)
        if name == target:
            tool_started = time.monotonic()
            generated = parse_call(text)
        if is_tool:
            r["valid_call"] = parse_call(text) == task.call
        r.update(label=name, phase="open" if is_tool else "background")
        receipts.append(r)
        session.finish(turn, calls=["call_1"] if is_tool else [])
        if name == "A" and case == "cancel":
            session.cancel(turn)
        if name == "A" and case in ("expire", "hot"):
            await asyncio.sleep(0.20 if case == "expire" else 0.05)
    task, first, padding = tasks[target]
    session = sessions[target]
    # Never execute model-provided commands. Keep a failed invocation in the
    # denominator, and use a fixed error observation for timing reconciliation.
    result = task.lookup(generated) if generated == task.call else '{"error":"invalid call"}'
    returned = time.monotonic()
    second = task.render(
        runtime.tokenizer, padding=padding, follow=True, changed=case == "drift", result=result
    )
    turn = session.begin(results=["call_1"])
    rendered = time.monotonic()
    text, r = await runtime.generate(turn, second)
    session.finish(turn)
    end = time.monotonic()
    prefix = common_prefix(first, second)
    r.update(
        label=target,
        phase="resume",
        expected=task.answer,
        answer_ok=text.strip() == task.answer,
        common=prefix,
        eligible=prefix // BLOCK * BLOCK,
    )
    receipts.append(r)
    if case == "wrong":
        sessions["A"].cancel(sessions["A"].turn)
    return dict(
        seed=seed,
        case=case,
        mode=mode,
        render_ms=(rendered - returned) * 1000,
        return_ttft_ms=(rendered - returned) * 1000 + r["ttft_ms"],
        requests=receipts,
        wait_ms=(returned - tool_started) * 1000,
        episode_ms=(end - start) * 1000,
        resume_ms=(end - returned) * 1000,
    )


async def run(args, runtime):
    # Warm up both the prefill kernels and the CPU load/eviction path.
    warm = await episode(
        runtime, "pressure", "reserve" if args.backend != "gpu" else "plain", args.seed + 100000
    )
    print(
        "WARM",
        [(r["label"], r["text"], r["gpu"], r["cpu"]) for r in warm["requests"]],
        flush=True,
    )
    with (args.out / "episodes.jsonl").open("x", buffering=1) as out:
        for i, case, mode, seed in plans(args):
            row = await episode(runtime, case, mode, seed)
            row["repeat"] = i + 1
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            r = row["requests"][-1]
            print(
                "TRIAL",
                i + 1,
                case,
                mode,
                "gpu",
                r["gpu"],
                "cpu",
                r["cpu"],
                "computed",
                r["computed"],
                "ttft",
                round(r["ttft_ms"], 2),
                "ok",
                r["answer_ok"],
                [t["valid_call"] for t in row["requests"] if "valid_call" in t],
                flush=True,
            )
    print("DONE", args.backend, flush=True)
