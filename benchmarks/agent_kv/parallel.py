"""Four simultaneous generations per wave, several agents sharing one worker and CPU budget."""

import asyncio
import itertools
import json
import random
import time

from agent_kv import AgentKV

from .workload import BLOCK, Task, common_prefix, parse_call

PROFILE = "four-agents-v1"
CONTROLS = ("plain", "lease", "reserve")
WAVES = ("ABCD", "EFGH", "IJKL")
RETURNS = {"expected": "ABCD", "mixed": "ABEF", "cancel": "ABEF"}
DEFAULT_CASES = ",".join(RETURNS)


def validate(cfg):
    cases = cfg["cases"].split(",")
    if len(cases) != len(set(cases)) or not set(cases) <= RETURNS.keys():
        raise ValueError(f"Choose among {DEFAULT_CASES}")
    if cfg["gpu_blocks"] < 520:
        raise ValueError("Allow at least 520 GPU pages for the four foreground jobs")
    if cfg["workload"] != PROFILE:
        raise ValueError("Unexpected workload")


def schedule(cfg):
    orders = list(itertools.permutations(CONTROLS))
    for i in range(cfg["first"] - 1, cfg["first"] - 1 + cfg["repeats"]):
        cases = cfg["cases"].split(",")
        random.Random(cfg["seed"] + i).shuffle(cases)
        for case in cases:
            offset = list(RETURNS).index(case)
            for mode in ("plain",) if cfg["backend"] == "gpu" else orders[(i + offset) % 6]:
                # Identical inputs for mixed and early cancellation. Only the signal time changes.
                yield i + 1, case, mode, cfg["seed"] + 400001 + i * 20


async def episode(runtime, case, mode, seed):
    manager = AgentKV(protect=mode == "reserve")
    sessions = {}
    inputs = {}
    tasks = {}
    answers = {}
    selected = RETURNS[case]
    for i, wave in enumerate(WAVES):
        for label in wave:
            task = Task.make(seed, label)
            tasks[label] = task
            sessions[label] = manager.session("parallel." + label, task.tag)
            inputs[label] = task.prepare(runtime.tokenizer, 96 if i else 126)
    await runtime.reset()
    start = time.monotonic()

    def milliseconds():
        return 1000 * (time.monotonic() - start)

    async def invoke(label, index, turn, ids):
        submit = milliseconds()
        text, receipt = await runtime.generate(turn, ids, limit=48)
        done = milliseconds()
        session, task = sessions[label], tasks[label]
        receipt.update(
            label=label,
            wave=index,
            submitted_ms=submit,
            done_ms=done,
            actions=[a["action_type"] for a in turn.actions()],
        )
        if index < 3:
            call = parse_call(text)
            receipt["valid_call"] = call == task.call
            answers[label] = call
            session.finish(turn, calls=["call_1"])
        else:
            receipt.update(
                answer_ok=text.strip() == task.answer,
                expected=task.answer,
                eligible=common_prefix(inputs[label][0], ids) // BLOCK * BLOCK,
                return_ttft_ms=submit - returned + receipt["ttft_ms"],
            )
            session.finish(turn)
        return receipt

    rows = []
    for index, wave in enumerate(WAVES):
        # Begin all four turns before submission. Cancellations piggyback on each
        # carrier until one succeeds. vLLM release is idempotent on a miss.
        turns = [sessions[k].begin(expect_tool=index == 0 and mode != "plain") for k in wave]
        results = await asyncio.gather(
            *(invoke(k, index, turn, inputs[k][0]) for k, turn in zip(wave, turns, strict=True))
        )
        rows.extend(results)
        if index == 0 and case == "cancel":
            for label in "CD":
                sessions[label].cancel(sessions[label].turn)

    for label, session in sessions.items():
        if label not in selected and session.state == "waiting":
            session.cancel(session.turn)

    observations = {}
    for k in selected:
        task = tasks[k]
        call = answers[k]
        observations[k] = task.lookup(call) if call == task.call else '{"error":"invalid call"}'
    returned = milliseconds()
    follow = [
        tasks[k].render(
            runtime.tokenizer, padding=inputs[k][1], follow=True, result=observations[k]
        )
        for k in selected
    ]
    turns = [sessions[k].begin(results=["call_1"]) for k in selected]
    rows.extend(
        await asyncio.gather(
            *(
                invoke(k, 3, turn, ids)
                for k, turn, ids in zip(selected, turns, follow, strict=True)
            )
        )
    )
    duration = milliseconds()
    if any(s.state not in ("cancelled", "closed") for s in sessions.values()) or manager._batch():
        raise RuntimeError("unfinished session")
    return dict(
        case=case, mode=mode, seed=seed, requests=rows, return_at_ms=returned, episode_ms=duration
    )


async def run(args, runtime):
    cfg = json.loads((args.out / "config.json").read_text())
    warm = await episode(
        runtime, "expected", "plain" if args.backend == "gpu" else "reserve", 986751
    )
    print(
        "WARM",
        [(r["label"], r["cpu"], r["answer_ok"]) for r in warm["requests"][-4:]],
        flush=True,
    )
    with (args.out / "episodes.jsonl").open("x", buffering=1) as out:
        for repeat, case, mode, seed in schedule(cfg):
            ep = await episode(runtime, case, mode, seed)
            ep["repeat"] = repeat
            out.write(json.dumps(ep, separators=(",", ":"), allow_nan=False) + "\n")
            q = ep["requests"]
            print(
                "WAVE",
                repeat,
                case,
                mode,
                "valid",
                sum(r["valid_call"] for r in q[:12]),
                "resume",
                [
                    (r["label"], r["gpu"], r["cpu"], round(r["return_ttft_ms"]), r["answer_ok"])
                    for r in q[-4:]
                ],
                "total",
                round(ep["episode_ms"]),
                flush=True,
            )
    print("DONE", args.backend, flush=True)


if __name__ == "__main__":
    from .runtime import cli

    cli(parallel=True)
