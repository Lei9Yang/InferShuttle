"""Three dependent tool calls on the actual HTTP path, with two competing jobs per gap."""

import itertools
import json
import time

from agent_kv import AgentKV
from infer.config import tokenizer_path

from .http_trial import issue
from .workload import Task


def setup(seed, padding):
    first = Task.make(seed, "A")
    jobs = [first.job, Task.make(seed + 431, "B").job, Task.make(seed + 257, "D").job]
    system = (
        "You are a build assistant. Use lookup_test to follow a test-job chain. "
        "When a tool reply gives next_job, your only output must be a new tool call "
        "with exactly that job. When a tool gives verdict, stop calling tools. "
        "Output only the original ticket followed by the verdict separated by a space."
    )
    user = (
        f"Ticket: {first.ticket}\nBuild log:\n{padding}\n"
        f"Call lookup_test for {jobs[0]}. Follow next_job until a verdict arrives. "
        "Then give the original ticket and verdict. Example format: T10000 PASS"
    )
    return first, jobs, [{"role": "system", "content": system}, {"role": "user", "content": user}]


def tool_response(task, jobs, stage, call):
    if call != {"name": "lookup_test", "arguments": {"job": jobs[stage]}}:
        raise ValueError("Incorrect tool or argument")
    if stage + 1 < len(jobs):
        return json.dumps({"next_job": jobs[stage + 1]})
    return json.dumps({"verdict": task.verdict})


def violation(row, stage, ticket, authorized_job):
    """Only inspect public constraints. Never consult an expected verdict for retry."""
    if stage in (1, 2):
        expected = {"name": "lookup_test", "arguments": {"job": authorized_job}}
        if row["call"] != expected:
            return "job"
    if stage == 3:
        parts = row["text"].strip().split()
        if len(parts) != 2 or parts[0] != ticket or parts[1] not in ("PASS", "FAIL"):
            return "ticket_or_format"
    return None


def episode(cfg, token, key, repeat, mode, pads, *, cold_retry=False):
    mgr = AgentKV(protect=mode == "reserve")
    seed = 821641 + repeat
    task, jobs, messages = setup(seed, pads[0])
    tenant = f"chain.{repeat}.{mode}"
    session = mgr.session(tenant, task.tag)
    previous = []
    rows = []
    started = time.monotonic()

    def interference(stage, offset, *, cleanup=False):
        # Only a disjoint request is run here. It never calls a real test system.
        distractor = Task.make(seed + 50 * (stage + 1) + offset, "Z")
        other = mgr.session(tenant, distractor.tag)
        turn = other.begin()
        body = distractor.messages(padding=pads[1])
        receipt, _ = issue(cfg, key, token, turn, body, 16, time.monotonic())
        other.finish(turn)
        receipt.update(phase="cleanup" if cleanup else "background", stage=stage)
        rows.append(receipt)

    returned = time.monotonic()
    for stage in range(4):
        turn = session.begin(expect_tool=(mode != "plain" and stage < 3), results=previous)
        try:
            r, _ = issue(cfg, key, token, turn, messages, 64, returned)
            if cold_retry and stage and not session.retried:
                # Use the actual preceding observation, not the synthetic answer key.
                allowed = json.loads(messages[-1]["content"]).get("next_job")
                reason = violation(r, stage, task.ticket, allowed)
                if reason:
                    r.update(stage=stage, phase="rejected", reason=reason, ok=False)
                    rows.append(r)
                    turn = session.retry_cold(turn)
                    # No history edits. Time this response from the original tool return.
                    r, _ = issue(cfg, key, token, turn, messages, 64, returned)
                    r["cold_retry"] = True
        except Exception:
            session.cancel(turn)
            raise
        r.update(stage=stage, phase="tool" if stage < 3 else "answer")
        rows.append(r)
        if stage == 3:
            r.update(ok=r["text"].strip() == task.answer, expected=task.answer)
            session.finish(turn)
            break
        r["expected_job"] = jobs[stage]
        if r["call"] != {"name": "lookup_test", "arguments": {"job": jobs[stage]}}:
            r["ok"] = False
            session.cancel(turn)
            interference(stage, 0, cleanup=True)
            break
        r["ok"] = True
        call_id = f"call_{stage + 1}"
        previous = [call_id]
        session.finish(turn, calls=previous)
        for offset in range(2):
            interference(stage, offset)
        observation = tool_response(task, jobs, stage, r["call"])
        returned = time.monotonic()
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": call_id,
                            "function": {
                                "name": r["call"]["name"],
                                "arguments": json.dumps(r["call"]["arguments"]),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "lookup_test",
                    "content": observation,
                },
            ]
        )
    for i, row in enumerate(rows):
        row.update(mode=mode, repeat=repeat + 1, step=i)
    rows[-1]["episode_ms"] = 1000 * (time.monotonic() - started)
    return rows


def replay(args, cfg, token, key):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path(cfg)))
    log = "".join(
        f"build step {i:03d}: compile module cache and run the parser.\n" for i in range(660)
    )
    ids = tok.encode(log, add_special_tokens=False).ids
    pads = [tok.decode(ids[:7410]), tok.decode(ids[:5760])]
    orders = list(itertools.permutations(("plain", "lease", "reserve")))
    rows = []
    with (args.out / "requests.jsonl").open("x", buffering=1) as out:
        for repeat in range(-1, args.repeats):
            modes = orders[repeat % 6] if args.backend != "gpu" else ("plain",)
            for mode in modes:
                block = episode(cfg, token, key, repeat, mode, pads, cold_retry=args.cold_retry)
                for row in block:
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                rows.extend(block)
                print(
                    "CHAIN",
                    repeat + 1,
                    mode,
                    len(block),
                    [
                        (row["stage"], row.get("ok"), row["prompt"], round(row["return_ttft_ms"]))
                        for row in block
                        if "ok" in row
                    ],
                    flush=True,
                )
    return rows
