"""Deterministic tools. Never dispatch a tool until both validation and commit succeed."""

import json
import time

from benchmarks.agent_kv.chain import setup, tool_response
from benchmarks.agent_kv.workload import Task

from .measure import stable

CASES = (
    "switch",
    "pressure",
    "bounce",
    "rollback",
    "auto",
    "expire",
    "cancel",
    "isolate",
    "local",
)


def padding(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    log = "".join(
        f"build step {i:03d}: compile module cache and run the parser.\n" for i in range(660)
    )
    ids = tok.encode(log, add_special_tokens=False).ids
    return [tok.decode(ids[:n]) for n in (7670, 5760, 7410)]


def record(row, receipt):
    return {
        **row,
        **{
            k: receipt[k]
            for k in (
                "ref",
                "rank",
                "resident",
                "usable",
                "fetch",
                "loaded",
                "promoted",
                "skipped",
                "writing",
            )
        },
        "retain": receipt["lease"] is not None,
        "lease_fetch": receipt.get("lease_fetch", 0),
    }


def wait_candidate(session, ticket):
    deadline = time.monotonic() + 8
    while True:
        r = session.candidate(ticket)
        if r["found"] and r["writing"] == 0:
            return r
        if time.monotonic() > deadline:
            raise TimeoutError("Missing rejected-attempt receipt")
        time.sleep(0.025)


def append_result(messages, call, call_id, result):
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
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "name": "lookup_test", "content": result},
        ]
    )


def episode(endpoint, api, pads, case, repeat, mode, settle, noise=3):
    if case not in CASES or noise < 1 or settle < 0:
        raise ValueError("Invalid test scenario")
    source = (max(repeat, 1) - 1) % 2
    target = 1 - source
    chain = case in ("bounce", "rollback")
    seed = (821640 if chain else 756310) + repeat
    if chain:
        task, jobs, messages = setup(seed, pads[2])
    else:
        task = Task.make(seed, "A")
        messages = task.messages(padding=pads[0])
        jobs = [task.job]
    tenant = f"dp-{case}-{repeat}-{mode}"
    ttl = 0.8 if case == "expire" else 60
    session = api.session(tenant, task.tag, mode=mode, ttl_s=ttl)
    rows = []
    owner = None
    results = []
    executed = []
    before = endpoint.metrics()

    def send(s, stage, rank, body, *, expected=None, role="main", reject=False):
        nonlocal owner
        returned = time.monotonic()
        ticket = s.begin(expect_tool=bool(expected), results=results if s is session else [])
        issued = time.monotonic()
        try:
            row = endpoint.send(ticket, rank, body, 16 if role == "noise" else 64, returned)
        except Exception:
            s.cancel(ticket)
            raise
        ok = row["call"] == expected if expected else row["text"].strip() == task.answer
        if role == "noise":
            ok = None
        row.update(
            stage=stage,
            requested=rank,
            role=role,
            index=ticket.index,
            begin_ms=1000 * (issued - returned),
            ok=ok,
            expected=expected or (task.answer if role == "main" else None),
        )
        started = time.monotonic()
        if reject or ok is False:
            receipt = wait_candidate(s, ticket)
            s.abort(ticket)
            row.update(
                committed=False,
                acquired=False,
                source=owner,
                owner=owner,
                rejected="injected" if reject else "validation",
            )
            if not reject:
                s.cancel()
                if s is session:
                    owner = None
                row["owner"] = owner
            active = 1 if reject or s is not session else 0
        else:
            calls = [f"call_{stage + 1}"] if expected and role == "main" else []
            result = s.finish(ticket, calls=calls)
            receipt = result["receipt"]
            if s is session:
                owner = result["owner"]
            row.update(**{k: result[k] for k in ("committed", "acquired", "source", "owner")})
            active = 1 if s is not session or not result["closed"] else 0
        row["commit_ms"] = 1000 * (time.monotonic() - started)
        if rank is not None and receipt["rank"] != rank:
            raise RuntimeError(f"Requested rank {rank}, served on {receipt['rank']}")
        row["state"] = stable(api, owner=owner, active=active)
        rows.append(record(row, receipt))
        return rows[-1]

    success = True
    for stage in range(len(jobs) + 1):
        rank = source if stage % 2 == 0 or case == "local" else target
        if case == "auto" and stage:
            rank = None
        call = (
            dict(name="lookup_test", arguments={"job": jobs[stage]})
            if stage < len(jobs)
            else None
        )
        if stage == 1 and case == "rollback":
            rejected = send(session, stage, rank, messages, expected=call, reject=True)
            if session.inspect()["rank"] != owner:
                raise RuntimeError("Lost source on rejected attempt")
            rejected["preserved"] = True
        r = send(session, stage, rank, messages, expected=call)
        if not r["ok"]:
            success = False
            break
        if not call:
            break
        if case == "cancel":
            session.cancel()
            r["cancelled"] = True
            break
        if case == "isolate":
            other = api.session(tenant + "-different", task.tag, mode="plain")
            probe = send(other, stage, target, messages, expected=call, role="isolation")
            success = probe["ok"]
            session.cancel()
            break
        results = [f"call_{stage + 1}"]
        if case == "pressure":
            for i in range(noise):
                noise_task = Task.make(seed + i + 101, "Z")
                other = api.session(tenant, noise_task.tag, mode="plain")
                send(other, stage, source, noise_task.messages(padding=pads[1]), role="noise")
        if case == "pressure":
            # Inspect on the source after competing writes and before timing
            # the return. A soft lease alone does not guarantee usable pages.
            status = session.inspect()
            if not status["reachable"]:
                raise RuntimeError("Source unavailable during pressure audit")
            rows[-1]["after_noise"] = {
                k: status[k] for k in ("rank", "alive", "usable", "resident", "reachable")
            }
            if not status["alive"] or not status["usable"]:
                owner = None
        if case == "expire":
            time.sleep(ttl + 0.25)
            if session.inspect(renew=True)["alive"]:
                raise RuntimeError("Expired lease was extended")
            owner = None
            r["expired"] = stable(api, active=1)
        else:
            time.sleep(settle)
        if case == "bounce" and stage == 1:
            renewal = session.inspect(renew=True)
            r["renewed"] = renewal["renewed"]
            if owner is not None and not r["renewed"]:
                raise RuntimeError("Could not refresh the new rank")
        value = tool_response(task, jobs, stage, r["call"])
        executed.append(jobs[stage])
        append_result(messages, r["call"], results[0], value)
    final = stable(api)
    return dict(
        case=case,
        mode=mode,
        repeat=repeat,
        start=source,
        ok=success,
        jobs=jobs,
        executed=executed,
        rows=rows,
        before=before,
        after=endpoint.metrics(),
        final=final,
    )
