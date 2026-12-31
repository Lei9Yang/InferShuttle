"""Audit three dependent tool calls, including invalid invocations, renewals and releases."""

import argparse
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table

from .audit import require, restore
from .chain import setup, tool_response, violation
from .http_audit import archive_http, order, verified_requests
from .workload import BLOCK


def audit_task(rows, backend, slot_bytes, *, cold_retry=False):
    first = rows[0]
    repeat, mode = first["repeat"], first["mode"]
    active = mode != "plain"
    task, jobs, _ = setup(821640 + repeat, "")
    calls = good = 0
    ok = False
    stage = 0
    phase = "tool"
    background = 0
    rejected = None
    for i, r in enumerate(rows):
        flagged = r["phase"] == "rejected"
        retrying = i > 0 and rows[i - 1]["phase"] == "rejected"
        require(bool(r.get("cold_retry")) == retrying, "cold retry marker")
        require(
            (r["step"], r["stage"]) == (i, stage) and (flagged or r["phase"] == phase),
            "chain order",
        )
        require((repeat, mode) == (r["repeat"], r["mode"]), "chain turn changed")
        primary = phase in ("tool", "answer")
        require(r["index"] == (stage + 1 if primary else 1), "chain index")
        if not primary or stage == 0:
            require(r["gpu"] == r["cpu"] == 0, "cross-task prefix hit")
        actions = []
        if active:
            if phase == "tool":
                actions = ["cpu.retain"]
            elif phase in ("cleanup", "answer"):
                actions = ["cpu.release"]
                if phase == "cleanup" and rows[i - 1].get("cold_retry"):
                    # A cancelled carrier cannot acknowledge the original release.
                    actions.append("cpu.release")
        if retrying:
            require(
                r["messages_hash"] == rejected["messages_hash"]
                and r["prompt"] == rejected["prompt"],
                "changed cold input",
            )
            require(
                r["gpu"] == r["cpu"] == 0 and r["computed"] == r["prompt"], "cold retry reused KV"
            )
            require(
                r["return_ttft_ms"] >= rejected["elapsed_ms"] + r["ttft_ms"],
                "missing retry overhead",
            )
            if phase == "tool" and active:
                actions.insert(0, "cpu.release")
        require(r["actions"] == actions, "chain action")
        require(r["leases"] == int(active and phase not in ("answer", "cleanup")), "chain lease")
        if cold_retry and primary and rejected is None:
            reason = violation(r, stage, task.ticket, jobs[stage] if stage < 3 else None)
            require(flagged == bool(reason), "missing or unexpected retry")
        if flagged:
            require(
                cold_retry and primary and stage > 0 and rejected is None and not r["ok"],
                "invalid rejection",
            )
            require(reason == r["reason"], "rejection reason")
            rejected = r
            calls += int(phase == "tool")
            continue
        if phase == "tool":
            require(r["expected_job"] == jobs[stage], "wrong job in fixture")
            calls += 1
            try:
                tool_response(task, jobs, stage, r["call"])
            except ValueError:
                require(r["ok"] is False, "invalid tool succeeded")
                phase = "cleanup"
            else:
                require(r["ok"] is True, "tool marked invalid")
                good += 1
                phase = "background"
                background = 2
        elif phase == "background":
            background -= 1
            if not background:
                stage += 1
                phase = "answer" if stage == 3 else "tool"
        elif phase == "answer":
            ok = r["text"].strip() == task.answer
            require(r["expected"] == task.answer and r["ok"] == ok, "wrong chain answer")
            phase = "done"
        elif phase == "cleanup":
            phase = "done"
        else:
            raise ValueError("requests after chain terminal state")
    require(phase == "done", "incomplete chain")
    require(rows[-1]["episode_ms"] >= sum(r["elapsed_ms"] for r in rows), "chain timer")
    follow = [r for r in rows if r["phase"] in ("tool", "answer") and r["stage"]]
    physical_returns = [
        r for r in rows if r["phase"] in ("rejected", "tool", "answer") and r["stage"]
    ]
    return dict(
        backend=backend,
        mode=mode,
        repeat=repeat,
        attempted=len(rows),
        task_ok=int(ok),
        calls=calls,
        valid_calls=good,
        episode_ms=rows[-1]["episode_ms"],
        returns=len(follow),
        return_sum_ms=sum(r["return_ttft_ms"] for r in follow),
        gpu=sum(r["gpu"] for r in physical_returns),
        cpu=sum(r["cpu"] for r in physical_returns),
        computed=sum(r["computed"] for r in physical_returns),
        read_mib=sum(r["cpu"] for r in physical_returns) // BLOCK * slot_bytes / 2**20,
        **{
            f"{key}_{stage}": next((r[key] for r in follow if r["stage"] == stage), None)
            for stage in (1, 2, 3)
            for key in ("prompt", "cpu", "computed", "return_ttft_ms")
        },
        hashes=tuple(r["messages_hash"] for r in rows),
        outputs=tuple((r["text"], r["output"]) for r in rows),
    )


def audit_chain(trial):
    cfg = trial["config"]
    require(cfg.get("chain") is True, "not a chain")
    require(
        cfg["cpu_bytes"] == (0 if cfg["backend"] == "gpu" else 2_000_000_000)
        and cfg["reserve_fraction"] == 0.6,
        "chain budgets",
    )
    reqs, _, slot = verified_requests(trial)
    episodes = []
    groups = groupby(reqs, key=lambda r: (r["repeat"], r["mode"]))
    for expected, (observed, group) in zip(order(cfg), groups, strict=True):
        require(expected == observed, "chain episode order")
        row = audit_task(
            list(group), cfg["backend"], slot, cold_retry=cfg.get("cold_retry", False)
        )
        if observed[0]:
            episodes.append(row)
    return episodes


def compress(folder, out):
    backend = json.loads((folder / "config.json").read_text())["backend"]
    require(backend in ("native", "gpu", "int8", "fused"), "backend")
    path = out / f"{backend}.json.gz"
    rows = archive_http(folder, path, validator=audit_chain)
    print(path, len(rows), "tasks,", sum(x["task_ok"] for x in rows), "passed")


def summary(batch, baseline):
    res = dict(backend=batch[0]["backend"], mode=batch[0]["mode"], n=len(batch))
    for key in ("attempted", "calls", "valid_calls", "task_ok", "returns"):
        res[key] = sum(r[key] for r in batch)
    res["different_inputs"] = 0
    res["different_outputs"] = 0
    paired = []
    for r, ref in zip(batch, baseline, strict=True):
        require(
            r["repeat"] == ref["repeat"] and r["hashes"][0] == ref["hashes"][0], "chain pairing"
        )
        res["different_inputs"] += r["hashes"] != ref["hashes"]
        res["different_outputs"] += r["outputs"] != ref["outputs"]
        if r["task_ok"] and ref["task_ok"] and r["hashes"] == ref["hashes"]:
            paired.append(100 * (r["episode_ms"] / ref["episode_ms"] - 1))
    res["matched_successes"] = len(paired)
    res["episode_wins"] = sum(p < 0 for p in paired)
    res["episode_change_pct"] = median(paired) if paired else None
    successful = [r for r in batch if r["task_ok"]]
    for key in (
        "episode_ms",
        "return_sum_ms",
        "read_mib",
        "cpu",
        "computed",
        *(f"return_ttft_ms_{i}" for i in (1, 2, 3)),
        *(f"cpu_{i}" for i in (1, 2, 3)),
    ):
        vals = [r[key] for r in successful]
        res[key + "_p50"] = median(vals) if vals else None
        if "_ms" in key:
            res[key + "_p95"] = p95(vals)
    return res


def compare_calls(calls):
    """Separate formatting-only changes from a change in the requested tool or arguments."""
    reference = {(r["repeat"], r["stage"]): r for r in calls["native", "plain"]}
    result = []
    for (backend, mode), rows in calls.items():
        counts = dict(identical=0, line_breaks=0, other_format=0, changed_call=0, unmatched=0)
        for r in rows:
            ref = reference.get((r["repeat"], r["stage"]))
            if ref is None or ref["messages_hash"] != r["messages_hash"]:
                counts["unmatched"] += 1
            elif r["call"] != ref["call"]:
                counts["changed_call"] += 1
            elif r["text"] == ref["text"]:
                counts["identical"] += 1
            elif r["text"].replace("\n", "") == ref["text"].replace("\n", ""):
                counts["line_breaks"] += 1
            else:
                counts["other_format"] += 1
        result.append(dict(backend=backend, mode=mode, attempts=len(rows), **counts))
    return result


def build(root, verify=False):
    batches = defaultdict(list)
    trials = []
    rejected = []
    calls = defaultdict(list)
    for path in sorted(root.glob("*.json.gz")):
        run = restore(path)
        require(path.stem == run["config"]["backend"] + ".json", "wrong chain file")
        require(not run["config"].get("cold_retry"), "use recovery_report for cold retries")
        for r in audit_chain(run):
            batches[r["backend"], r["mode"]].append(r)
            trials.append({k: v for k, v in r.items() if k not in ("hashes", "outputs")})
        for receipt in run["receipts"]:
            if receipt["repeat"] and receipt["phase"] == "tool":
                calls[run["config"]["backend"], receipt["mode"]].append(receipt)
            if receipt["repeat"] and receipt.get("ok") is False:
                rejected.append(
                    dict(
                        backend=run["config"]["backend"],
                        mode=receipt["mode"],
                        repeat=receipt["repeat"],
                        turn=receipt["stage"] + 1,
                        phase=receipt["phase"],
                        expected=receipt.get("expected_job", receipt.get("expected")),
                        text=receipt["text"],
                        input_hash=receipt["messages_hash"],
                    )
                )
    require(("native", "plain") in batches, "need BF16 comparison")
    aggregated = [summary(batch, batches["native", "plain"]) for batch in batches.values()]
    for name, rows in [
        ("trials.csv", trials),
        ("summary.csv", aggregated),
        ("failures.csv", rejected),
        ("tool_comparison.csv", compare_calls(calls)),
    ]:
        target = root / name
        body = table(rows) if rows else ""
        if verify:
            require(target.read_text() == body, "stale " + str(target))
        else:
            target.write_text(body)
    print(
        len(trials),
        "tasks,",
        sum(r["task_ok"] for r in trials),
        "passed,",
        sum(r["attempted"] for r in trials),
        "HTTP requests",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/agent-kv/chain"))
    action = p.add_mutually_exclusive_group()
    action.add_argument("--pack", type=Path, nargs="+")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pack:
        for folder in args.pack:
            compress(folder, args.root)
    else:
        build(args.root, args.verify)
