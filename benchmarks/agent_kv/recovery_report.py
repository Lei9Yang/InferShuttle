"""Compare bounded cold retries with the unmodified INT8 and BF16 three-call runs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table

from .audit import require, restore
from .chain_report import audit_chain, compress


def indexed(run):
    return {(r["mode"], r["repeat"]): r for r in audit_chain(run)}


def trials(root):
    before = indexed(restore(root / "chain/int8.json.gz"))
    reference = indexed(restore(root / "chain/native.json.gz"))
    replay = restore(root / "recovery/int8.json.gz")
    require(
        replay["config"]["backend"] == "int8" and replay["config"]["cold_retry"],
        "wrong recovery profile",
    )
    after = indexed(replay)
    require(before.keys() == reference.keys() == after.keys(), "incomplete comparison")
    rows = defaultdict(list)
    for r in replay["receipts"]:
        rows[r["mode"], r["repeat"]].append(r)
    data = []
    for key, trial in sorted(after.items()):
        ref = reference[key]
        orig = before[key]
        raw = rows[key]
        clean = [r for r in raw if r["phase"] != "rejected"]
        reruns = [r for r in raw if r.get("cold_retry")]
        require(len(reruns) <= 1, "more than one retry")
        retried = bool(reruns)
        require(
            orig["hashes"][0] == ref["hashes"][0] == trial["hashes"][0],
            "initial context mismatch",
        )
        same_history = tuple(r["messages_hash"] for r in clean) == ref["hashes"]
        if trial["task_ok"]:
            require(same_history, "success via altered history")
        rejected = next((r for r in raw if r["phase"] == "rejected"), None)
        if retried:
            retry = reruns[0]
            index = rejected["step"]
            repeat_error = orig["outputs"][: index + 1] == trial["outputs"][: index + 1]
        else:
            repeat_error = None
        data.append(
            dict(
                mode=key[0],
                repeat=key[1],
                baseline_ok=orig["task_ok"],
                task_ok=trial["task_ok"],
                attempted=trial["attempted"],
                calls=trial["calls"],
                valid_calls=trial["valid_calls"],
                retried=int(retried),
                same_before_rejection=repeat_error,
                same_history_as_native=int(same_history),
                stage=rejected["stage"] if retried else None,
                reason=rejected["reason"] if retried else None,
                rejected_text=rejected["text"] if retried else None,
                retry_text=retry["text"] if retried else None,
                recomputed=retry["prompt"] if retried else 0,
                retry_ms=retry["elapsed_ms"] if retried else None,
                retry_first_ms=retry["return_ttft_ms"] if retried else None,
                episode_ms=trial["episode_ms"],
                baseline_ms=orig["episode_ms"],
                native_ms=ref["episode_ms"],
                return_sum_ms=trial["return_sum_ms"],
            )
        )
    return data


def summary(rows, mode):
    done = [r for r in rows if r["task_ok"]]
    prior = [r for r in rows if r["baseline_ok"]]
    redo = [r for r in rows if r["retried"]]
    matched = [r for r in rows if r["baseline_ok"] and r["task_ok"]]
    changes = [100 * (r["episode_ms"] / r["baseline_ms"] - 1) for r in matched]
    return dict(
        mode=mode,
        n=len(rows),
        before_ok=len(prior),
        task_ok=len(done),
        retried=len(redo),
        rejected_as_before=sum(r["same_before_rejection"] for r in redo),
        rescued=sum(not r["baseline_ok"] and r["task_ok"] and r["retried"] for r in rows),
        lost=sum(r["baseline_ok"] and not r["task_ok"] for r in rows),
        extra_prefill=sum(r["recomputed"] for r in redo),
        matched=len(matched),
        matched_change_pct=median(changes) if changes else None,
        retry_p50=median(r["retry_ms"] for r in redo) if redo else None,
        retry_p95=p95(r["retry_ms"] for r in redo),
        baseline_success_p95=p95(r["baseline_ms"] for r in prior),
        success_p95=p95(r["episode_ms"] for r in done),
        native_p95=p95(r["native_ms"] for r in rows),
        return_sum_p95=p95(r["return_sum_ms"] for r in done),
    )


def build(root, verify=False):
    data = trials(root)
    summaries = [
        summary([r for r in data if r["mode"] == mode], mode)
        for mode in ("plain", "lease", "reserve")
    ]
    summaries.append(summary(data, "all"))
    for file, records in (("trials.csv", data), ("summary.csv", summaries)):
        path = root / "recovery" / file
        if verify:
            require(path.read_text() == table(records), "stale " + str(path))
        else:
            path.write_text(table(records))
    print(table(summaries), end="")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.pack:
        if args.verify:
            parser.error("cannot pack during verification")
        compress(args.pack, args.root / "recovery")
    build(args.root, args.verify)
