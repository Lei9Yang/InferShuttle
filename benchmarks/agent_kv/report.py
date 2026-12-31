"""Archive the raw traces or rebuild the paired tables without a GPU."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table

from .audit import archive, audit, require, restore
from .http_audit import archive_http, audit_http
from .trials import CASES

BACKENDS = ("gpu", "native", "fused", "int8")
MODES = ("plain", "lease", "reserve")
SCENARIOS = (*CASES, "http")


def compress(folder, root):
    cfg = json.loads((folder / "config.json").read_text())
    name = cfg["backend"]
    http = (folder / "requests.jsonl").is_file()
    path = (
        root / "raw" / (f"http-{name}.json.gz" if http else f"{name}-{cfg['first']:02d}.json.gz")
    )
    records = (archive_http if http else archive)(folder, path)
    print(path, len(records), "audited tool loops")
    return records


def summarise_trial(r):
    q = r["requests"]
    final = q[-1]
    http = r["case"] == "http"
    calls = [req.get("valid_call", req.get("ok")) for req in q if req["phase"] == "open"]
    answer_ok = final["ok"] if http else final["answer_ok"]
    return dict(
        case=r["case"],
        backend=r["backend"],
        mode=r["mode"],
        repeat=r["repeat"],
        attempted=len(q),
        calls=len(calls),
        valid_calls=sum(calls),
        answer_ok=int(answer_ok),
        task_ok=int(answer_ok and all(calls)),
        prompt=final["prompt"],
        output=final["output"],
        output_total=sum(req["output"] for req in q),
        eligible=final.get("eligible"),
        gpu=final["gpu"],
        cpu=final["cpu"],
        computed=final["computed"],
        first_ms=r["return_ttft_ms"],
        ttft_ms=final["ttft_ms"],
        elapsed_ms=final["elapsed_ms"],
        episode_ms=r["episode_ms"],
        wait_ms=r.get("wait_ms"),
        open_ms=q[0]["elapsed_ms"],
        interference_ms=sum(t["elapsed_ms"] for t in q[1:-1]),
        read_mib=r["read_bytes"] / 2**20,
        write_mib=r["write_bytes"] / 2**20 if not http else None,
        slots=r["slots"],
        slot_bytes=r["slot_bytes"],
        arena_bytes=r["arena_bytes"],
        **{
            k: r.get(k)
            for k in (
                "read_ms",
                "write_ms",
                "peak_slots",
                "skipped",
                "evicted",
                "peak_rss_kib",
                "scratch_bytes",
            )
        },
    )


def aggregate(samples):
    rows = [summarise_trial(r) for r in samples]
    out = {
        k: rows[0][k] for k in ("case", "backend", "mode", "slot_bytes", "slots", "arena_bytes")
    }
    out["n"] = len(rows)
    for key in ("attempted", "calls", "valid_calls", "answer_ok", "task_ok", "output_total"):
        out[key] = sum(r[key] for r in rows)
    for field in (
        "prompt",
        "eligible",
        "gpu",
        "cpu",
        "computed",
        "first_ms",
        "ttft_ms",
        "elapsed_ms",
        "episode_ms",
        "wait_ms",
        "open_ms",
        "interference_ms",
        "read_mib",
        "write_mib",
        "read_ms",
        "write_ms",
        "skipped",
        "evicted",
    ):
        values = [r[field] for r in rows if r[field] is not None]
        out[field + "_p50"] = median(values) if values else None
        if field.endswith("_ms"):
            out[field + "_p95"] = p95(values)
            out[field + "_mean"] = mean(values) if values else None
    for field in ("peak_slots", "peak_rss_kib", "scratch_bytes"):
        out[field] = max((r[field] for r in rows if r[field] is not None), default=None)
    background = [t for r in samples for t in r["requests"] if t["phase"] == "background"]
    out["background_n"] = len(background)
    out["background_ttft_p95"] = p95(r["ttft_ms"] for r in background)
    out["background_full_p95"] = p95(r["elapsed_ms"] for r in background)
    out["cache_split"] = json.dumps(
        dict(Counter(f"{r['gpu']}/{r['cpu']}/{r['computed']}" for r in rows)),
        sort_keys=True,
        separators=(",", ":"),
    )
    return out


def paired(items, baseline):
    a, b = items[0], baseline[0]
    require(a["case"] == b["case"], "case mismatch")
    pairs = list(zip(items, baseline, strict=True))
    out = dict(
        case=a["case"],
        backend=a["backend"],
        mode=a["mode"],
        reference=b["backend"] + "-" + b["mode"],
        n=len(pairs),
    )
    for x, y in pairs:
        require(x["repeat"] == y["repeat"], "unpaired repeats")
        key = "messages_hash" if x["case"] == "http" else "prompt_hash"
        require(
            [t[key] for t in x["requests"]] == [t[key] for t in y["requests"]],
            "unmatched inputs across strategies",
        )

    def outputs(r):
        return [(t.get("output_hash", t["text"]), t["output"]) for t in r["requests"]]

    out["changed_outputs"] = sum(outputs(x) != outputs(y) for x, y in pairs)
    out["changed_answers"] = sum(outputs(x)[-1] != outputs(y)[-1] for x, y in pairs)
    for key in ("return_ttft_ms", "episode_ms"):
        changes = [(x[key] / y[key] - 1) * 100 for x, y in pairs]
        out[key + "_wins"] = sum(d < 0 for d in changes)
        out[key + "_paired_median_pct"] = median(changes)
        out[key + "_p95_pct"] = (
            p95(x[key] for x in items) / p95(y[key] for y in baseline) - 1
        ) * 100
    return out


def quality(rows):
    """Keep repeated mode failures in the task count, deduplicate prompts separately."""
    reference = {}
    for r in rows:
        if r["backend"] == "native":
            reference[r["case"], r["repeat"], r["mode"]] = r
    groups = defaultdict(list)
    for r in rows:
        groups["http" if r["case"] == "http" else "direct", r["backend"]].append(r)
    stats = []
    failures = []
    for (suite, backend), batch in sorted(groups.items()):
        inputs = set()
        bad = set()
        tasks = answers = valid_calls = calls = changed = 0
        for r in sorted(batch, key=lambda r: (r["case"], r["repeat"], r["mode"])):
            t = summarise_trial(r)
            final = r["requests"][-1]
            ref = reference[r["case"], r["repeat"], r["mode"]]["requests"][-1]
            key = "messages_hash" if suite == "http" else "prompt_hash"
            require(final[key] == ref[key], "quality reference mismatch")
            inputs.add(final[key])
            answers += t["answer_ok"]
            tasks += t["task_ok"]
            valid_calls += t["valid_calls"]
            calls += t["calls"]
            changed += int(final["text"] != ref["text"])
            if not t["task_ok"]:
                bad.add(final[key])
                failures.append(
                    dict(
                        suite=suite,
                        case=r["case"],
                        backend=backend,
                        mode=r["mode"],
                        repeat=r["repeat"],
                        input_hash=final[key],
                        valid_calls=t["valid_calls"],
                        calls=t["calls"],
                        cpu=t["cpu"],
                        gpu=t["gpu"],
                        computed=t["computed"],
                        expected=final["expected"],
                        answer=final["text"].strip(),
                        native_answer=ref["text"].strip(),
                        native_cpu=ref["cpu"],
                        native_gpu=ref["gpu"],
                    )
                )
        stats.append(
            dict(
                suite=suite,
                backend=backend,
                tasks=len(batch),
                task_ok=tasks,
                calls=calls,
                valid_calls=valid_calls,
                answer_ok=answers,
                unique_inputs=len(inputs),
                inputs_with_any_failure=len(bad),
                different_text_vs_native=changed,
            )
        )
    return stats, failures


def compare(rows, rounds):
    by = defaultdict(list)
    for r in rows:
        by[r["case"], r["backend"], r["mode"]].append(r)
    arms = [
        (backend, mode)
        for backend in BACKENDS
        for mode in (("plain",) if backend == "gpu" else MODES)
    ]
    require(
        set(by) == {(case, *arm) for case in SCENARIOS for arm in arms}, "missing configurations"
    )
    for values in by.values():
        values.sort(key=lambda item: item["repeat"])
        require(
            [r["repeat"] for r in values] == list(range(1, rounds + 1)),
            "incomplete paired sample",
        )
    summary = []
    comparisons = []
    trials = []
    for case in SCENARIOS:
        gpu = by[case, "gpu", "plain"]
        for backend, mode in arms:
            group = by[case, backend, mode]
            summary.append(aggregate(group))
            trials.extend(summarise_trial(r) for r in group)
            bases = [
                gpu,
                by[case, "native", "plain"],
                by[case, backend, "plain"],
                by[case, "native", mode],
            ]
            if mode == "reserve":
                bases.append(by[case, backend, "lease"])
            seen = set()
            for base in bases:
                if base is not group and id(base) not in seen:
                    comparisons.append(paired(group, base))
                    seen.add(id(base))
    stats, failures = quality(rows)
    return {
        "quality.csv": table(stats),
        "failures.csv": table(failures) if failures else "",
        "summary.csv": table(summary),
        "paired.csv": table(comparisons),
        "trials.csv": table(trials),
        "summary.json": json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
    }


def build(root, rounds=24, verify=False):
    records = []
    for path in sorted((root / "raw").glob("*.json.gz")):
        run = restore(path)
        cfg = run["config"]
        require(
            cfg["cpu_bytes"] == (0 if cfg["backend"] == "gpu" else 2_000_000_000)
            and cfg["gpu_blocks"] == 136
            and cfg["reserve_fraction"] == 0.6,
            "unexpected budgets",
        )
        if path.name.startswith("http-"):
            records.extend(audit_http(run))
        else:
            require(cfg["vllm"] == "0.35.0" and cfg["seed"] == 7123, "version or seed")
            records.extend(audit(run))
    for file, body in compare(records, rounds).items():
        path = root / file
        if verify:
            require(body == path.read_text(), f"{path} is stale")
        else:
            path.write_text(body)
    print(
        len(records), "episodes,", sum(len(r["requests"]) for r in records), "inference requests"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    p.add_argument("--rounds", type=int, default=24)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--pack", type=Path, nargs="+")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pack:
        for source in args.pack:
            compress(source, args.root)
    else:
        build(args.root, args.rounds, args.verify)
