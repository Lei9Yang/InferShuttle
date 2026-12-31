"""Check overlapped requests by request ID, reconstruct CPU movement and compare batches."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from agent_kv.layout import storage
from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL

from .audit import load_run, require, restore
from .parallel import RETURNS, WAVES, schedule, validate
from .workload import BLOCK, Task, parse_call


def check_batch(ep, events, slots):
    case, mode = ep["case"], ep["mode"]
    q = ep["requests"]
    require(len(q) == 16, "missing generation")
    refs = {r["ref"] for r in q}
    require(len(refs) == 16, "duplicate request reference")
    wave_names = (*WAVES, RETURNS[case])
    active = mode != "plain"
    ends = []
    for i, wave in enumerate(wave_names):
        block = q[i * 4 : i * 4 + 4]
        latest = max(r["submitted_ms"] for r in block)
        earliest = min(r["done_ms"] for r in block)
        require(latest < earliest, "submissions did not overlap")
        require(
            min(r["submitted_ms"] for r in block) >= max(ends, default=0), "wrong wave boundary"
        )
        ends.append(max(r["done_ms"] for r in block))
        if i == 3:
            require(
                ends[2] <= ep["return_at_ms"] <= min(r["submitted_ms"] for r in block),
                "tool time",
            )
        for label, r in zip(wave, block, strict=True):
            task = Task.make(ep["seed"], label)
            require((i, label) == (r["wave"], r["label"]), "wrong agent")
            require(
                0 < r["ttft_ms"] <= r["elapsed_ms"] <= r["done_ms"] - r["submitted_ms"] + 1e-5,
                "request timer",
            )
            require(0 < r["output"] <= 48 and r["computed"] > 0, "invalid generation")
            require(
                r["cpu"] >= 0 and r["gpu"] >= 0 and r["cpu"] % BLOCK == r["gpu"] % BLOCK == 0,
                "KV alignment",
            )
            require(r["gpu"] + r["cpu"] + r["computed"] == r["prompt"], "prefill reconciliation")
            actions = []
            if active:
                if i == 0:
                    actions = ["cpu.retain"]
                elif i == 1 and case == "cancel":
                    actions = ["cpu.release"] * 2
                elif i == 3:
                    actions = ["cpu.release"] * (
                        (2 if case == "mixed" else 0) + int(label in WAVES[0])
                    )
            require(r["actions"] == actions, "cancellation carrier")
            if i < 3:
                require(
                    not r["cpu"] and not r["gpu"] and r["prompt"] == (6176 if i else 8096),
                    "unexpected initial prefix",
                )
                require(
                    r["valid_call"] == (parse_call(r["text"]) == task.call),
                    "invalid call receipt",
                )
            else:
                require(
                    r["eligible"] == (8064 if label in WAVES[0] else 6144)
                    and r["gpu"] + r["cpu"] <= r["eligible"],
                    "invalid resume prefix",
                )
                require(
                    r["expected"] == task.answer
                    and r["answer_ok"] == (r["text"].strip() == task.answer),
                    "answer",
                )
                require(
                    math.isclose(
                        r["return_ttft_ms"], r["submitted_ms"] - ep["return_at_ms"] + r["ttft_ms"]
                    ),
                    "resume clock",
                )
    require(ends[-1] <= ep["episode_ms"], "episode clock")
    if slots == 0:
        require(not events and not any(r["cpu"] for r in q), "GPU baseline")
        return
    by = defaultdict(list)
    for e in events:
        by[e["event"]].append(e)
        if "ref" in e:
            require(e["ref"] in refs, "unknown worker reference")
        if "success" in e:
            require(e["success"], "unsuccessful transfer")
    for key in ("start", "finish"):
        require(Counter(e["ref"] for e in by[key]) == Counter(refs), "missing start or finish")
    starts = {e["ref"]: e for e in by["start"]}
    require(all(starts[r["ref"]]["actions"] == r["actions"] for r in q), "lost worker control")
    require(all(0 <= r["protected"] <= r["resident"] <= slots for r in by["finish"]), "overflow")
    require(by["finish"][-1]["leases"] == 0, "leaked active lease")
    require(max(r["leases"] for r in by["finish"]) == (4 if active else 0), "initial lease count")
    loads = Counter()
    for e in by["load"]:
        loads[e["ref"]] += e["pages"]
    require(all(loads[r["ref"]] * BLOCK == r["cpu"] for r in q), "per-request DMA mismatch")
    for kind, target in (("load", "h2d"), ("store", "d2h")):
        require(
            sum(e["pages"] for e in by[kind]) == sum(e["pages"] for e in by[target]),
            "group DMA mismatch",
        )


def audit(run):
    cfg = run["config"]
    validate(cfg)
    require(
        cfg["model"] == MODEL and cfg["page_bytes"] == BLOCK_BYTES and cfg["vllm"] == "0.35.0",
        "profile",
    )
    backend = cfg["backend"]
    require(backend in ("native", "int8", "fused", "gpu"), "backend")
    slots = size = 0
    groups = []
    if backend == "gpu":
        require(not run["events"] and cfg["cpu_bytes"] == 0, "unexpected connector")
    else:
        slots, size = storage(BLOCK_BYTES, cfg["cpu_bytes"], backend == "int8")
        events = run["events"]
        (cap,) = [e for e in events if e["event"] == "capacity"]
        (worker,) = [e for e in events if e["event"] == "worker"]
        require(
            cap["slots"] == slots
            and cap["slot_bytes"] == size
            and cap["backend"] == worker["backend"] == backend
            and worker["arena_bytes"] == size * slots
            and worker["layout"] == [[cfg["gpu_blocks"], 262144]] * 2,
            "allocation",
        )
        for e in events:
            if e["event"] == "reset":
                groups.append([])
            elif groups:
                if e["event"] in ("h2d", "d2h"):
                    require(e["bytes"] == e["pages"] * size, "page bytes")
                groups[-1].append(e)
        require(len(groups) == 1 + len(run["episodes"]), "missing warmup or batch")
        groups = groups[1:]
    results = []
    for idx, (ep, plan) in enumerate(zip(run["episodes"], schedule(cfg), strict=True)):
        require((ep["repeat"], ep["case"], ep["mode"], ep["seed"]) == plan, "batch order")
        events = groups[idx] if groups else []
        check_batch(ep, events, slots)
        q = ep["requests"]
        follow = q[-4:]
        valid = {r["label"]: r["valid_call"] for r in q[:12]}
        results.append(
            dict(
                backend=backend,
                mode=ep["mode"],
                case=ep["case"],
                repeat=ep["repeat"],
                calls_ok=sum(valid.values()),
                answers_ok=sum(r["answer_ok"] for r in follow),
                task_ok=sum(r["answer_ok"] and valid[r["label"]] for r in follow),
                batch_ms=ep["episode_ms"],
                resume_ms=ep["episode_ms"] - ep["return_at_ms"],
                gpu=sum(r["gpu"] for r in follow),
                cpu=sum(r["cpu"] for r in follow),
                computed=sum(r["computed"] for r in follow),
                skipped=sum(e["pages"] for e in events if e["event"] == "skip"),
                write_mib=sum(e["bytes"] for e in events if e["event"] == "d2h") / 2**20,
                read_mib=sum(e["bytes"] for e in events if e["event"] == "h2d") / 2**20,
                **{f"first_ms_{i + 1}": r["return_ttft_ms"] for i, r in enumerate(follow)},
                requests=q,
            )
        )
    return results


def compress(folder, root):
    run = load_run(folder)
    rows = audit(run)
    path = root / (run["config"]["backend"] + ".json.gz")
    root.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(run, allow_nan=False, separators=(",", ":")).encode(), mtime=0
            )
        )
    require(restore(path) == run, "incomplete archive")
    print(
        path,
        len(rows),
        "batches,",
        sum(r["task_ok"] for r in rows),
        "/",
        len(rows) * 4,
        "tasks passed",
    )


def aggregate(batch, base):
    rows = [r for b in batch for r in b["requests"]]
    follow = [r for r in rows if r["wave"] == 3]
    background = [r for r in rows if r["wave"] in (1, 2)]
    item = batch[0]
    result = {k: item[k] for k in ("case", "backend", "mode")}
    ratios = []
    different = 0
    for b, lru in zip(batch, base, strict=True):
        require((b["case"], b["repeat"]) == (lru["case"], lru["repeat"]), "unpaired batches")
        for r, x in zip(b["requests"], lru["requests"], strict=True):
            require(r["prompt_hash"] == x["prompt_hash"], "different prompts")
            different += int(r["output_hash"] != x["output_hash"])
        ratios.append((b["batch_ms"] / lru["batch_ms"] - 1) * 100)
    result.update(
        batches=len(batch),
        requests=len(rows),
        tasks=len(follow),
        changed_outputs=different,
        batch_change_pct=median(ratios),
        wins=sum(p < 0 for p in ratios),
        active_rps=len(rows) * 1000 / sum(b["batch_ms"] for b in batch),
        first_ms_p50=median(r["return_ttft_ms"] for r in follow),
        first_ms_p95=p95(r["return_ttft_ms"] for r in follow),
        foreground_p95=p95(r["return_ttft_ms"] for r in follow if r["label"] in WAVES[0]),
        other_p95=p95(r["return_ttft_ms"] for r in follow if r["label"] not in WAVES[0]),
        competing_ttft_p95=p95(r["ttft_ms"] for r in background),
    )
    for key in ("calls_ok", "answers_ok", "task_ok"):
        result[key] = sum(b[key] for b in batch)
    for key in (
        "batch_ms",
        "resume_ms",
        "gpu",
        "cpu",
        "computed",
        "skipped",
        "read_mib",
        "write_mib",
    ):
        result[key + "_p50"] = median(b[key] for b in batch)
    return result


def build(root, verify=False):
    groups = defaultdict(list)
    trials = []
    profile = None
    for path in sorted(root.glob("*.json.gz")):
        run = restore(path)
        cfg = run["config"]
        common = tuple(
            cfg[k]
            for k in ("cases", "repeats", "first", "gpu_blocks", "reserve_fraction", "seed")
        )
        if profile is None:
            profile = common
        require(profile == common and path.stem == cfg["backend"] + ".json", "profile mismatch")
        require(
            cfg["cpu_bytes"] == (0 if cfg["backend"] == "gpu" else 8_000_000_000), "CPU budget"
        )
        for b in audit(run):
            groups[b["case"], b["backend"], b["mode"]].append(b)
            trials.append({k: v for k, v in b.items() if k != "requests"})
    require(groups, "empty suite")
    rows = [aggregate(batch, groups[c, "native", "plain"]) for (c, _, _), batch in groups.items()]
    for name, records in [("summary.csv", rows), ("batches.csv", trials)]:
        path = root / name
        if verify:
            require(path.read_text() == table(records), "stale " + str(path))
        else:
            path.write_text(table(records))
    print(
        len(trials),
        "batches",
        len(trials) * 16,
        "requests",
        sum(r["task_ok"] for r in trials),
        "/",
        len(trials) * 4,
        "tasks passed",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/agent-kv/parallel"))
    action = p.add_mutually_exclusive_group()
    action.add_argument("--pack", type=Path, nargs="+")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pack:
        for folder in args.pack:
            compress(folder, args.root)
    else:
        build(args.root, args.verify)
