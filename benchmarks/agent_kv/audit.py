"""Reconcile per-request prefill, CPU manager and CUDA worker observations."""

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from agent_kv.layout import storage
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL

from .trials import CASES, plans
from .workload import BLOCK, Task, parse_call


def read_rows(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def load_run(folder):
    return dict(
        config=json.loads((folder / "config.json").read_text()),
        episodes=read_rows(folder / "episodes.jsonl"),
        events=read_rows(folder / "events.jsonl") if (folder / "events.jsonl").exists() else [],
    )


def archive(folder, target):
    if target.exists():
        raise FileExistsError(target)
    run = load_run(folder)
    rows = audit(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(run, allow_nan=False, separators=(",", ":")).encode()
    target.write_bytes(gzip.compress(data, mtime=0))
    if restore(target) != run:
        raise ValueError("Round-trip of raw results failed")
    return rows


def restore(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def require(test, why):
    if not test:
        raise ValueError(why)


def check_requests(ep):
    q = ep["requests"]
    case = ep["case"]
    target = "B" if case in ("cancel", "wrong") else "A"
    pages = (126, *CASES[case])
    require(len(q) == len(pages) + 1, "missing requests")
    for i, r in enumerate(q):
        require(r["gpu"] + r["cpu"] + r["computed"] == r["prompt"], "prefill accounting")
        require(0 <= r["gpu"] and 0 <= r["cpu"] and 0 < r["computed"], "impossible token counts")
        require(r["gpu"] % BLOCK == 0 and r["cpu"] % BLOCK == 0, "noncontiguous block length")
        require(0 < r["ttft_ms"] <= r["elapsed_ms"] and r["output"] > 0, "incomplete generation")
        if i < len(pages):
            name = chr(ord("A") + i)
            require(r["label"] == name and r["prompt"] == pages[i] * BLOCK + 32, "wrong prompt")
            require(r["gpu"] == r["cpu"] == 0, "unintended prior prefix")
            task = Task.make(ep["seed"], name)
            if name in ("A", target):
                require(
                    r["phase"] == "open"
                    and r["valid_call"] == (parse_call(r["text"]) == task.call),
                    "tool receipt",
                )
            else:
                require(
                    r["phase"] == "background" and r["output"] <= (1 if case == "burst" else 16),
                    "interference request",
                )
    r = q[-1]
    task = Task.make(ep["seed"], target)
    require(r["label"] == target and r["phase"] == "resume", "wrong returning agent")
    require(
        r["expected"] == task.answer and r["answer_ok"] == (r["text"].strip() == task.answer),
        "answer",
    )
    require(r["eligible"] == r["common"] // BLOCK * BLOCK, "prefix alignment")
    require(r["gpu"] + r["cpu"] <= r["eligible"], "double-counted or non-prefix reuse")
    require(
        r["eligible"] == (0 if case == "drift" else pages[ord(target) - 65] * BLOCK),
        "template drift",
    )
    require(math.isclose(r["ttft_ms"] + ep["render_ms"], ep["return_ttft_ms"]), "timer")
    require(0 < ep["return_ttft_ms"] <= ep["resume_ms"] <= ep["episode_ms"], "end-to-end timing")


def check_events(ep, events, slot_bytes, slots):
    q = ep["requests"]
    starts = [e for e in events if e["event"] == "start"]
    finishes = [e for e in events if e["event"] == "finish"]
    require([r["ref"] for r in q] == [e["ref"] for e in starts], "manager starts")
    require(
        Counter(r["ref"] for r in q) == Counter(e["ref"] for e in finishes), "manager completions"
    )
    requested = ep["mode"] != "plain"
    expected = [[] for _ in q]
    if requested:
        expected[0] = ["cpu.retain"]
        if ep["case"] != "wrong":
            expected[1 if ep["case"] == "cancel" else -1] = ["cpu.release"]
    require([x["actions"] for x in starts] == expected, "CPU control mismatch")
    if requested:
        require(finishes[0]["leases"] == 1 and finishes[0]["protected"] > 0, "no grant")
    if ep["case"] != "wrong":
        require(starts[-1]["leases"] == 0, "lease leaked after release")
    loads = Counter()
    grouped = defaultdict(list)
    for e in events:
        k = e["event"]
        grouped[k].append(e)
        if k == "load":
            loads[e["ref"]] += e["pages"]
        if k in ("h2d", "d2h", "store"):
            require(e["success"], "transfer failure")
        if k in ("h2d", "d2h"):
            require(e["bytes"] == slot_bytes * e["pages"] and e["seconds"] >= 0, "wrong bytes")
        if k == "finish":
            require(0 <= e["protected"] <= e["resident"] <= slots, "capacity")
    for r in q:
        require(r["cpu"] == loads[r["ref"]] * BLOCK, "CPU transfer not reconciled")

    def sum_of(event, key="pages"):
        return sum(e[key] for e in grouped[event])

    require(
        sum_of("h2d") == sum_of("load") and sum_of("d2h") == sum_of("store"), "worker DMA pages"
    )
    return dict(
        write_bytes=sum_of("d2h", "bytes"),
        read_bytes=sum_of("h2d", "bytes"),
        read_ms=1000 * sum_of("h2d", "seconds"),
        write_ms=1000 * sum_of("d2h", "seconds"),
        evicted=sum_of("evict"),
        skipped=sum_of("skip"),
        peak_slots=max(e["resident"] for e in finishes),
        peak_rss_kib=max((e.get("peak_rss_kib", 0) for e in events), default=0),
        scratch_bytes=max((e.get("scratch_bytes", 0) for e in events), default=0),
    )


def audit(run):
    cfg = run["config"]
    backend = cfg["backend"]
    require(cfg["model"] == MODEL and cfg["page_bytes"] == BLOCK_BYTES, "unexpected model")
    plans_list = list(plans(SimpleNamespace(**cfg)))
    require(len(run["episodes"]) == len(plans_list), "missing trials")
    slots = slot_bytes = 0
    timeline = []
    if backend != "gpu":
        slots, slot_bytes = storage(BLOCK_BYTES, cfg["cpu_bytes"], backend == "int8")
        events = run["events"]
        (cap,) = [e for e in events if e["event"] == "capacity"]
        (worker,) = [e for e in events if e["event"] == "worker"]
        require(
            cap["slots"] == slots
            and cap["slot_bytes"] == slot_bytes
            and cap["blocks_per_slot"] == 1,
            "wrong CPU capacity",
        )
        require(
            worker["arena_bytes"] == slots * slot_bytes and worker["backend"] == backend,
            "allocation",
        )
        require(
            worker["groups"] == 1
            and worker["tensors"] == 36
            and worker["layout"] == [[cfg["gpu_blocks"], 262144]] * 2,
            "unexpected physical KV shape",
        )
        for e in events:
            if e["event"] == "reset":
                timeline.append([])
            elif timeline:
                timeline[-1].append(e)
        require(len(timeline) == 1 + len(plans_list), "missing cache reset")
        timeline = timeline[1:]  # Warmup also has a fresh cache.
    else:
        require(not run["events"] and not cfg["cpu_bytes"], "GPU-only attached to CPU cache")
    result = []
    for index, ((i, case, mode, seed), ep) in enumerate(
        zip(plans_list, run["episodes"], strict=True)
    ):
        require(
            (i + 1, case, mode, seed) == (ep["repeat"], ep["case"], ep["mode"], ep["seed"]),
            "wrong order",
        )
        try:
            check_requests(ep)
            if backend != "gpu":
                transfer = check_events(ep, timeline[index], slot_bytes, slots)
            else:
                require(not any(r["cpu"] for r in ep["requests"]), "GPU baseline used CPU")
                transfer = dict.fromkeys(
                    (
                        "write_bytes",
                        "read_bytes",
                        "read_ms",
                        "write_ms",
                        "evicted",
                        "skipped",
                        "peak_slots",
                        "scratch_bytes",
                    ),
                    0,
                )
                # The GPU-only profile does not attach the observed CPU worker.
                transfer["peak_rss_kib"] = None
        except ValueError as exc:
            raise ValueError(f"{backend} {i + 1} {case} {mode}: {exc}") from exc
        result.append(
            dict(
                backend=backend,
                slots=slots,
                slot_bytes=slot_bytes,
                arena_bytes=slots * slot_bytes,
                **ep,
                **transfer,
            )
        )
    return result
