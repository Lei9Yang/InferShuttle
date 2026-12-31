"""Join serial SSE receipts to signed controls, prefill counts and worker transfers."""

import gzip
import itertools
import json
from collections import Counter

from agent_kv.layout import storage
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL

from .audit import read_rows, require, restore
from .workload import BLOCK, Task, parse_call


def archive_http(folder, target, *, validator=None):
    trial = dict(
        config=json.loads((folder / "config.json").read_text()),
        receipts=read_rows(folder / "requests.jsonl"),
        events=read_rows(folder / "events.jsonl"),
    )
    rows = (validator or audit_http)(trial)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes(
        gzip.compress(json.dumps(trial, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    )
    require(restore(target) == trial, "archived HTTP trace differs")
    return rows


def verified_requests(trial):
    """These tests send one request at a time. Do not join concurrent requests by order."""
    cfg, receipts, events = (trial[k] for k in ("config", "receipts", "events"))
    backend = cfg["backend"]
    require(cfg["model"] == MODEL and cfg["gpu_blocks"] == 136, "HTTP profile mismatch")
    require(backend in ("gpu", "native", "fused", "int8"), "unknown HTTP backend")
    bridge = [e for e in events if e["event"] == "bridge"]
    prefill = [e for e in events if e["event"] == "prefill"]
    require(0 < len(receipts) == len(bridge) == len(prefill), "missing HTTP or worker events")
    require(len({r["request"] for r in receipts}) == len(receipts), "duplicate request")
    require(len({p["ref"] for p in prefill}) == len(receipts), "duplicate worker ref")
    loads = Counter()
    for e in events:
        if e["event"] == "load":
            loads[e["ref"]] += e["pages"]
    if backend != "gpu":
        slots, slot_bytes = storage(BLOCK_BYTES, cfg["cpu_bytes"], backend == "int8")
        (cap,) = [e for e in events if e["event"] == "capacity"]
        (worker,) = [e for e in events if e["event"] == "worker"]
        require(
            cap["slots"] == slots
            and cap["slot_bytes"] == slot_bytes
            and worker["arena_bytes"] == slots * slot_bytes
            and worker["backend"] == cap["backend"] == backend
            and cap["blocks_per_slot"] == worker["groups"] == 1
            and worker["tensors"] == 36
            and worker["layout"] == [[cfg["gpu_blocks"], 262144]] * 2,
            "HTTP tier allocation",
        )
        starts = [e for e in events if e["event"] == "start"]
        require(
            [e["ref"] for e in starts] == [e["ref"] for e in prefill],
            "CPU manager missing request",
        )
        ends = [e for e in events if e["event"] == "finish"]
        finishes = {e["ref"]: e for e in ends}
        require(len(ends) == len(finishes) == len(receipts), "unfinished requests")
        require(
            set(finishes) == {p["ref"] for p in prefill} and set(loads) <= finishes.keys(),
            "unknown request",
        )
        require(
            all(0 <= e["protected"] <= e["resident"] <= slots for e in ends), "HTTP CPU capacity"
        )
        moves = [e for e in events if e["event"] in ("h2d", "d2h")]
        require(
            all(
                e["success"] and e["bytes"] == slot_bytes * e["pages"] and e["seconds"] >= 0
                for e in moves
            ),
            "HTTP KV DMA",
        )
        require(
            sum(loads.values()) == sum(e["pages"] for e in moves if e["event"] == "h2d"),
            "HTTP load count",
        )
        stores = [e for e in events if e["event"] == "store"]
        require(
            all(e["success"] and e["ref"] in finishes for e in stores)
            and sum(e["pages"] for e in stores)
            == sum(e["pages"] for e in moves if e["event"] == "d2h"),
            "HTTP store count",
        )
    else:
        slots = slot_bytes = 0
        require(
            not loads
            and cfg["cpu_bytes"] == 0
            and all(e["event"] in ("prefill", "bridge") for e in events),
            "unexpected GPU-only transfer",
        )
    rows = []
    for n, (r, b, p) in enumerate(zip(receipts, bridge, prefill, strict=True)):
        require(b["request"] == r["request"] and b["session_forwarded"], "session not forwarded")
        require(
            r["deployment"] == "cluster-b" and r["prompt"] == p["prompt"],
            "wrong model or length",
        )
        require(
            0 < r["ttft_ms"] <= r["elapsed_ms"]
            and r["output"] > 0
            and r["ttft_ms"] <= r["return_ttft_ms"],
            "HTTP timing",
        )
        require(r["prompt"] == p["gpu"] + p["cpu"] + p["computed"], "HTTP prefill")
        require(
            p["computed"] > 0
            and p["gpu"] >= 0
            and p["gpu"] % BLOCK == 0
            and p["cpu"] == loads[p["ref"]] * BLOCK,
            "HTTP DMA does not match cache hits",
        )
        if r["text"].strip().startswith("<tool_call>"):
            require(parse_call(r["text"]) == r["call"], "incorrect tool parsing")
        leases = 0
        if backend != "gpu":
            require(starts[n]["actions"] == b["actions"], "control missing at CPU")
            leases = finishes[p["ref"]]["leases"]
        rows.append(
            dict(
                **r,
                ref=p["ref"],
                gpu=p["gpu"],
                cpu=p["cpu"],
                computed=p["computed"],
                actions=b["actions"],
                index=b["index"],
                leases=leases,
            )
        )
    return rows, slots, slot_bytes


def order(cfg):
    orders = list(itertools.permutations(("plain", "lease", "reserve")))
    for i in range(-1, cfg["repeats"]):
        for mode in ("plain",) if cfg["backend"] == "gpu" else orders[i % 6]:
            yield i + 1, mode


def audit_http(trial):
    cfg = trial["config"]
    require(not cfg.get("chain"), "use chain_report for multi-turn tasks")
    requests, slots, slot_bytes = verified_requests(trial)
    rows = []
    n = 0
    for repeat, mode in order(cfg):
        q = requests[n : n + 4]
        require(len(q) == 4, "incomplete HTTP task")
        task = Task.make(756310 + repeat, "A")
        for step, r in enumerate(q):
            require(
                (r["repeat"], r["mode"], r["step"]) == (repeat, mode, step), "HTTP trace order"
            )
            actions = []
            if mode != "plain" and step in (0, 3):
                actions = ["cpu.retain" if step == 0 else "cpu.release"]
            require(
                r["actions"] == actions and r["index"] == (2 if step == 3 else 1),
                "no turn control",
            )
            if step == 0:
                require(r["leases"] == int(mode != "plain"), "missing or unexpected grant")
                require(r["ok"] == (r["call"] == task.call), "tool receipt differs")
            if step < 3:
                require(r["gpu"] == r["cpu"] == 0, "cross-episode cache hit")
            if step == 3:
                require(r["leases"] == 0, "expected release")
                require(
                    r["expected"] == task.answer
                    and r["ok"] == (r["text"].strip() == task.answer),
                    "task mismatch",
                )
            r["phase"] = ("open", "background", "background", "resume")[step]
        n += 4
        if repeat:
            rows.append(
                dict(
                    backend=cfg["backend"],
                    mode=mode,
                    case="http",
                    repeat=repeat,
                    requests=q,
                    return_ttft_ms=q[-1]["return_ttft_ms"],
                    episode_ms=q[-1]["episode_ms"],
                    slots=slots,
                    slot_bytes=slot_bytes,
                    arena_bytes=slots * slot_bytes,
                    read_bytes=slot_bytes * q[-1]["cpu"] // BLOCK,
                )
            )
    require(n == len(requests), "extra HTTP requests")
    return rows
