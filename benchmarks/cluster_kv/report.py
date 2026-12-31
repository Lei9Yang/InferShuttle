"""Rebuild public data from redacted serial replay receipts. No runtime GPU imports."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.agent_kv.audit import read_rows, require, restore
from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA

from .experiment import schedule
from .measure import diff, reconciled


def read(folder):
    return dict(
        config=json.loads((folder / "config.json").read_text()),
        episodes=read_rows(folder / "episodes.jsonl"),
        events=read_rows(folder / "events.jsonl"),
        totals=json.loads((folder / "totals.json").read_text()),
    )


def key(e):
    return e["case"], e["repeat"], e["mode"]


def clean(state):
    require(
        state["leases"] == [0, 0]
        and not (state["pending"] or state["revoking"] or state["sessions"]),
        "dangling lease or operation",
    )


def verify_row(r, control, prefill, cfg):
    require(
        control["request"] == r["request"] and control["index"] == r["index"], "bridge mismatch"
    )
    require(control["actions"] == (["cpu.retain"] if r["retain"] else []), "wrong signed control")
    require(r["rank"] in (0, 1) and r["requested"] in (None, r["rank"]), "DP pin mismatch")
    require(r["ref"] == prefill["ref"] and r["prompt"] == prefill["prompt"], "prefill identity")
    require(prefill["gpu"] + prefill["cpu"] + prefill["computed"] == r["prompt"], "prefill total")
    require(r["loaded"] * cfg["block"] == prefill["cpu"], "CPU loads vs external tokens")
    require(
        0 <= r["promoted"] <= r["loaded"] and r["skipped"] >= 0 and r["fetch"] >= 0,
        "bad page counts",
    )
    require(
        0 <= r["usable"] <= r["resident"] <= cfg["engines"][r["rank"]]["slots"], "lease capacity"
    )
    require(
        not r["writing"] and not r["state"]["revoking"] and not r["state"]["pending"],
        "pending I/O",
    )
    lease_fetch = r.get("lease_fetch", 0)
    require(type(lease_fetch) is int and lease_fetch >= 0, "invalid lookup size")
    if lease_fetch:
        require(
            cfg.get("lease_fetch") is True
            and r["fetch"] == lease_fetch <= 1024
            and r["index"] > 1
            and r["role"] == "main"
            and r["source"] == 1 - r["rank"],
            "invalid lease fetch",
        )
    if r["role"] == "isolation":
        require(prefill["gpu"] == prefill["cpu"] == r["promoted"] == 0, "cross-tenant cache hit")
    if r["role"] != "noise":
        answer = r["call"] if isinstance(r["expected"], dict) else r["text"].strip()
        require(r["ok"] == (answer == r["expected"]), "tool or answer validation")
    if not r["committed"]:
        require(r["rejected"] in ("injected", "validation") and not r["acquired"], "abort")
    else:
        require(r["ok"] is not False, "incorrect tool execution")
    if r["acquired"]:
        require(r["retain"] and r["usable"] and r["owner"] == r["rank"], "missing grant")
    for name in ("ttft_ms", "return_ttft_ms", "elapsed_ms", "commit_ms", "begin_ms"):
        require(math.isfinite(r[name]) and r[name] >= 0, "invalid time")
    require(
        0 < r["ttft_ms"] <= r["elapsed_ms"] and r["return_ttft_ms"] >= r["ttft_ms"], "timer order"
    )


def verify_episode(e, cfg):
    rows = e["rows"]
    clean(e["final"])
    require(e["start"] == (max(e["repeat"], 1) - 1) % 2, "direction")
    main = [r for r in rows if r["role"] == "main" and r.get("rejected") != "injected"]
    require(main and main[0]["rank"] == e["start"], "source")
    require([r["stage"] for r in main] == list(range(len(main))), "stage gaps")
    require(
        e["ok"] == all(r["ok"] is not False for r in rows if r.get("rejected") != "injected"),
        "quality",
    )
    require(
        e["executed"] == e["jobs"][: len(e["executed"])]
        and len(e["executed"]) == len(set(e["executed"])),
        "duplicate or wrong tool dispatch",
    )
    prev = None
    for r in rows:
        if r["role"] == "main":
            require(r["source"] == prev, "owner chain")
            if r.get("lease_fetch"):
                require(e["mode"] != "plain" and prev is not None, "lookup without lease")
                if e["case"] == "pressure":
                    probe = rows[-2]["after_noise"]
                    require(probe["alive"] and r["lease_fetch"] <= probe["usable"], "bad prefix")
            if r.get("rejected") == "injected":
                require(r["preserved"] and r["owner"] == prev, "failed rollback")
            if e["mode"] == "plain":
                require(not r["retain"] and r["owner"] is None, "unexpected baseline lease")
            prev = r["owner"]
        require(
            r["state"]["leases"] == [int(prev == i) for i in range(2)],
            "wrong replica holds lease",
        )
        if "after_noise" in r:
            s = r["after_noise"]
            require(
                s["reachable"] and s["rank"] == prev and 0 <= s["usable"] <= s["resident"],
                "source probe",
            )
            if not s["alive"] or not s["usable"]:
                prev = None
        if r.get("expired"):
            require(r["expired"]["leases"] == [0, 0], "expiry")
            prev = None
    if not e["ok"]:
        return
    if e["case"] in ("isolate", "cancel"):
        require(not e["executed"] and len(main) == 1, "unexpected tool after cancellation")
        if e["case"] == "isolate":
            require(
                len(rows) == 2
                and rows[-1]["messages_hash"] == main[0]["messages_hash"]
                and rows[-1]["role"] == "isolation",
                "different isolation prompt",
            )
        return
    require(
        e["executed"] == e["jobs"] and len(main) == len(e["jobs"]) + 1,
        "missing tool or final answer",
    )
    require(
        sum(r["role"] == "noise" for r in rows)
        == (cfg["noise"] if e["case"] == "pressure" else 0),
        "wrong interference count",
    )
    for i, r in enumerate(main):
        desired = e["start"] if i % 2 == 0 or e["case"] == "local" else 1 - e["start"]
        if e["case"] == "auto" and i:
            desired = None
        require(r["requested"] == desired, "pin schedule")
    if e["case"] == "rollback":
        denied = [r for r in rows if r.get("rejected") == "injected"]
        require(
            len(denied) == 1
            and denied[0]["messages_hash"] == main[1]["messages_hash"]
            and denied[0]["index"] == main[1]["index"],
            "rollback changed history",
        )
    if e["case"] == "bounce" and main[1]["owner"] is not None:
        require(main[1]["renewed"], "renewal after switch")


def audit(data):
    cfg = data["config"]
    episodes = data["episodes"]
    events = data["events"]
    totals = data["totals"]
    require(
        cfg["model"] == MODEL
        and cfg["tokenizer_sha256"] == TOKENIZER_SHA
        and cfg["block"] == 64
        and cfg["block_bytes"] == BLOCK_BYTES,
        "model profile",
    )
    require([e["rank"] for e in cfg["engines"]] == [0, 1], "two ranks required")
    require(
        [key(e) for e in episodes] == list(schedule(cfg["cases"], cfg["rounds"])),
        "unbalanced matrix",
    )
    flat = [r for e in episodes for r in e["rows"]]
    signed = [x for x in events if x["event"] == "bridge"]
    controls = {x["request"]: x for x in signed}
    refs = {r["ref"] for r in flat}
    # The short, unsigned worker discovery probe also has a prefill event.
    stats = [x for x in events if x["event"] == "prefill" and x["ref"] in refs]
    by_ref = {x["ref"]: x for x in stats}
    require(
        len(signed) == len(controls) == len(refs) == len(flat) == len(by_ref) == len(stats),
        "missing or duplicate receipt",
    )
    require([r["request"] for r in flat] == [x["request"] for x in signed], "bridge order")
    for r in flat:
        verify_row(r, controls[r["request"]], by_ref[r["ref"]], cfg)
    clean(totals["final"])
    delta = diff(totals["before"], totals["after"])
    require(reconciled(delta), "source_write, remote_deliver or error counters disagree")
    last = totals["before"]
    for e in episodes:
        verify_episode(e, cfg)
        for sample in [e["before"], e["after"]]:
            require(all(x >= 0 for d in diff(last, sample) for x in d.values()), "counter reset")
            last = sample
    require(all(x >= 0 for d in diff(last, totals["after"]) for x in d.values()), "counter reset")
    return by_ref, delta


def verified_switch(e, by_ref):
    """Strict per-episode evidence for a single pinned remote return.

    For multiple transfers or delayed metric publication only the complete run
    totals are meaningful. Do not attribute these transfers to one request.
    """
    if e["case"] not in ("switch", "pressure", "expire") or not e["ok"]:
        return 0
    src = e["start"]
    target = 1 - src
    row = e["rows"][-1]
    page_count = row["promoted"]
    p = by_ref[row["ref"]]
    delta = diff(e["before"], e["after"])
    if not (
        row["rank"] == target
        and p["gpu"] == 0
        and row["fetch"] >= page_count > 0
        and page_count == row["loaded"]
        and reconciled(delta)
        and delta[src]["source_write"] == page_count
        and delta[src]["remote_deliver"] == 0
    ):
        return 0
    return page_count


def evaluate(data):
    by_ref, delta = audit(data)
    requests = []
    groups = defaultdict(list)
    warmup = 0
    windows = []
    pairs = {}
    for e in data["episodes"]:
        case, repeat, mode = key(e)
        if repeat == 0:
            warmup += len(e["rows"])
            continue
        groups[case, mode].append(e)
        delta_window = diff(e["before"], e["after"])
        windows.append(
            dict(
                case=case,
                repeat=repeat,
                mode=mode,
                source=e["start"],
                verified_remote_pages=verified_switch(e, by_ref),
                **{f"{op}_{i}": v for i, d in enumerate(delta_window) for op, v in d.items()},
            )
        )
        for r in e["rows"]:
            p = by_ref[r["ref"]]
            requests.append(
                dict(
                    case=case,
                    repeat=repeat,
                    mode=mode,
                    **{
                        k: r[k]
                        for k in (
                            "stage",
                            "role",
                            "request",
                            "ref",
                            "rank",
                            "requested",
                            "committed",
                            "source",
                            "owner",
                            "acquired",
                            "usable",
                            "resident",
                            "fetch",
                            "promoted",
                            "loaded",
                            "skipped",
                            "prompt",
                            "output",
                            "ttft_ms",
                            "elapsed_ms",
                            "return_ttft_ms",
                            "begin_ms",
                            "commit_ms",
                            "ok",
                        )
                    },
                    lease_fetch=r.get("lease_fetch", 0),
                    native_fetch=r["fetch"] - r.get("lease_fetch", 0),
                    retained_after_noise=r.get("after_noise", {}).get("usable"),
                    gpu=p["gpu"],
                    cpu=p["cpu"],
                    computed=p["computed"],
                )
            )
            if r["role"] == "main" and r["committed"]:
                matchkey = case, repeat, r["stage"]
                trial = pairs.setdefault(matchkey, {})
                require(mode not in trial, "duplicate committed turn")
                trial[mode] = r
    paired = []
    for (case, repeat, stage), values in pairs.items():
        if stage == 0 or "plain" not in values:
            continue
        base = values["plain"]
        for mode, r in values.items():
            if mode == "plain":
                continue
            require(
                r["messages_hash"] == base["messages_hash"] and r["prompt"] == base["prompt"],
                "unpaired history",
            )
            paired.append(
                dict(
                    case=case,
                    repeat=repeat,
                    stage=stage,
                    mode=mode,
                    plain_rank=base["rank"],
                    rank=r["rank"],
                    plain_ms=base["return_ttft_ms"],
                    ms=r["return_ttft_ms"],
                    saved_ms=base["return_ttft_ms"] - r["return_ttft_ms"],
                    saved_tokens=by_ref[base["ref"]]["computed"] - by_ref[r["ref"]]["computed"],
                )
            )
    summary = []
    for (case, mode), episodes in sorted(groups.items()):
        rows = [r for r in requests if (r["case"], r["mode"]) == (case, mode)]
        returned = [r for r in rows if r["stage"] and r["role"] == "main" and r["committed"]]
        ms = [r["return_ttft_ms"] for r in returned]
        noise = [r["return_ttft_ms"] for r in rows if r["role"] == "noise"]
        pair = [r["saved_ms"] for r in paired if (r["case"], r["mode"]) == (case, mode)]
        summary.append(
            dict(
                case=case,
                mode=mode,
                episodes=len(episodes),
                ok=sum(e["ok"] for e in episodes),
                requests=len(rows),
                retained_after_noise=sum(
                    r["after_noise"]["usable"]
                    for ep in episodes
                    for r in ep["rows"]
                    if "after_noise" in r
                ),
                lease_fetches=sum(r["lease_fetch"] > 0 for r in rows),
                lease_fetch_pages=sum(r["lease_fetch"] for r in rows),
                native_fetch_pages=sum(r["native_fetch"] for r in rows),
                verified_switches=sum(verified_switch(ep, by_ref) > 0 for ep in episodes),
                verified_remote_pages=sum(verified_switch(ep, by_ref) for ep in episodes),
                returns=len(ms),
                median_ms=median(ms) if ms else None,
                p95_ms=p95(ms),
                paired=len(pair),
                paired_saved_ms=median(pair) if pair else None,
                computed_tokens=sum(r["computed"] for r in returned),
                external_tokens=sum(r["cpu"] for r in returned),
                promotions=sum(r["promoted"] for r in returned),
                skipped=sum(r["skipped"] for r in rows),
                noise_median_ms=median(noise) if noise else None,
                handoffs=sum(
                    r["acquired"] and r["source"] is not None and r["source"] != r["rank"]
                    for r in returned
                ),
            )
        )
    # No remote attribution for individual requests from a global metric.
    totals = dict(
        episodes=sum(r["episodes"] for r in summary),
        ok=sum(r["ok"] for r in summary),
        requests=len(requests),
        warmup_requests=warmup,
        handoffs=sum(r["handoffs"] for r in summary),
        lease_fetches=sum(r["lease_fetches"] for r in summary),
        lease_fetch_pages=sum(r["lease_fetch_pages"] for r in summary),
        verified_switches=sum(r["verified_switches"] for r in summary),
        verified_remote_pages=sum(r["verified_remote_pages"] for r in summary),
        kvcr_including_warmup=delta,
        measured_bridge_ids=sum(
            x["session_forwarded"]
            for x in [ev for ev in data["events"] if ev["event"] == "bridge"][warmup:]
        ),
        delivered_blocks=sum(r["remote_deliver"] for r in delta),
    )
    return {
        "summary.csv": table(summary),
        "requests.csv": table(requests),
        "windows.csv": table(windows),
        "paired.csv": table(paired) if paired else "",
        "summary.json": json.dumps(totals, indent=2, sort_keys=True) + "\n",
    }


def build(folder, verify=False):
    path = folder / "evidence.json.gz"
    data = restore(path) if verify else read(folder)
    outputs = evaluate(data)
    if not verify:
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        path.write_bytes(gzip.compress(raw, mtime=0))
        require(restore(path) == data, "archive round trip")
    for name, text in outputs.items():
        file = folder / name
        if verify:
            require(file.read_text() == text, f"report differs: {name}")
        else:
            file.write_text(text)
    print(outputs["summary.json"])
    totals = json.loads(outputs["summary.json"])
    require(totals["delivered_blocks"] > 0, "No verified remote delivery. Control-only evidence.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    options = p.parse_args()
    build(options.folder, options.verify)
