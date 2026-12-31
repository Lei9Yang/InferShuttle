"""Independent verification of autonomous placement. No forced switch or hit minimum."""

import argparse
import gzip
import json
import math
import random
from pathlib import Path
from statistics import fmean, median

from agent_kv.lifecycle import _scope
from benchmarks.agent_kv.audit import require, restore
from benchmarks.agent_kv.workload import Task
from benchmarks.pressure.metrics import p95
from benchmarks.pressure.report import table
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA

from .measure import diff, reconciled
from .natural import ARMS, GAPS, OVERLAP, schedule
from .report import clean, read

FIELDS = ("rank", "fetch", "lease_fetch", "promoted", "loaded", "skipped")


def layout(case):
    expected = [["start"]] + [["other"] * k for k in GAPS[case]]
    expected.append(["return", "other", "other"] if case in OVERLAP else ["return"])
    return expected


def join(data):
    """Sequential blocks never overlap. Concurrent streams use distinct prompt lengths.

    The vLLM prefill and rank records share a redacted request reference. The independent
    signed receipt must agree with both whenever a request goes through the SDK.
    """
    cfg = data["config"]
    require(
        cfg["model"] == MODEL
        and cfg["tokenizer_sha256"] == TOKENIZER_SHA
        and cfg["block"] == 64
        and cfg["block_bytes"] == BLOCK_BYTES
        and cfg["lease_fetch"]
        and cfg["policy"] == "kvcr"
        and 0 < cfg["rounds"] <= 200
        and 0 <= cfg["settle"] <= 15
        and len(set(cfg["cases"])) == len(cfg["cases"]) > 0
        and [i["rank"] for i in cfg["engines"]] == [0, 1],
        "runtime settings",
    )
    episodes = data["episodes"]
    require(
        [(e["case"], e["repeat"], e["arm"]) for e in episodes]
        == list(schedule(cfg["cases"], cfg["rounds"])),
        "unexpected schedule",
    )
    events = data["events"]
    # The worker-id discovery call is an independent five-token completion.
    prefs = [e for e in events if e["event"] == "prefill" and e["prompt"] > 32]
    refs = {e["ref"] for e in prefs}
    raw = [e for e in events if e["event"] == "route" and e["ref"] in refs]
    routes = {e["ref"]: e for e in raw}
    signed = [e for e in events if e["event"] == "bridge"]
    bridge = {e["request"]: e for e in signed}
    size = sum(len(block) for ep in episodes for block in ep["blocks"])
    require(
        len(prefs) == len(refs) == len(routes) == len(raw) == size, "prefill / DP trace mismatch"
    )
    require(
        len(signed) == len(bridge) and not any(x["session_forwarded"] for x in signed),
        "duplicate ticket or session affinity",
    )
    pos = 0
    seen = set()
    matches = {}
    output = []
    for ep in episodes:
        case, n, arm = ep["case"], ep["repeat"], ep["arm"]
        clean(ep["final"])
        shape = layout(case)
        task = Task.make(756310 + n, "A")
        first = ep["blocks"][0][0]
        require((first["call"] == task.call) == first["ok"], "invalid dispatch")
        require(ep["executed"] == ([task.job] if first["ok"] else []), "bad tool execution")
        if not first["ok"]:
            shape = shape[:1]
        else:
            last = ep["blocks"][-1][0]
            require((last["text"].strip() == task.answer) == last["ok"], "invalid answer")
            end = max(r["end_ms"] for b in ep["blocks"][:-1] for r in b)
            require(last["start_ms"] - end >= cfg["settle"] * 1000 - 1, "missing tool gap")
        require(
            ep["ok"] == all(b[0]["ok"] for b in ep["blocks"] if b[0]["role"] != "other"),
            "wrong quality",
        )
        require(0 <= ep["open_ms"] <= first["start_ms"], "session open timing")
        require(ep["task_ms"] == ep["blocks"][-1][0]["end_ms"], "task boundary")
        require(
            [[r["role"] for r in batch] for batch in ep["blocks"]] == shape, "bad traffic pattern"
        )
        idx = 0
        rows = []
        tenant = f"natural-{case}-{n}-{arm}"
        previous_end = 0
        for batch in ep["blocks"]:
            require(min(r["start_ms"] for r in batch) >= previous_end, "overlap across batches")
            previous_end = max(r["end_ms"] for r in batch)
            block = {p["prompt"]: p for p in prefs[pos : pos + len(batch)]}
            pos += len(batch)
            require(
                len(block) == len(batch) == len({r["prompt"] for r in batch})
                and set(block) == {r["prompt"] for r in batch},
                "ambiguous concurrent join",
            )
            for r in batch:
                role = r["role"]
                start = role == "start"
                active = arm != "native" and role != "other"
                expected = tenant
                if role == "other":
                    expected += f"-background-{idx}"
                    require(r["number"] == idx, "noise order")
                    idx += 1
                require(r["namespace"] == _scope(expected)[:16], "wrong cache namespace")
                require(
                    r["extra_fields"] == (["nvext", "vllm_xargs"] if active else ["nvext"])
                    and not r["routing_headers"],
                    "placement metadata on model request",
                )
                require(r["request"] not in seen, "request replay")
                seen.add(r["request"])
                p = block[r["prompt"]]
                route = routes[p["ref"]]
                require(
                    route["managed"] == r["managed"] == active and route["rank"] in (0, 1),
                    "wrong serving record",
                )
                require(
                    p["gpu"] + p["cpu"] + p["computed"] == r["prompt"]
                    and p["cpu"] == route["loaded"] * cfg["block"]
                    and 0 <= route["promoted"] <= route["loaded"],
                    "inconsistent prefill",
                )
                require(
                    min(
                        p["gpu"],
                        p["cpu"],
                        p["computed"],
                        route["skipped"],
                        route["fetch"],
                        route["lease_fetch"],
                    )
                    >= 0,
                    "negative count",
                )
                if role != "return":
                    require(not (p["gpu"] or p["cpu"]), "cross-trial cache hit")
                take = route["lease_fetch"]
                if take:
                    require(
                        arm == "agent"
                        and role == "return"
                        and take == route["fetch"]
                        and rows[0]["rank"] != route["rank"],
                        "unexpected supplemental hint",
                    )
                if active:
                    ctrl = bridge.pop(r["request"])
                    require(
                        ctrl["index"] == (1 if start else 2)
                        and ctrl["actions"] == (["cpu.retain"] if start else []),
                        "signed action mismatch",
                    )
                    if r["ok"]:
                        receipt = r["receipt"]
                        require(
                            receipt["ref"] == p["ref"]
                            and all(route[k] == receipt[k] for k in FIELDS)
                            and receipt["retain"] == start
                            and not receipt["writing"],
                            "rank disagrees with receipt",
                        )
                        if take:
                            require(
                                receipt["source"] == rows[0]["rank"], "unexpected lease source"
                            )
                else:
                    require(
                        not r["receipt"] and r["request"] not in bridge,
                        "unexpected control traffic",
                    )
                require(
                    all(
                        math.isfinite(r[k]) and r[k] >= 0
                        for k in (
                            "start_ms",
                            "end_ms",
                            "begin_ms",
                            "commit_ms",
                            "elapsed_ms",
                            "ttft_ms",
                            "return_ttft_ms",
                        )
                    )
                    and 0 < r["ttft_ms"] <= r["elapsed_ms"]
                    and r["begin_ms"] + r["ttft_ms"] <= r["return_ttft_ms"] + 0.01
                    and r["return_ttft_ms"] <= r["end_ms"] - r["start_ms"]
                    and r["begin_ms"] + r["elapsed_ms"] + r["commit_ms"]
                    <= r["end_ms"] - r["start_ms"] + 0.01
                    and 0 < r["output"] <= (16 if role == "other" else 64),
                    "invalid request timing",
                )
                key = (case, n, role, r["number"])
                pair = (r["messages_hash"], r["prompt"])
                if n:
                    require(matches.setdefault(key, pair) == pair, "different paired inputs")
                rows.append(
                    dict(
                        case=case,
                        repeat=n,
                        arm=arm,
                        role=role,
                        number=r["number"],
                        ref=p["ref"],
                        **{k: route[k] for k in FIELDS},
                        **{k: p[k] for k in ("prompt", "gpu", "cpu", "computed")},
                        **{
                            k: r[k]
                            for k in (
                                "output",
                                "ttft_ms",
                                "return_ttft_ms",
                                "begin_ms",
                                "commit_ms",
                                "elapsed_ms",
                                "start_ms",
                                "end_ms",
                            )
                        },
                        stream_end_ms=r.get("stream_end_ms"),
                        managed=active,
                    )
                )
        output.append((ep, rows))
    require(not bridge, "unmatched ticket")
    clean(data["totals"]["final"])
    return output


def split_outcomes(before, after):
    """Historical captures have only the sum. Never silently treat it as failed or partial."""
    keys = ("partial", "failed")
    samples = [*before, *after]
    if not any(k in d for d in samples for k in keys):
        return None
    require(
        all(
            all(k in d for k in keys) and d["errors"] == d["partial"] + d["failed"]
            for d in samples
        ),
        "invalid transfer result breakdown",
    )
    parts = [{k: b[k] - a[k] for k in keys} for a, b in zip(before, after, strict=True)]
    require(all(v >= 0 for d in parts for v in d.values()), "transfer result counter reset")
    return parts


def observe(ep, rows):
    first, last = rows[0], next(r for r in rows if r["role"] == "return")
    src, dst = first["rank"], last["rank"]
    other = [r for r in rows if r["role"] == "other"]
    noise = sum(r["rank"] == src for r in other)
    delta = diff(ep["before"], ep["after"])
    require(all(x >= 0 for d in delta for x in d.values()), "counter reset")
    promoted = last["promoted"]
    split = split_outcomes(ep["before"], ep["after"])
    aligned = (
        src != dst
        and last["gpu"] == 0
        and 0 < promoted == last["loaded"] <= last["fetch"]
        and delta[src]["source_write"] == promoted == delta[dst]["remote_deliver"]
        and delta[dst]["source_write"] == delta[src]["remote_deliver"] == 0
        and not any(r["promoted"] for r in [first, *other])
    )
    verified = aligned and reconciled(delta)
    overlap = 0
    delay = None
    if ep["case"] in OVERLAP:
        delay = last["start_ms"] - max(x["start_ms"] for x in other[-2:])
        for r in other[-2:]:
            a = max(q["start_ms"] + q["begin_ms"] for q in (r, last))
            b = min(q["stream_end_ms"] for q in (r, last))
            overlap += int(b > a)
    return dict(
        case=ep["case"],
        repeat=ep["repeat"],
        arm=ep["arm"],
        src=src,
        dst=dst,
        switched=int(src != dst),
        source_jobs=noise,
        source_tokens=sum(r["prompt"] for r in other if r["rank"] == src),
        other_jobs=len(other) - noise,
        overlapping=overlap,
        return_delay_ms=delay,
        open_ms=ep["open_ms"],
        first_begin_ms=first["begin_ms"],
        first_commit_ms=first["commit_ms"],
        control_ms=(
            ep["open_ms"]
            + first["begin_ms"]
            + first["commit_ms"]
            + last["begin_ms"]
            + last["commit_ms"]
        )
        if first["managed"]
        else 0.0,
        first_ms=first["return_ttft_ms"],
        ms=last["return_ttft_ms"],
        http_ms=last["ttft_ms"],
        begin_ms=last["begin_ms"],
        commit_ms=last["commit_ms"],
        response_ms=last["end_ms"] - last["start_ms"],
        task_ms=ep["task_ms"],
        skipped=sum(r["skipped"] for r in other),
        background_ms=fmean(r["return_ttft_ms"] for r in other) if other else None,
        **{
            k: last[k]
            for k in (
                "ref",
                "prompt",
                "gpu",
                "cpu",
                "computed",
                "loaded",
                "promoted",
                "lease_fetch",
            )
        },
        native_fetch=last["fetch"] - last["lease_fetch"],
        aligned_pages=promoted if aligned else 0,
        verified_pages=promoted if verified else 0,
        partial_events=sum(d["partial"] for d in split) if split else None,
        failed_events=sum(d["failed"] for d in split) if split else None,
        counter_errors=sum(d["errors"] for d in delta),
    )


def path(row):
    """Exclusive observed paths, without attributing unverified promotions to a peer."""
    if row["verified_pages"]:
        return "peer_lease" if row["lease_fetch"] else "peer_native"
    if row.get("aligned_pages"):
        return "peer_lease_flagged" if row["lease_fetch"] else "peer_native_flagged"
    if row["computed"] == row["prompt"]:
        return "recompute"
    if row["promoted"]:
        return "secondary_unattributed"
    if row["cpu"]:
        return "gpu_and_primary" if row["gpu"] else "primary"
    return "gpu"


def pathways(rows):
    groups = {}
    for r in rows:
        key = (r["case"], r["arm"], r["switched"], path(r))
        groups.setdefault(key, []).append(r)
    for (case, arm, cross, kind), part in sorted(groups.items()):
        yield dict(
            case=case,
            arm=arm,
            placement="cross" if cross else "same",
            path=kind,
            n=len(part),
            mean_ms=fmean(x["ms"] for x in part),
            median_ms=median(x["ms"] for x in part),
            gpu=fmean(x["gpu"] for x in part),
            external=fmean(x["cpu"] for x in part),
            computed=fmean(x["computed"] for x in part),
            source_tokens=fmean(x["source_tokens"] for x in part),
        )


def describe(part):
    times = [e["ms"] for e in part]
    same = [e for e in part if not e["switched"]]
    cross = [e for e in part if e["switched"]]
    return dict(
        n=len(part),
        mean_ms=fmean(times),
        median_ms=median(times),
        p95_ms=p95(times),
        task_ms=fmean(e["task_ms"] for e in part),
        http_ms=fmean(e["http_ms"] for e in part),
        begin_ms=fmean(e["begin_ms"] for e in part),
        control_ms=fmean(e["control_ms"] for e in part),
        response_ms=fmean(e["response_ms"] for e in part),
        same=len(same),
        cross=len(cross),
        same_ms=fmean(e["ms"] for e in same) if same else None,
        cross_ms=fmean(e["ms"] for e in cross) if cross else None,
        gpu=fmean(e["gpu"] for e in part),
        external=fmean(e["cpu"] for e in part),
        computed=fmean(e["computed"] for e in part),
        cold=sum(e["computed"] == e["prompt"] for e in part),
        native_hints=sum(bool(e["native_fetch"]) for e in part),
        lease_hints=sum(bool(e["lease_fetch"]) for e in part),
        aligned_lease=sum(
            bool(e["lease_fetch"] and e["lease_fetch"] == e["aligned_pages"]) for e in part
        ),
        verified=sum(bool(e["verified_pages"]) for e in part),
        verified_pages=sum(e["verified_pages"] for e in part),
        verified_lease=sum(bool(e["verified_pages"] and e["lease_fetch"]) for e in part),
        skipped=sum(e["skipped"] for e in part),
        background_ms=fmean(e["background_ms"] for e in part)
        if part[0]["background_ms"] is not None
        else None,
        overlapping=sum(bool(e["overlapping"]) for e in part),
    )


def interval(deltas):
    """Descriptive paired resampling of complete task IDs. No request-level independence assumption."""
    if len(deltas) < 12:
        return None, None
    rng = random.Random(41026)
    means = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return means[125], means[4874]


def compare(case, left, right, rows):
    def take(label):
        return {r["repeat"]: r for r in rows if r["arm"] == label}

    a, b = take(left), take(right)
    shared = sorted(set(a) & set(b))
    require(shared, "no matched successful returns")
    # Primary estimate includes *all* placements. No filtering to favorable routes.
    x, y = [a[n] for n in shared], [b[n] for n in shared]
    delta = [p["ms"] - q["ms"] for p, q in zip(x, y, strict=True)]
    lo, hi = interval(delta)
    off = fmean(p["ms"] for p in x)
    on = fmean(p["ms"] for p in y)
    task = fmean(p["task_ms"] for p in x)
    full = fmean(p["task_ms"] for p in y)
    task_delta = [p["task_ms"] - q["task_ms"] for p, q in zip(x, y, strict=True)]
    task_lo, task_hi = interval(task_delta)
    both = sum(p["switched"] and q["switched"] for p, q in zip(x, y, strict=True))
    return dict(
        case=case,
        baseline=left,
        treatment=right,
        pairs=len(shared),
        faster=sum(d > 0 for d in delta),
        off_ms=off,
        on_ms=on,
        mean_saved_ms=fmean(delta),
        p50_saved_ms=median(delta),
        mean_reduction_pct=100 * (off - on) / off,
        low_ms=lo,
        high_ms=hi,
        off_task_ms=task,
        on_task_ms=full,
        task_reduction_pct=100 * (task - full) / task,
        task_saved_ms=fmean(task_delta),
        task_low_ms=task_lo,
        task_high_ms=task_hi,
        task_faster=sum(d > 0 for d in task_delta),
        both_cross=both,
        off_cross=sum(p["switched"] for p in x),
        on_cross=sum(p["switched"] for p in y),
        compute_saved=fmean(p["computed"] - q["computed"] for p, q in zip(x, y, strict=True)),
    )


def timing_parts(ep):
    """Non-overlapping wall-clock windows. Never subtract return.begin twice."""
    first = ep["blocks"][0][0]
    last = ep["blocks"][-1][0]
    managed = first["managed"]
    work = sum(
        max(r["end_ms"] for r in batch) - min(r["start_ms"] for r in batch)
        for batch in ep["blocks"][1:-1]
    )
    gap = last["start_ms"] - first["end_ms"]
    parts = dict(
        session_open=ep["open_ms"] if managed else 0,
        first_begin=first["begin_ms"] if managed else 0,
        first_http=first["elapsed_ms"],
        first_commit=first["commit_ms"] if managed else 0,
        completed_batches=work,
        remaining_gap=gap - work,
        return_ttft=last["return_ttft_ms"],
        return_tail=last["elapsed_ms"] - last["ttft_ms"],
        return_commit=last["commit_ms"] if managed else 0,
    )
    parts["client_other"] = ep["task_ms"] - sum(parts.values())
    require(
        all(math.isfinite(t) and t >= -0.02 for t in parts.values()), "overlapping time windows"
    )
    return parts


def stage_comparison(ep_by_key, pair):
    case, base, treatment = (pair[k] for k in ("case", "baseline", "treatment"))
    left = ep_by_key[case, base]
    right = ep_by_key[case, treatment]
    shared = sorted(left.keys() & right.keys())
    require(len(shared) == pair["pairs"], "time attribution cohort")
    records = []
    control = {"session_open", "first_begin", "first_commit", "return_commit"}
    for k in left[shared[0]]:
        a = fmean(left[i][k] for i in shared)
        b = fmean(right[i][k] for i in shared)
        records.append(
            dict(
                case=case,
                baseline=base,
                treatment=treatment,
                pairs=len(shared),
                segment=k,
                outside_control=int(k in control),
                off_ms=a,
                on_ms=b,
                saved_ms=a - b,
            )
        )
    require(
        abs(sum(r["saved_ms"] for r in records) - pair["task_saved_ms"]) < 1e-6,
        "duration accounting mismatch",
    )
    pair["outside_control_cost_ms"] = -sum(r["saved_ms"] for r in records if r["outside_control"])
    pair["other_cost_ms"] = -sum(
        r["saved_ms"]
        for r in records
        if not r["outside_control"] and r["segment"] != "return_ttft"
    )
    return records


def evaluate(data):
    matched = join(data)
    cfg = data["config"]
    stats = diff(data["totals"]["before"], data["totals"]["after"])
    require(all(v >= 0 for d in stats for v in d.values()), "negative counters")
    prev = data["totals"]["before"]
    for ep, _ in matched:
        for sample in (ep["before"], ep["after"]):
            require(all(x >= 0 for d in diff(prev, sample) for x in d.values()), "counter reset")
            prev = sample
    require(
        all(x >= 0 for d in diff(prev, data["totals"]["after"]) for x in d.values()),
        "counter reset",
    )
    formal = [(e, r) for e, r in matched if e["repeat"]]
    items = [observe(e, r) for e, r in formal if e["ok"]]
    requests = [r for _, rows in formal for r in rows]
    ep_by_key = {}
    for ep, _ in formal:
        if ep["ok"]:
            ep_by_key.setdefault((ep["case"], ep["arm"]), {})[ep["repeat"]] = timing_parts(ep)
    summary = []
    paired = []
    stages = []
    for case in cfg["cases"]:
        subset = [x for x in items if x["case"] == case]
        for arm in ARMS:
            group = [r for r in subset if r["arm"] == arm]
            require(group, "no successful trials")
            summary.append(dict(case=case, arm=arm, attempts=cfg["rounds"], **describe(group)))
        for left, right in (("native", "agent"), ("native", "reserve"), ("reserve", "agent")):
            pair = compare(case, left, right, subset)
            stages.extend(stage_comparison(ep_by_key, pair))
            paired.append(pair)
    split = split_outcomes(data["totals"]["before"], data["totals"]["after"])
    # Optional final, one-worker Prometheus snapshot for runs predating per-episode breakdown.
    if "transport" in data:
        snapshot = data["transport"]
        require(
            snapshot["workers"] == 1
            and snapshot["episodes_at_start"] == snapshot["episodes_at_end"] == len(matched)
            and len(snapshot["by_rank"]) == 2,
            "unrelated metrics snapshot",
        )
        for detail, counters in zip(snapshot["by_rank"], stats, strict=True):
            require(
                all(detail[k] == counters[k] for k in ("remote_deliver", "source_write"))
                and min(detail["failed"], detail["partial"]) >= 0
                and detail["failed"] + detail["partial"] == counters["errors"],
                "final counters do not agree",
            )
        new = [{k: d[k] for k in ("partial", "failed")} for d in snapshot["by_rank"]]
        require(split is None or split == new, "mismatched detailed outcome counters")
        split = new
    totals = dict(
        episodes=len(formal),
        ok=len(items),
        requests=len(requests),
        warmup_requests=sum(len(r) for e, r in matched if not e["repeat"]),
        controls=sum(r["managed"] for r in requests),
        switched=sum(e["switched"] for e in items),
        verified=sum(bool(e["verified_pages"]) for e in items),
        supplement=sum(bool(e["lease_fetch"]) for e in items),
        verified_supplement=sum(bool(e["lease_fetch"] and e["verified_pages"]) for e in items),
        aligned_supplement=sum(
            bool(e["lease_fetch"] and e["lease_fetch"] == e["aligned_pages"]) for e in items
        ),
        delivery_including_warmup=stats,
        outcome_counts_by_rank=split,
        transport_reconciled=reconciled(stats),
        final=data["totals"]["final"],
    )
    return {
        "totals.json": json.dumps(totals, indent=2, sort_keys=True) + "\n",
        "summary.csv": table(summary),
        "episodes.csv": table(items),
        "requests.csv": table(requests),
        "pathways.csv": table(list(pathways(items))),
        "pairs.csv": table(paired),
        "stages.csv": table(stages),
    }


def check_capacity(rows, cfg):
    require([x["rank"] for x in rows] == [0, 1], "capacity topology")
    for x in rows:
        size, length = x["kv_tokens"], x["max_sequence_length"]
        require(
            length == 8384
            and size >= length
            and size % cfg["block"] == 0
            and abs(size / length - x["max_length_concurrency"]) <= 0.006,
            "invalid observed cache capacity",
        )
        if cfg["gpu_blocks"]:
            require(size == cfg["gpu_blocks"] * cfg["block"], "unexpected GPU page count")


def build(root, source=None):
    path = root / "replay.json.gz"
    data = read(source) if source else restore(path)
    transport = root / "transport.json"
    if source and transport.is_file():
        data["transport"] = json.loads(transport.read_text())
    if "transport" in data:
        require(
            data["transport"] == json.loads(transport.read_text()), "changed counter snapshot"
        )
    reports = evaluate(data)
    # Optional log extract. Preserve the runtime observation even when gpu_blocks=0.
    capacity = root / "capacity.json"
    if source and capacity.is_file():
        data["capacity"] = json.loads(capacity.read_text())
    if "capacity" in data:
        check_capacity(data["capacity"], data["config"])
        require(data["capacity"] == json.loads(capacity.read_text()), "changed capacity")
    if source:
        root.mkdir(exist_ok=True, parents=True)
        raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        for key in (
            b"di_agent_kv",
            b"Bearer ",
            b"_TOKEN",
            b"di.reserve.",
            b"/home/",
            b"/Users/",
            b"cache_salt",
            b"sk-",
        ):
            require(key not in raw, "private fields in archive")
        path.write_bytes(gzip.compress(raw, mtime=0))
        require(restore(path) == data, "archive differs")
        for name, content in reports.items():
            (root / name).write_text(content)
    else:
        for name, content in reports.items():
            require((root / name).read_text() == content, "incorrect report: " + name)
    totals = json.loads(reports["totals.json"])
    print(
        root.name,
        totals["ok"],
        "/",
        totals["episodes"],
        "tasks,",
        totals["requests"],
        "formal requests,",
        totals["switched"],
        "natural switches,",
        totals["verified_supplement"],
        "verified supplemental reads",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("docs/cluster-kv/natural"))
    p.add_argument("--from-run", type=Path)
    args = p.parse_args()
    if args.from_run or (args.folder / "replay.json.gz").exists():
        build(args.folder, args.from_run)
    else:
        roots = sorted(args.folder.glob("*/replay.json.gz"))
        from benchmarks.results import DOCS, agent_kv

        if not roots and args.folder.resolve() == DOCS / "cluster-kv/natural":
            before, after, task = agent_kv()
            print(f"Public CSV only: waves56 {before:.1f} -> {after:.1f} ms, task -{task:.1f}%")
            raise SystemExit(0)
        require(roots, "no autonomous routing data")
        for file in roots:
            build(file.parent)
