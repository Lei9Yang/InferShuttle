"""Deterministic calculations from public per-arm files; no GPU dependencies."""

import math
from collections import Counter, defaultdict

from infer.mixed import summarize


def p95(values):
    seq = sorted(values)
    return seq[math.ceil(len(seq) * 0.95) - 1] if seq else None


def pressure(run):
    # Forward-hold one sample to the next for at most two poll periods.
    # The uncovered head of the run and larger gaps are explicitly excluded.
    ranks = defaultdict(list)
    for sample in run["samples"]:
        for rank in sample.get("ranks", []):
            ranks[sample["node"] + str(rank["engine"])].append((sample["at"], rank))
    result = {}
    for name, samples in sorted(ranks.items()):
        end = run["duration_s"]
        counts = Counter()
        streak = {"queued": 0.0, "joint": 0.0}
        longest = dict(streak)
        for i, (t, rank) in enumerate(samples):
            nxt = samples[i + 1][0] if i + 1 < len(samples) else end
            interval = min(nxt - t, 0.8)
            queued = rank["waiting"] > 0
            high = rank["kv"] > 0.90
            flags = dict(queued=queued, high=high, joint=queued and high)
            counts["covered_s"] += interval
            counts["wait_area"] += interval * rank["waiting"]
            counts["kv_area"] += interval * rank["kv"]
            for key, on in flags.items():
                if on:
                    counts[key + "_s"] += interval
                    counts[key + "_n"] += 1
                if key in streak:
                    streak[key] = streak[key] + interval if on else 0.0
                    longest[key] = max(longest[key], streak[key])
                    if nxt - t > 0.8:
                        streak[key] = 0.0
        covered = counts["covered_s"]
        if covered <= 0:
            raise ValueError("missing coverage")
        result[name] = dict(
            samples=len(samples),
            covered_s=covered,
            max_wait=max(r["waiting"] for _, r in samples),
            avg_wait=counts["wait_area"] / covered,
            peak_kv=max(r["kv"] for _, r in samples),
            mean_kv=counts["kv_area"] / covered,
            max_queue_streak_s=longest["queued"],
            max_joint_streak_s=longest["joint"],
            **{
                key: counts[key] for key in ("queued_s", "high_s", "joint_s", "high_n", "joint_n")
            },
        )
    return result


def summary(runs):
    rows = [r for run in runs for r in run["records"]]
    good = [r for r in rows if "error" not in r]
    seconds = sum(r["duration_s"] for r in runs)
    result = summarize(rows, seconds)
    ranks = [p for run in runs for p in pressure(run).values()]
    decisions = [d for run in runs for d in run["decisions"]]
    timing = [x for run in runs for x in run["timing"]]
    covered = sum(r["covered_s"] for r in ranks)
    result.update(
        attempted=len(rows),
        failures=len(rows) - len(good),
        timeouts=sum("timeout" in r.get("error", "").lower() for r in rows),
        fallback=sum(d["reason"] == "fallback" for d in decisions),
        partial=sum(len(d["scores"]) < 2 for d in decisions),
        high_decisions=sum(any(d["high"].values()) for d in decisions),
        penalized_ranks=sum(sum(d["high"].values()) for d in decisions),
        decisions=len(decisions),
        all_ranks_high=sum(sum(d["high"].values()) == 3 for d in decisions),
        one_cluster_full=sum(len(d.get("full", [])) == 1 for d in decisions),
        both_clusters_full=sum(len(d.get("full", [])) == 2 for d in decisions),
        long_estimate_p95_ms=p95(
            d["estimate_ms"]
            for d in decisions
            if d.get("prompt_estimate", 0) and d["prompt_estimate"] > 56
        ),
        short_estimate_p95_ms=p95(
            d["estimate_ms"] for d in decisions if d.get("prompt_estimate") == 56
        ),
        min_longest_overlap_s=min(r["max_joint_streak_s"] for r in ranks),
        max_longest_overlap_s=max(r["max_joint_streak_s"] for r in ranks),
        limit_misses=sum(r["completion_tokens"] != r["limit"] for r in good),
        scrape_errors=sum(bool(s["error"]) for run in runs for s in run["samples"]),
        actual_lengths=dict(
            Counter(f"{r['prompt_tokens']}/{r['completion_tokens']}" for r in good)
        ),
        coverage=covered / (3 * seconds),
        peak_kv=max(r["peak_kv"] for r in ranks),
        max_wait=max(r["max_wait"] for r in ranks),
        route_p95_ms=p95(r["route_ms"] for r in timing),
        callback_p95_ms=p95(d["cost_ms"] for d in decisions),
        launch_p95_ms=p95(1000 * (r["sent_s"] - r["scheduled_s"]) for r in rows),
        launch_max_ms=max(1000 * (r["sent_s"] - r["scheduled_s"]) for r in rows),
        **{
            k + "_fraction": sum(r[k + "_s"] for r in ranks) / covered
            for k in ("queued", "high", "joint")
        },
    )
    return result
