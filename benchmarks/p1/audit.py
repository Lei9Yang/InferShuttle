"""Reconcile gateway, engine, transfer and per-request evidence for one deployment."""

from collections import Counter
from statistics import mean

from benchmarks.summary import check_tp

from .load import PROFILES, relative_arrivals, workloads
from .stats import quantile, read, records, require


def check_request(h, rows, *, expected_shapes=None):
    n = len(rows)
    pairs = workloads(h["profile"], n, h["round"]) if expected_shapes is None else expected_shapes
    require(pairs == [(x["prompt"], x["limit"]) for x in rows], "workload drift")
    rate = h["rate"]
    if rate is not None:
        expect = relative_arrivals(
            n, rate, 8801 + h["round"] * 100 + PROFILES.index(h["profile"])
        )
        require([x["planned_us"] for x in rows] == expect, "arrival schedule mismatch")
    for i, x in enumerate(rows):
        require(i == x["position"] and x["offset_us"] >= 0, "incorrect position")
        if not x["ok"]:
            require("error" in x, "unattributed error")
            continue
        times = x["content_events_us"]
        count = x["output_tokens"]
        require(
            len(times) > 1 and times[0] > 0 and times[-1] <= x["latency_ms"] * 1000 + 1,
            "content events",
        )
        require(abs(x["ttft_ms"] * 1000 - times[0]) < 0.501, "TTFT")
        require(abs(x["tpot_ms"] * (count - 1) * 1000 - (times[-1] - times[0])) <= 1.001, "TPOT")
        require(abs(x["second_event_gap_ms"] * 1000 - times[1] + times[0]) <= 1.001, "first gap")
        require(len(x["response_hash"]) == 16, "missing digest")


def decisions(strategy, h, rows, trace):
    timed = [x for x in trace if h["mono"] <= x["at"] < h["mono"] + h["seconds"] + 0.0001]
    delivered = Counter(x["deployment"] for x in rows if x["ok"])
    picked = Counter(x["chosen"] for x in timed if x["chosen"])
    fallbacks = sum(not x["chosen"] for x in timed)
    if strategy != "baseline":
        require(
            len(timed) == len(rows), ("missing routing traces", h["base"], len(timed), len(rows))
        )
        if h["successful"] == h["count"]:
            require(
                not (picked - delivered) and sum((delivered - picked).values()) == fallbacks,
                ("routing mismatch", strategy, picked, delivered),
            )
    guesses = [x.get("prompt_estimate") for x in timed if x.get("prompt_estimate") is not None]
    truth = [x["prompt"] for x in rows]
    token = strategy == "token-aware"
    # The active gateway used the repository's fixed 256-token output cap.
    # Match distributions inside the window, never records by list position.
    expected = Counter((r["prompt"], min(r["limit"], 256)) for r in rows)
    observed = Counter((x.get("prompt_estimate"), x.get("output_budget")) for x in timed)
    return dict(
        decisions=len(timed),
        no_choice=fallbacks,
        complete_scores=sum(len(x.get("scores", {})) == 2 for x in timed),
        full=sum(bool(x.get("full")) for x in timed),
        expired=max((x["expired"] for x in timed), default=0),
        prompt_estimates=len(guesses),
        matched_prompt_hist=(Counter(guesses) == Counter(truth)) if token else None,
        matched_budget_hist=(observed == expected) if token else None,
        budget_capped=sum(r["limit"] > 256 for r in rows) if token else None,
        outputs_over_cap=sum(r["ok"] and r["output_tokens"] > 256 for r in rows)
        if token
        else None,
        history_used=sum(bool(x.get("from_history")) for x in timed) if token else None,
        estimate_token_sum=sum(x.get("output_estimate") or 0 for x in timed) if token else None,
        produced_token_sum=sum(r["output_tokens"] for r in rows if r["ok"]),
        cost_p95_ms=quantile([x["cost_ms"] for x in timed], 0.95) if timed else None,
        long_pd=sum(r["prompt"] >= 1024 and r.get("deployment") == "cluster-pd" for r in rows),
        long_n=sum(v >= 1024 for v in truth),
        route_a=delivered["cluster-a"],
        route_pd=delivered["cluster-pd"],
    )


def counters(folder, role, arm, purpose):
    cfg = read(folder / "config.json")
    require(
        (role, arm, purpose) == (cfg["role"], cfg["arm"], cfg["purpose"]), (folder, "wrong arm")
    )
    capacity = 2048 if role == "tp" or purpose == "gsm" else 8192
    require(
        cfg["kv_mib"] == capacity
        and cfg["max_num_seqs"] == 8
        and cfg["max_model_len"] == (2048 if purpose == "gsm" else 9216),
        "engine geometry",
    )
    require(cfg["model"] == "Qwen/Qwen3-0.6B" and cfg["dtype"] == "bfloat16", "model")
    require(
        len(cfg["devices"]) == (4 if role == "tp" else 1)
        and all(
            x["used_mib"] <= 1024 and x["gpu_util_pct"] <= 10 and "RTX PRO 5000 72GB" in x["name"]
            for x in cfg["devices"]
        ),
        "idle GPU check",
    )
    ev = read(folder / "evidence.json")
    require(
        ev["worker_exit_graceful"] and not ev["forced_kill"], (folder, "abnormal worker exit")
    )
    m = read(folder / "metrics.json")
    require(
        not m["after"]["num_requests_running"] and not m["after"]["num_requests_waiting"],
        (folder, "unfinished requests"),
    )
    require(records(folder / "snapshots.jsonl")[-1]["label"] == "drained", folder)
    d = {k: v - m["before"].get(k, 0) for k, v in m["after"].items()}
    require(
        d["prefix_cache_hits_total"] == 0, (folder, "prefix reuse", d["prefix_cache_hits_total"])
    )
    require(not d["nixl_bytes"] or (role == "decode" and arm != "dp2"), "unexpected KV transfer")
    return ev, d


def page_bytes(mode):
    value = 28 * 2 * 64 * 8 * 128 * 2
    return value // 512 * 260 if mode.startswith("int8") else value


def expected_nixl(mode, rows):
    if mode == "dp2":
        return 0
    return sum((x["input_tokens"] + 63) // 64 for x in rows) * page_bytes(mode)


def expected_read(n, size, arm):
    # Reconstruct the geometry independently for both two-part policies.
    # Only the sequential variant is a deployment mode.
    from infer.operators.pipeline import MIB, choose_read

    if arm in ("tail", "early-tail"):
        if n > 1 and 112 * MIB < n * size <= 896 * MIB:
            return n - (n + 7) // 8, 2
        arm = "selective"
    return choose_read(n, size, arm)


def account(service, run, arm, purpose, warm, formal, tp=None):
    ok = [r for r in warm + formal if r["ok"]]
    local = [] if not tp else [x for x in ok if x["deployment"] == "cluster-a"]
    pd = ok if not tp else [x for x in ok if x["deployment"] == "cluster-pd"]
    require(len(ok) == len(local) + len(pd) and pd, "no traffic to target")
    p_ev, p = counters(service / "prefill" / run, "prefill", arm, purpose)
    d_ev, d = counters(service / "decode" / run, "decode", arm, purpose)
    complete = len(ok) == len(warm) + len(formal)

    def validate(rows, stats, key, field):
        if complete:
            require(sum(x[field] for x in rows) == sum(m[key] for m in stats), (run, key))

    def by_count(rows, stats):
        if complete:
            require(
                len(rows) == sum(m["request_success_total"] for m in stats),
                (run, "wrong successful request count"),
            )

    if tp:
        ev, a = counters(service / "tp" / run, "tp", tp, purpose)
        backend = check_tp(ev, tp)
        require(local and a["nixl_bytes"] == 0, "missing TP4 traffic")
        by_count(local, [a])
        validate(local, [a], "prompt_tokens_total", "input_tokens")
        validate(local, [a], "generation_tokens_total", "output_tokens")
    else:
        backend = {}
    required = expected_nixl(arm, pd)
    if arm == "dp2":
        require(min(p["request_success_total"], d["request_success_total"]) > 0, "unused replica")
        by_count(pd, [p, d])
        validate(pd, [p, d], "prompt_tokens_total", "input_tokens")
        validate(pd, [p, d], "generation_tokens_total", "output_tokens")
    else:
        by_count(pd, [p])
        by_count(pd, [d])
        validate(pd, [p], "prompt_tokens_total", "input_tokens")
        validate(pd, [d], "generation_tokens_total", "output_tokens")
        if complete:
            require(d["nixl_bytes_transferred_count"] == len(pd), (run, "NIXL op count"))
        if arm != "native":
            require(
                any("direction=d2h" in x for x in p_ev["active"])
                and any("direction=h2d" in x for x in d_ev["active"]),
                "missing custom dispatch",
            )
        if complete and arm in ("pipeline", "int8"):
            require(
                Counter(d_ev["chunks"])
                == Counter((r["input_tokens"] + 63) // 64 for r in pd if r["input_tokens"] > 64),
                (run, "chunk count"),
            )
        elif arm in ("adaptive", "adaptive-window", "selective", "tail", "early-tail"):
            plans = d_ev["read_plans"]
            if complete:
                require(
                    Counter(x["pages"] for x in plans)
                    == Counter((row["input_tokens"] + 63) // 64 for row in pd),
                    "adaptive remote pages",
                )
            require(
                Counter(x["reads"] for x in plans if x["reads"] > 1) == Counter(d_ev["chunks"]),
                "adaptive dispatch counters",
            )
            for plan in plans:
                n = plan["pages"]
                width, window = expected_read(n, page_bytes(arm), arm)
                require(
                    plan["bytes"] == n * page_bytes(arm)
                    and plan["width"] == width
                    and plan["reads"] == (n + width - 1) // width
                    and plan["window"] in ({2, 4} if window == 4 else {window}),
                    "adaptive read geometry",
                )
        elif arm not in ("pipeline", "int8"):
            require(not d_ev["chunks"], "unexpected chunk dispatch")
    if complete:
        require(d["nixl_bytes"] == required, (run, "bytes", d["nixl_bytes"], required))
    return dict(
        run=run,
        purpose=purpose,
        arm=arm,
        tp=tp,
        n=len(formal),
        warm=len(warm),
        failures=sum(not x["ok"] for x in formal),
        warm_errors=sum(not x["ok"] for x in warm),
        successes_incl_warm=len(ok),
        tp_success=len(local),
        p_success=int(p["request_success_total"]),
        d_success=int(d["request_success_total"]),
        nixl_bytes=int(d["nixl_bytes"]),
        expected_incl_warm=required,
        exact_match=required == d["nixl_bytes"],
        validated_all=complete,
        custom_calls_per_rank=backend.get("custom_calls_per_rank"),
        pynccl_min=backend.get("pynccl_comm_min_calls"),
        flashinfer_min=backend.get("fi_pcie_ipc_ar_comm_min_calls"),
    )


def utilization(sample, block):
    start = block["epoch_ns"]
    end = start + round(block["seconds"] * 1e9)
    selected = [x for x in sample if start <= x["epoch_ns"] < end]
    good = [x for x in selected if "error" not in x]
    readings = [g for row in good for g in row["gpus"]]
    return dict(
        samples=len(good),
        errors=len(selected) - len(good),
        util_pct=mean(x["util"] for x in readings) if good else None,
        power_w=mean(x["mw"] for x in readings) / 1000 if good else None,
        max_used_mib=max((x["mib"] for x in readings), default=None),
        max_waiting=max(
            (x["metrics"].get("num_requests_waiting", 0) for x in good), default=None
        ),
        max_running=max(
            (x["metrics"].get("num_requests_running", 0) for x in good), default=None
        ),
    )
