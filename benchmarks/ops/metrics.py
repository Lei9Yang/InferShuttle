"""Reconstruct the TP4 / KV experiments from request and CUDA event records."""

import ast
import math
from collections import Counter, defaultdict
from statistics import median

from benchmarks.p1.stats import quantile, read, records, require
from infer.operators.pipeline import MIB, choose_read
from infer.operators.push import READY_KIB, dispatch

from .check import BOUNDARIES, EXACT, MODES
from .tp import TYPES, explicit_tactics

RANKS = set(range(4))


def change(a, b):
    return 100 * (a / b - 1) if b else None


def correctness(raw):
    folder = raw / "correct-r1"
    meta = read(folder / "meta.json")
    rows = []
    for rank in sorted(RANKS):
        items = records(folder / f"rank{rank}.jsonl")
        require({x["rank"] for x in items} == {rank}, "wrong rank")
        for mode in MODES:

            def subset(kind, m=mode, items=items):
                return [x for x in items if x["backend"] == m and x["test"] == kind]

            checks = subset("random")
            require(
                len(checks) == len(BOUNDARIES) * len(TYPES) * meta["repeats"],
                "missing random cases",
            )
            require(
                {(x["trial"], x["bytes"], x["shape"]) for x in checks}
                == {(i, n, k) for i in range(meta["repeats"]) for n in BOUNDARIES for k in TYPES},
                "shape coverage",
            )
            require(
                all(x["pair_errors"] == 0 and x["guard"] for x in checks), "accuracy or overrun"
            )
            special = subset("special")
            require(
                len(special) == len(EXACT)
                and {x["bytes"] for x in special} == set(EXACT)
                and all(x["pass_bits"] for x in special),
                "bit pattern mismatch",
            )
            blocks = subset("stress")
            last = blocks[-1]
            require(
                last["calls"] == meta["blocks"] * 128 >= 1048576
                and all(x["exact"] for x in blocks),
                "stress failure",
            )
            rows.append(
                dict(
                    rank=rank,
                    mode=mode,
                    random_cases=len(checks),
                    elements=sum(x["elements"] for x in checks),
                    pair_errors=0,
                    guard_failures=0,
                    fp64_round_differences=sum(x["fp64_round_differences"] for x in checks),
                    special_cases=sum(x["cases"] for x in special),
                    stress_calls=last["calls"],
                    stress_elements=last["checked_elements"],
                    eager_blocks=last["eager_blocks"],
                    graph_blocks=meta["blocks"] - last["eager_blocks"],
                )
            )
    return rows


def trace(raw):
    d = read(raw / "tp-dispatch.json")
    w = d["worker"]
    require(
        d["same_answer"]
        and d["stream_chunks"] > 0
        and w["active_ranks"] == sorted(RANKS)
        and not w["downgraded"],
        "CLI smoke",
    )
    eager = captured = fallback = 0
    captures = set()
    for key, count in w["host_dispatch"].items():
        phase, size, path, *shape = key.split("/")
        n = int(size)
        if path == "fallback":
            require(n > 32768, "unexpected fallback")
            fallback += count
            continue
        plan = dispatch("push-auto", n)
        require(path == plan.name and shape == [f"{plan.blocks}x{plan.threads}"], "wrong shape")
        if phase == "capture":
            captures.add(n)
            captured += count
        else:
            eager += count
    require(
        captures == set(EXACT[:-1]) and eager + captured == w["calls_per_rank"],
        "incomplete graph shapes",
    )
    for rank in sorted(RANKS):
        by = [x for x in d["trace"] if x["gpu"] == rank]
        require(
            sum(x["launches"] for x in by if not x["graph"]) == eager
            and any(x["graph"] for x in by),
            "trace misses eager calls or graph",
        )
        require(
            sum(x["launches"] for x in d["nccl"] if x["gpu"] == rank and "_bf16_" in x["kernel"])
            == fallback,
            "fallback trace",
        )
    return d["trace"]


def expected_plan(arm, size):
    if arm == "push-bf16":
        plan = dispatch("push-auto", size)
        require(plan.name == "push_ready4", "unmeasured matched rounding extent")
        return plan._replace(name="push_serial4")
    return dispatch(arm, size)


def timing(folder, holdout, candidate="push-auto"):
    cfg = read(folder / "meta.json")
    n = cfg["trials"]
    require(cfg["warmup"] == 4 and cfg["calls"] == 128 and n > 0, "timing protocol")
    size_plans = {int(b) * 2048: arm for b, arm in cfg["plans"].items()}
    if holdout:
        require(
            n == 41 and set(size_plans) == set(EXACT) and cfg["stage"] == "holdout",
            "holdout changed",
        )
        for size, plan in size_plans.items():
            require(
                plan
                == {
                    arm: list(expected_plan(arm, size))
                    for arm in ("push", "push-grid", candidate)
                },
                "holdout plan changed",
            )
    tuned = read(folder / "tune.json")
    require(
        tuned["_metadata"]["flashinfer_version"] == cfg["versions"]["flashinfer-python"]
        and len([k for k in tuned if k.startswith("(")]) == len(size_plans),
        "tuning evidence",
    )
    auto = {}
    for raw_key, value in tuned.items():
        if raw_key.startswith("("):
            op, runner, shapes, device = ast.literal_eval(raw_key)
            require(
                op == "flashinfer::pcie_ipc_all_reduce"
                and runner == value[0] == "PcieIpcAllReduceRunner"
                and len(shapes) == 1
                and shapes[0][1] == 1024
                and device[1] == 4
                and device[-1] == "torch.bfloat16",
                "wrong FlashInfer measurement",
            )
            auto[shapes[0][0] * 2048] = value[1]
    require(set(auto) == set(size_plans), "incomplete tuning geometry")
    tactics = {}
    if (folder / "tactics.jsonl").is_file():
        tactics = {x["batch"] * 2048: x for x in records(folder / "tactics.jsonl")}
        require(set(tactics) == set(size_plans), "missing FlashInfer shape")
        require(
            all(tactics[n]["autotuned"] == v for n, v in auto.items()),
            "FI tactic differs from tuning file",
        )
    require(not holdout or tactics, "unobserved holdout tuning")
    expected = set()
    for size, arms in size_plans.items():
        extra = tactics.get(size, {}).get("explicit", {})
        if holdout:
            require(
                tuple(extra["fi-fixed"]) == explicit_tactics("holdout", size // 2048)["fi-fixed"],
                "different fixed control",
            )
        expected.update(
            (size, label, t) for label in ("flashinfer", *extra, *arms) for t in range(n)
        )
    samples = defaultdict(list)
    for rank in sorted(RANKS):
        direct = records(folder / f"direct{rank}.jsonl")
        require(
            len(direct) == len(size_plans) * len(TYPES)
            and {(x["bytes"], x["pattern"]) for x in direct}
            == {(s, t) for s in size_plans for t in TYPES}
            and all(
                x["rank"] == rank and x["verified"] == list(size_plans[x["bytes"]])
                for x in direct
            ),
            "missing pre-timing gate",
        )
        rows = records(folder / f"rank{rank}.jsonl")
        require(
            len(rows) == len(expected)
            and {(x["bytes"], x["backend"], x["trial"]) for x in rows} == expected,
            "missing or duplicate timings",
        )
        orders = defaultdict(list)
        for x in rows:
            orders[x["bytes"], x["trial"]].append(x["order"])
            require(
                x["rank"] == rank
                and x["verified"]
                and math.isfinite(x["gpu_us"])
                and x["gpu_us"] > 0,
                "invalid timing",
            )
            samples[x["bytes"], x["backend"], x["trial"]].append(x)
        require(
            all(sorted(seq) == list(range(len(seq))) for seq in orders.values()),
            "not a backend permutation",
        )
    out = defaultdict(list)
    for (size, label, _t), rows in sorted(samples.items()):
        require(
            len(rows) == 4 and len({x["order"] for x in rows}) == 1, "inconsistent rank order"
        )
        out[size // 1024, label].append(max(x["gpu_us"] for x in rows))
    return cfg, out


def micro(raw, *, candidate="push-auto", rounds=None):
    results = []
    require(candidate in ("push-auto", "push-bf16"), "unknown micro candidate")
    prefix = "holdout" if candidate == "push-auto" else "serial"
    source = versions = None
    seeds = set()
    for rnd in rounds or range(1, 6):
        folder = raw / f"{prefix}-r{rnd}"
        cfg, data = timing(folder, True, candidate)
        source = source or cfg["sha256"]
        versions = versions or cfg["versions"]
        require(
            cfg["sha256"] == source and cfg["versions"] == versions and cfg["seed"] not in seeds,
            "mixed holdout",
        )
        seeds.add(cfg["seed"])
        launches = {x["batch"] * 2: x for x in records(folder / "tactics.jsonl")}
        for kib in READY_KIB:
            m = launches[kib]
            controls = ("flashinfer", "fi-fixed")
            best = min(controls, key=lambda name: median(data[kib, name]))
            baseline = data[kib, best]
            auto = data[kib, candidate]
            row = dict(
                round=rnd,
                kib=kib,
                steps=len(auto),
                calls_per_step=cfg["calls"],
                reference=best,
                fresh_tactic="x".join(map(str, m["autotuned"])),
                fixed_tactic="x".join(map(str, m["explicit"]["fi-fixed"])),
            )
            for name in ("push", "push-grid", candidate, *controls):
                v = data[kib, name]
                row[name + "_median_us"] = median(v)
                row[name + "_p95_us"] = quantile(v, 0.95)
            row.update(
                best_median_us=median(baseline),
                best_p95_us=quantile(baseline, 0.95),
                delta_vs_best_pct=change(median(auto), median(baseline)),
                delta_vs_push_pct=change(median(auto), median(data[kib, "push"])),
                paired_wins=sum(x < y for x, y in zip(auto, baseline, strict=True)),
                p95_delta_vs_best_pct=change(quantile(auto, 0.95), quantile(baseline, 0.95)),
            )
            results.append(row)
    return results


def summarize_micro(rows, candidate="push-auto"):
    result = []
    for size in READY_KIB:
        points = [x for x in rows if x["kib"] == size]
        v = {"kib": size}
        for k in (
            "push_median_us",
            "push-grid_median_us",
            candidate + "_median_us",
            "flashinfer_median_us",
            "fi-fixed_median_us",
            "best_median_us",
            candidate + "_p95_us",
            "best_p95_us",
            "delta_vs_best_pct",
            "p95_delta_vs_best_pct",
            "delta_vs_push_pct",
        ):
            v[k] = median(x[k] for x in points)
        v["win_rounds"] = sum(x["delta_vs_best_pct"] < 0 for x in points)
        v["p95_win_rounds"] = sum(x["p95_delta_vs_best_pct"] < 0 for x in points)
        v["paired_wins"] = sum(x["paired_wins"] for x in points)
        v["pairs"] = sum(x["steps"] for x in points)
        result.append(v)
    return result


def sweeps(raw):
    out = []
    for stage in ("shard", "tag", "group", "ready", "match"):
        cfg, data = timing(raw / f"{stage}-r1", False)
        for (kib, label), values in sorted(data.items()):
            out.append(
                dict(
                    stage=stage,
                    kib=kib,
                    backend=label,
                    trials=cfg["trials"],
                    median_us=median(values),
                    p95_us=quantile(values, 0.95),
                )
            )
        if stage == "match":
            for size in READY_KIB:
                best = min(
                    (median(v), k)
                    for (n, k), v in data.items()
                    if n == size and k.startswith("fi-")
                )[1]
                winner = tuple(map(int, best.split("-")[1:]))
                require(
                    explicit_tactics("holdout", size // 2)["fi-fixed"] == winner,
                    "fixed FI was not the training winner",
                )
    return out


def kv_network(raw, run):
    from statistics import mean

    folder = raw / "decode" / run
    cfg = read(folder / "meta.json")
    spec = {
        "peer-window-r1": (30201, 13, 660),
        "peer-policy-r1": (30221, 21, 460),
        "peer-split-r1": (30501, 13, 300),
        "peer-fast-r1": (30521, 21, 138),
        "peer-engine-r1": (30601, 21, 299),
        **{f"peer-ucx{batch}-r1": (30731, 21, 299) for batch in (112, 224, 1024)},
    }
    require(
        (cfg["seed"], cfg["trials"], cfg["verified_notifications"]) == spec[run]
        and cfg["warmups"] == 2
        and cfg["device"] == "bond0"
        and bool(cfg.get("windows")) == (run == "peer-window-r1")
        and bool(cfg.get("policies")) == (run == "peer-policy-r1")
        and bool(cfg.get("early")) == (run == "peer-split-r1")
        and bool(cfg.get("early_confirm")) == (run == "peer-fast-r1"),
        "wire experiment differs",
    )
    threshold = int(run[8:-3]) if run.startswith("peer-ucx") else None
    require(cfg.get("ucx_split_batch_size") == threshold, "UCX batch threshold")
    engine = run == "peer-engine-r1" or threshold is not None
    if engine:
        require(
            cfg["engine"]
            == dict(threads=4, tls="tcp,cuda_copy,self", sync="RW", descriptors="strided"),
            "NIXL worker configuration",
        )
    else:
        require(not cfg.get("engine"), "legacy UCX experiment expected")
    split = run in ("peer-split-r1", "peer-fast-r1")
    require(
        cfg["layers"] == 28
        and cfg["shape"] == [130, 2, 64, 8, 128]
        and cfg["transport"] == "UCX TCP",
        "wire geometry",
    )
    data = records(folder / "samples.jsonl")
    groups = defaultdict(dict)
    for x in data:
        pages = x["pages"]
        mode = x.get("mode", "fused" if x["chunk"] == 0 else "pipeline")
        key = pages, mode, x["chunk"], x["window"]
        t = x["trial"]
        require(
            t not in groups[key] and x["verified"] and x["payload_bytes"] == 7 * MIB * pages,
            "invalid READ",
        )
        if mode in ("adaptive", "adaptive-window"):
            require(
                choose_read(pages, 7 * MIB, mode) == (x["chunk"], x["window"]),
                "wrong adaptive policy",
            )
        require(x["reads"] == math.ceil(pages / (x["chunk"] or pages)), "chunk count")
        if engine:
            require(
                x["first_post_us"] <= x["last_post_us"] <= x["last_read_us"]
                and 0
                < x["peak_post_us"]
                <= x["transfer_us"]
                <= x["last_read_us"] - x["first_post_us"] + 0.001
                and x["transfer_us"] <= x["peak_post_us"] * x["reads"] + 0.001,
                "inconsistent time inside NIXL transfer calls",
            )
        if split:
            require(
                pages in (64, 128)
                and 0 <= x["first_index"] < x["reads"]
                and x["first_post_us"] <= x["last_post_us"] <= x["last_read_us"],
                "invalid completion order",
            )
            if mode.startswith("probe-") or mode == "early-tail":
                ratio = 7 if mode == "early-tail" else int(mode[-1])
                require(
                    x["reads"] == 2
                    and x["last_post_us"] <= x["first_read_us"]
                    and x["chunk"] == pages * ratio // 8,
                    "different ratio or serialized tail",
                )
            if mode == "pipeline":
                require(
                    x["reads"] == 2 and x["last_post_us"] >= x["first_read_us"],
                    "unexpected posting",
                )
        require(
            x["prep_us"]
            <= x["first_post_us"]
            <= x["first_read_us"]
            <= x["last_read_us"]
            <= x["total_us"],
            "invalid timeline",
        )
        require(abs(x["last_read_us"] + x["tail_us"] - x["total_us"]) < 0.001, "tail mismatch")
        groups[key][t] = x
    require(
        cfg["verified_notifications"] == len(groups) * (cfg["trials"] + cfg["warmups"]),
        "notification accounting",
    )
    if engine:
        from .kv import ENGINE_SWEEP

        expected = {
            (n, "adaptive", *choose_read(n, 7 * MIB, "adaptive"))
            if chunk == "adaptive"
            else (n, "pipeline" if chunk else "fused", chunk, 2)
            for n, widths in ENGINE_SWEEP.items()
            for chunk in widths
        }
        require(set(groups) == expected, "unexpected engine comparison")
    for n in {g[0] for g in groups}:
        cells = [v for k, v in groups.items() if k[0] == n]
        for t in range(cfg["trials"]):
            require(
                sorted(v[t]["position"] for v in cells if t in v) == list(range(len(cells))),
                "incomplete randomized trial",
            )
    output = []
    for (pages, mode, width, window), values in sorted(groups.items()):
        base = groups[pages, "fused", 0, 2]
        require(set(values) == set(base) == set(range(cfg["trials"])), "mismatched trials")
        r = dict(
            run=run,
            pages=pages,
            mib=pages * 7,
            mode=mode,
            chunk_pages=width or pages,
            window=window if values[0]["reads"] > 1 else 1,
            reads=values[0]["reads"],
            trials=len(values),
        )
        fields = ("prep", "first_read", "last_read", "tail", "total")
        if engine:
            fields += ("transfer", "peak_post", "last_post")
        for field in fields:
            key = field + "_us"
            arr = [x[key] for x in values.values()]
            r[field + "_median_ms"] = median(arr) / 1000
            r[field + "_p95_ms"] = quantile(arr, 0.95) / 1000
            r[field + "_mean_delta_us"] = mean(x[key] - base[t][key] for t, x in values.items())
        if engine:
            # Only transfer() entry to return is timed as submission. Compute
            # the residual per observation before taking a quantile.
            residual = [
                x["last_read_us"] - x["first_post_us"] - x["transfer_us"] for x in values.values()
            ]
            r["outside_transfer_median_ms"] = median(residual) / 1000
            r["outside_transfer_p95_ms"] = quantile(residual, 0.95) / 1000
        r["total_delta_pct"] = change(
            r["total_median_ms"], median(x["total_us"] for x in base.values()) / 1000
        )
        r["wins"] = sum(x["total_us"] < base[t]["total_us"] for t, x in values.items())
        if split:
            r["tail_first"] = (
                sum(x["first_index"] == 1 for x in values.values()) if r["reads"] == 2 else None
            )
            for key in ("first_post", "last_post"):
                r[key + "_median_ms"] = median(x[key + "_us"] for x in values.values()) / 1000
            if mode == "early-tail" or mode.startswith("probe-"):
                serial = groups[pages, "pipeline", width, 2]
                r["wins_vs_serial"] = sum(
                    x["total_us"] < serial[t]["total_us"] for t, x in values.items()
                )
            else:
                r["wins_vs_serial"] = None
        output.append(r)
    return output


def pool_thresholds(raw):
    """NIXL split policy sweep. Each setting has its own matched Fused arm."""
    result, order, default = [], None, {}
    for batch in (1024, 224, 112):
        label = f"peer-ucx{batch}-r1"
        trials = records(raw / "decode" / label / "samples.jsonl")
        index = [(x["pages"], x["trial"], x["position"], x["mode"], x["chunk"]) for x in trials]
        require(order is None or index == order, "different crossover order")
        order = index
        for row in kv_network(raw, label):
            key = row["pages"], row["mode"], row["chunk_pages"]
            if batch == 1024:
                default[key] = row["total_median_ms"]
            result.append(
                dict(
                    split_batch_size=batch,
                    same_mode_vs_1024_pct=change(row["total_median_ms"], default[key]),
                    **row,
                )
            )
    return result


def tp_service(folder):
    from benchmarks.p1.stats import meets

    cfg = read(folder / "config.json")
    evidence = read(folder / "evidence.json")
    require(
        cfg["role"] == "tp"
        and cfg["gpus"] == [0, 1, 2, 3]
        and cfg["kv_mib"] == 2048
        and cfg["model"] == "Qwen/Qwen3-0.6B",
        "TP service profile",
    )
    require(
        evidence["graph_capture"]
        and not evidence["forced_kill"]
        and evidence["worker_exit_graceful"],
        "unclean TP run",
    )
    arm = cfg["arm"].removeprefix("graph-")
    if arm == "flashinfer":
        require(
            (folder / "tune.json").is_file() and len(evidence["dispatch"]) == 4,
            "no TP service tuning",
        )
    else:
        require(
            evidence["active_ranks"] == [0, 1, 2, 3] and not evidence["downgraded"],
            "custom TP backend",
        )
    items = records(folder / "requests.jsonl")
    summaries = records(folder / "blocks.jsonl")
    require(
        len(summaries) == len(cfg["clients"]) * len(cfg["lengths"])
        and {(x["clients"], x["prompt"]) for x in summaries}
        == {(c, n) for c in cfg["clients"] for n in cfg["lengths"]},
        "shape coverage",
    )
    pos = 0
    results = []
    pairs = {}
    for h in summaries:
        rows = items[pos : pos + h["n"]]
        pos += h["n"]
        c, n = h["clients"], h["prompt"]
        require(
            h["limit"] == cfg["limit"]
            and h["n"] == max(cfg["minimum"], c * cfg["waves"])
            and h["arm"] == cfg["arm"]
            and h["round"] == cfg["round"],
            "TP block",
        )
        require(
            len(rows) == h["n"]
            and all(
                all(x[k] == h[k] for k in ("round", "arm", "prompt", "clients", "limit", "order"))
                for x in rows
            ),
            "mixed block",
        )
        ok = [x for x in rows if x["ok"]]
        require(
            len(ok) == h["success"] and ok and all(x["input_tokens"] == n for x in ok),
            "tokenization",
        )
        tokens = sum(x["output_tokens"] for x in ok)
        require(
            tokens == h["tokens"] and abs(h["output_tps"] - tokens / h["seconds"]) < 1e-5,
            "bad token rate",
        )
        for x in ok:
            us = x["content_events_us"]
            require(
                len(us) > 1
                and abs(x["ttft_ms"] * 1000 - us[0]) <= 0.501
                and abs(x["tpot_ms"] * 1000 * (x["output_tokens"] - 1) - (us[-1] - us[0]))
                <= 1.001,
                "invalid SSE timings",
            )
        key = (cfg["round"], n, c)
        pairs[key] = rows
        results.append(
            dict(
                arm=arm,
                round=cfg["round"],
                input_tokens=n,
                clients=c,
                n=len(rows),
                failed=len(rows) - len(ok),
                tokens=tokens,
                seconds=h["seconds"],
                ttft_p95_ms=quantile([x["ttft_ms"] for x in ok], 0.95),
                tpot_p95_ms=quantile([x["tpot_ms"] for x in ok], 0.95),
                out_tok_s=h["output_tps"],
                goodput=sum(meets(x, (100, 10)) for x in rows) / h["seconds"],
                goodput_500_15=sum(meets(x) for x in rows) / h["seconds"],
            )
        )
    require(pos == len(items), "extra TP requests")
    return results, pairs


def cohorts(profile, rows, *, mixed):
    """Two disjoint views of the run. In mixed blocks the chat subset overlaps all."""
    if profile == "mixed":
        if mixed:
            chat = [x for x in rows if (x["prompt"], x["limit"]) == (128, 128)]
            require(2 * len(chat) == len(rows), "unexpected short-chat count")
            yield "all", rows
            yield "chat", chat
    elif not mixed:
        yield rows[0]["prompt"], rows


def pd_service(raw, arm, rnd, prefix="replay", *, mixed=False):
    from benchmarks.p1.audit import account, check_request, expected_nixl
    from benchmarks.p1.stats import blocks, reduce_requests

    name = f"{prefix}-{arm}-{rnd}"
    folder = raw / "decode" / name
    pairs = {}
    table = []
    formal = []
    for h, rows in blocks(folder):
        check_request(h, rows)
        require(h["round"] == rnd and h["count"] == 40 and h["clients"] is None, "PD block")
        # Account for every request once across homogeneous and mixed blocks.
        # The short-chat rates use the full mixed block's time denominator.
        formal.extend(rows)
        if h["profile"] == "mixed":
            require(prefix in ("stock", "pool"), "unexpected mixed workload")
        for n, subset in cohorts(h["profile"], rows, mixed=mixed):
            s = reduce_requests(dict(h, count=len(subset)), subset)
            key = (rnd, n, h["rate"])
            require(key not in pairs, "duplicate PD case")
            pairs[key] = subset
            table.append(
                dict(
                    arm=arm,
                    round=rnd,
                    input_tokens=n,
                    max_output=None if n == "all" else subset[0]["limit"],
                    rate=h["rate"],
                    payload_mib=expected_nixl(arm, [x for x in subset if x["ok"]]) / MIB,
                    **{
                        k: s[k]
                        for k in (
                            "n",
                            "failed",
                            "generated_tokens",
                            "seconds",
                            "ttft_p95_ms",
                            "tpot_p95_ms",
                            "lag_p99_ms",
                            "planned_slo",
                            "out_tok_s",
                            "slo",
                            "goodput",
                            "attain_pct",
                        )
                    },
                )
            )
    warm = records(folder / "warmup.jsonl")
    reconcile = account(raw, name, arm, "boundary", warm, formal)
    evidence = read(folder / "evidence.json")
    plans = evidence["read_plans"]
    if arm == "early-tail":
        expected = sum(112 * MIB < p["bytes"] <= 896 * MIB and p["reads"] == 2 for p in plans)
        require(evidence["explicit_notifs"] == expected > 0, "missing deferred notification")
    else:
        require(not evidence.get("explicit_notifs"), "unexpected deferred notification")
    freq = Counter((x["pages"], x["width"], x["reads"], x["window"]) for x in plans)
    ok = [x for x in warm + formal if x["ok"]]
    if len(ok) == len(warm) + len(formal):
        require(
            sum(x["bytes"] for x in plans) == expected_nixl(arm, ok),
            "unexpected actual transfer size",
        )
        require(
            Counter(x["pages"] for x in plans)
            == Counter((x["input_tokens"] + 63) // 64 for x in ok),
            "actual page count",
        )
    for x in plans:
        if arm == "pipeline":
            require(x["reads"] == x["pages"] and x["width"] == 1, "pipeline geometry")
        elif arm == "fused":
            require(x["reads"] == 1, "bulk geometry")
    usage = [
        dict(arm=arm, round=rnd, pages=p, width=b, reads=r, window=w, requests=k)
        for (p, b, r, w), k in sorted(freq.items())
    ]
    return table, pairs, usage, reconcile


def paired(rows, other, scenario):
    require(len(rows) == len(other) > 0, "mismatched request sets")
    require([x["seq"] for x in rows] == [x["seq"] for x in other], "prompt sequence mismatch")
    if scenario in ("pd", "confirm", "trace", "inspect", "tail", "pool", "mixed", "verify"):
        require(
            [x["planned_us"] for x in rows] == [x["planned_us"] for x in other],
            "arrival mismatch",
        )
    ok = [(a, b) for a, b in zip(rows, other, strict=True) if a["ok"] and b["ok"]]
    return dict(
        pairs=len(ok),
        length_mismatch=sum(a["output_tokens"] != b["output_tokens"] for a, b in ok),
        hash_mismatch=sum(a["response_hash"] != b["response_hash"] for a, b in ok),
    )


def arithmetic(raw, *, serial=False):
    from .numerics import BATCHES
    from .numerics import MODES as BACKENDS

    folder = raw / ("serial-numeric" if serial else "numeric-r1")
    modes = ("push", "push-bf16", "flashinfer") if serial else BACKENDS
    cfg = read(folder / "meta.json")
    require(cfg == read(raw / "numeric-r1" / "meta.json"), "mismatched arithmetic inputs")
    repeat = cfg["repeats"]
    refs = {(r["kib"], r["pattern"]): r for r in records(raw / "numeric-ref/reference.jsonl")}
    require(len(refs) == len(BATCHES) * len(TYPES), "missing arithmetic references")
    groups = defaultdict(list)
    for rank in sorted(RANKS):
        rows = records(folder / f"rank{rank}.jsonl")
        require(len(rows) == len(BATCHES) * len(modes) * len(TYPES), "arithmetic cases")
        for x in rows:
            require(
                x["rank"] == rank
                and x["same_replay"]
                and x["elements"] == repeat * x["kib"] * 512,
                "graph replays",
            )
            require(
                x["mode"] in ("flashinfer", "push-bf16") or x["paired_bits"] == 0,
                "pairing changed",
            )
            groups[x["mode"], x["pattern"], x["kib"]].append(x)
    out = []
    for mode in modes:
        for pattern in TYPES:
            for b in BATCHES:
                gr = groups[mode, pattern, 2 * b]
                require(len(gr) == 4 and {x["rank"] for x in gr} == RANKS, "rank coverage")
                require(len({tuple(x["tactic"]) for x in gr}) == 1, "rank tactics")
                first = gr[0]
                ref = refs[2 * b, pattern]
                rule = "serial_bf16" if mode in ("flashinfer", "push-bf16") else "paired_f32"
                require(all(x["digest"] == ref[rule] for x in gr), "unexplained arithmetic")
                out.append(
                    dict(
                        mode=mode,
                        pattern=pattern,
                        kib=2 * b,
                        elements_rank0=first["elements"],
                        matched_reference=rule,
                        distinct_rank_outputs=len({x["digest"] for x in gr}),
                        paired_bits=first["paired_bits"],
                        paired_values=first["paired_values"],
                        serial=first["vs_serial"],
                        fp64=first["vs_fp64"],
                        peak_abs_vs_pair=first["peak_abs_vs_pair"],
                        tactic="x".join(map(str, first["tactic"])),
                    )
                )
    return out


def pd_timeline(raw, scenario="trace"):
    """Diagnostic only. Requests complete in any order within a drained block."""
    from .serving import INSPECT_ROUNDS, SERVICES, TRACE_ROUNDS, pd_target

    results = []
    rounds = {"trace": TRACE_ROUNDS, "inspect": INSPECT_ROUNDS}[scenario]
    for rnd in rounds:
        for arm in SERVICES[scenario]:
            prefix, actual = pd_target(scenario, arm)
            folder = raw / "decode" / f"{prefix}-{actual}-{rnd}"
            proof = read(folder / "evidence.json")
            values = proof["read_timings"]
            require(
                Counter((x["pages"], x["reads"]) for x in proof["read_plans"])
                == Counter((x["pages"], x["reads"]) for x in values),
                "trace coverage",
            )
            start = len(records(folder / "warmup.jsonl"))
            headers = records(folder / "blocks.jsonl")
            req = records(folder / "requests.jsonl")
            pos = 0
            for h in headers:
                count = h["count"]
                chunk = values[start : start + count]
                queries = req[pos : pos + count]
                require(
                    len(chunk) == len(queries) == count == h["successful"],
                    "incomplete traced block",
                )
                n = queries[0]["input_tokens"]
                for x in chunk:
                    require(
                        x["pages"] == (n + 63) // 64
                        and x["polls"] >= 1
                        and 0 <= x["submit_us"] <= x["first_us"] <= x["last_us"]
                        and x["last_us"] + x["wait_us"] <= x["total_us"] + 0.01,
                        "invalid READ timeline",
                    )
                    x["tail_us"] = x["total_us"] - x["last_us"]
                row = dict(
                    arm=arm,
                    round=rnd,
                    input_tokens=n,
                    rate=h["rate"],
                    n=count,
                    reads=chunk[0]["reads"],
                    polls=median(v["polls"] for v in chunk),
                    peak_active=median(v["peak_active"] for v in chunk),
                )
                for k in (
                    "prep",
                    "submit",
                    "first",
                    "last",
                    "max_gap",
                    "poll",
                    "wait",
                    "tail",
                    "total",
                ):
                    ms = [v[k + "_us"] / 1000 for v in chunk]
                    row[k + "_median_ms"] = median(ms)
                    row[k + "_p95_ms"] = quantile(ms, 0.95)
                results.append(row)
                start += count
                pos += count
            require(start == len(values) and pos == len(req), "unassigned timings")
    return sorted(results, key=lambda x: (x["input_tokens"], x["rate"], x["arm"]))


def verified_transfers(producer, consumer):
    """Both workers compared raw BF16 words against the model storage.
    Match ordered per-request digests as multisets across hosts: completions
    can reorder. Never use these instrumented requests for performance.
    """

    def digest_counts(records, expected):
        out = Counter()
        for row in records:
            h = row["sha256"]
            require(
                row["direction"] == expected
                and row["pages"] > 0
                and row["bytes"] == row["pages"] * 7 * MIB
                and len(h) == 64
                and all(c in "0123456789abcdef" for c in h),
                "invalid real KV digest",
            )
            out[row["pages"], h] += 1
        return out

    p = digest_counts(producer, "d2h")
    d = digest_counts(consumer, "h2d")
    require(bool(p) and p == d, "remote KV content mismatch")
    return dict(
        matches=p.total(),
        distinct=len(p),
        checked_bytes=sum(n * count * 7 * MIB for (n, _), count in p.items()),
    )


def service_bytes(raw, check):
    from benchmarks.p1.load import SHAPES
    from benchmarks.p1.stats import ROOT

    out = []
    fused = None
    checked_reference = None
    rnd = check.rnd
    prompt = SHAPES[check.profile][0]
    rate = read(ROOT / "plan.json")[check.profile][check.level]
    for arm in check.arms:
        folder = f"{check.prefix}-{arm}-{rnd}"
        block, req, _, c = pd_service(raw, arm, rnd, check.prefix)
        require(
            len(block) == 1
            and block[0]["input_tokens"] == prompt
            and block[0]["rate"] == rate
            and c["n"] == 40
            and c["warm"] == 9
            and c["exact_match"]
            and c["validated_all"],
            "wrong real KV replay",
        )
        records_pd = []
        for role in ("prefill", "decode"):
            node = raw / role / folder
            cfg = read(node / "config.json")
            require(
                cfg.get("verify_kv")
                and not cfg.get("trace_reads")
                and cfg["role"] == role
                and cfg["arm"] == arm
                and cfg.get("ucx_split_batch_size") == check.threshold
                and cfg["versions"]
                == read(raw / role / f"{check.reference}-{arm}-{rnd}" / "config.json")[
                    "versions"
                ],
                "expected byte diagnostic",
            )
            records_pd.append(read(node / "evidence.json")["kv_bytes_checked"])
        totals = verified_transfers(*records_pd)
        if arm == "fused":
            fused = records_pd[0]
        shared = None
        if fused is not None:

            def keyed(rows):
                return Counter((item["pages"], item["sha256"]) for item in rows)

            shared = (keyed(fused) & keyed(records_pd[0])).total()
        require(
            totals["matches"] == c["successes_incl_warm"]
            and totals["checked_bytes"] == c["nixl_bytes"],
            "incomplete real KV validation",
        )
        key = next(iter(req))
        case = req[key]
        baseline = pd_service(raw, "fused", rnd, check.reference)[1][key]
        original = pd_service(raw, arm, rnd, check.reference)[1][key]
        one = paired(case, baseline, "verify")
        two = paired(case, original, "verify")
        if arm == "fused":
            checked_reference = case
        require(checked_reference is not None, "missing verified Fused reference")
        three = paired(case, checked_reference, "verify")
        require(all(r["ok"] for r in case) and len(case) == 40, "failed real replay")
        out.append(
            dict(
                arm=arm,
                round=rnd,
                prompt=prompt,
                rate=key[2],
                **totals,
                matched_kv_vs_fused=shared,
                compared_responses=len(case),
                length_vs_original=two["length_mismatch"],
                hash_vs_original=two["hash_mismatch"],
                length_vs_fused=one["length_mismatch"],
                hash_vs_fused=one["hash_mismatch"],
                length_vs_checked_fused=three["length_mismatch"],
                hash_vs_checked_fused=three["hash_mismatch"],
            )
        )
    return out


def two_phase(raw, rounds=(1, 2, 3)):
    """Independent RSAG gate and sweep, followed by frozen 32-thread launches."""
    import hashlib
    import json

    from infer.config import ROOT

    from . import rsag

    source = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in rsag.FILES}
    reference = read(raw / "holdout-r1/meta.json")
    checks, grid, results = [], [], []
    selected = []
    for label, seed, trials in [
        ("rsag-verify", 34901, 0),
        ("rsag-grid", 34902, 23),
        *((f"rsag-r{i}", 34910 + i, 41) for i in rounds),
    ]:
        folder = raw / label
        cfg = read(folder / "meta.json")
        choices = [32, 32, 32] if trials == 41 else None
        if choices:
            require(choices == selected, "RSAG widths differ from previous exploration")
        plan = rsag.plans(choices)
        require(
            (cfg["stage"], cfg["seed"], cfg["trials"], cfg["choices"])
            == ("rsag", seed, trials, choices)
            and cfg["versions"] == reference["versions"]
            and cfg["sha256"] == source
            and cfg["plans"] == json.loads(json.dumps(plan)),
            "different RSAG experiment or sources",
        )
        for rank in sorted(RANKS):
            hw = cfg["devices"][str(rank)]
            base = reference["devices"][str(rank)]
            require(
                hw["used_mib"] <= 1024
                and hw["gpu_util_pct"] <= 10
                and hw["name"] == base["name"]
                and hw["total_mib"] == base["total_mib"],
                "RSAG devices",
            )
            status = read(folder / f"guard{rank}.json")
            count = 48 * sum(len(items) - 1 for items in plan.values())
            require(
                status == dict(rank=rank, stress=count, cleared=True, native_atomics=True),
                "uncleared two-stage exchange",
            )
            verified = records(folder / f"direct{rank}.jsonl")
            require(
                len(verified) == len(TYPES) * len(plan)
                and {(row["bytes"], row["pattern"]) for row in verified}
                == {(batch * 2048, kind) for batch in plan for kind in TYPES}
                and all(
                    row["rank"] == rank
                    and row["test"] == "eager"
                    and row["verified"] == list(plan[row["bytes"] // 2048])
                    for row in verified
                ),
                "RSAG numerical or guard checks",
            )
            checks.append(dict(run=label, **status, reference_cases=len(verified)))
        if not trials:
            continue
        _, data = timing(folder, False)
        tactics = {x["batch"]: x for x in records(folder / "tactics.jsonl")}
        for batch, arms in plan.items():
            kib = batch * 2
            step = tactics[batch]
            fixed = explicit_tactics("holdout", batch)["fi-fixed"]
            require(step["explicit"] == {"fi-fixed": list(fixed)}, "RSAG changed FI control")
            names = ("flashinfer", "fi-fixed")
            ref = min(names, key=lambda k: median(data[kib, k]))
            base = data[kib, "push-auto"]
            fi = data[kib, ref]
            if not choices:
                selected.append(
                    min(rsag.THREADS, key=lambda t: median(data[kib, "rsag-" + str(t)]))
                )
            for arm, launch in arms.items():
                if arm == "push-auto":
                    continue
                x = data[kib, arm]
                row = dict(
                    run=label,
                    kib=kib,
                    threads=launch.threads,
                    blocks=launch.blocks,
                    windows=len(x),
                    calls_per_window=cfg["calls"],
                    fresh_tactic="x".join(map(str, step["autotuned"])),
                    fixed_tactic="x".join(map(str, fixed)),
                    faster_fi=ref,
                )
                for name, group in (("rsag", x), ("push-auto", base), ("fi", fi)):
                    row[name + "_median_us"] = median(group)
                    row[name + "_p95_us"] = quantile(group, 0.95)
                    if name != "rsag":
                        row["vs_" + name + "_pct"] = change(median(x), median(group))
                        row["p95_vs_" + name + "_pct"] = change(
                            quantile(x, 0.95), quantile(group, 0.95)
                        )
                        row["wins_vs_" + name] = sum(a < b for a, b in zip(x, group, strict=True))
                (results if choices else grid).append(row)
    return {"tp-rsag-checks": checks, "tp-rsag-grid": grid, "tp-rsag-rounds": results}
