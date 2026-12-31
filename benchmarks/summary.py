"""Audit P0 raw data, then compute paired and pooled summaries. Standard library only."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from .collective import SIZES, backends
from .decode import BATCHES, HIDDEN, MODES
from .tp import ARMS
from .workload import block_order

PD = ("dp2", "native", "fused", "pipeline", "int8-bulk", "int8")
CLIENTS = (1, 4, 8)
LENGTHS = (128, 1024)
REPS = (1, 2, 3)
TTFT_TARGET = 100
TPOT_TARGET = 10


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]


def percentiles(xs, qs=(50, 95, 99)):
    """Linear interpolation at (n-1)q (Hyndman-Fan type 7)."""
    a = sorted(xs)
    require(a and all(map(math.isfinite, a)), "Empty or non-finite samples")
    result = []
    for q in qs:
        t = (len(a) - 1) * q / 100
        lo = int(t)
        result.append(a[lo] + (t - lo) * (a[math.ceil(t)] - a[lo]))
    return result


def distribution(name, xs, unit="ms"):
    return dict(zip([f"{name}_p{q}_{unit}" for q in [50, 95, 99]], percentiles(xs), strict=True))


def csvout(path, rows):
    require(rows, f"No data for {path}")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def verify_rank_trials(rows, trials):
    """Rows from a single size, execution mode and kernel."""
    ranked = defaultdict(dict)
    for r in rows:
        t, k = r["trial"], r["rank"]
        require(k not in ranked[t] and r["exact"] is True, (t, k, "duplicate or incorrect rank"))
        require(
            min(r["gpu_us"], r["wall_us"], r["calls"]) > 0, "Nonpositive collective measurement"
        )
        ranked[t][k] = r
    require(set(ranked) == set(range(trials)), "Missing trial")
    require(all(set(x) == set(range(4)) for x in ranked.values()), "Incomplete rank set")
    require(len({r["calls"] for r in rows}) == 1, "Unequal iteration count")
    return {
        kind: [max(r[kind + "_us"] for r in ranked[t].values()) for t in range(trials)]
        for kind in ("gpu", "wall")
    }


def collective(root, series):
    p = root / series
    meta = read(p / "meta.json")
    require(meta["trials"] == 21 and len(meta["gpus"]) == 4, "Invalid TP4 protocol")
    require(meta["p2p"] == ("auto" if series == "tp_auto" else "PHB"), "NCCL policy")
    if series == "decode":
        target = {(2 * HIDDEN * b, "graph", m) for b, m in product(BATCHES, MODES)}
    else:
        target = {
            (b, e, m)
            for b in SIZES
            for m in backends(b, series == "tp_phb")
            for e in ("graph", "eager")
        }
    raw = defaultdict(list)
    for r in lines(p / "ranks.jsonl"):
        raw[r["bytes"], r["execution"], r["backend"]].append(r)
    require(set(raw) == target, f"Missing/extra collective series in {series}")
    stats = {k: verify_rank_trials(v, meta["trials"]) for k, v in raw.items()}
    for b, execution, mode in sorted(stats):
        key = (b, execution, mode)
        values = stats[key]
        reference = stats[b, execution, "nccl"]["gpu"]
        med = statistics.median
        yield dict(
            series=series,
            execution=execution,
            bytes=b,
            backend=mode,
            trials=meta["trials"],
            calls_per_trial=raw[key][0]["calls"],
            ranks=4,
            **distribution("gpu", values["gpu"], "us"),
            **distribution("wall", values["wall"], "us"),
            speedup_vs_nccl=med(reference) / med(values["gpu"]),
            paired_speedup=med(x / y for x, y in zip(reference, values["gpu"], strict=True)),
        )


def kv(root, series):
    meta = read(root / series / "meta.json")
    require(meta["trials"] == 31 and meta["shape"] == [10, 2, 64, 8, 128], "KV geometry")
    grouped = defaultdict(list)
    for row in lines(root / series / "samples.jsonl"):
        require(
            row["verified"] is True and row["total_us"] > 0 and row["pages"] == 4, "Bad KV sample"
        )
        expected = row["layers"] * row["pages"] * 2 * 64 * 8 * 128 * 2
        if row["mode"] == "int8":
            expected = expected // 512 * 260
        require(row["payload_bytes"] == expected, "Unexpected transfer footprint")
        if row["phase"] == "stage":
            require(math.isclose(row["d2h_us"] + row["h2d_us"], row["total_us"]), "Stage timing")
            if row["mode"] != "int8":
                require(row["max_abs_error"] == 0, "Unexpected BF16 error")
        grouped[row["phase"], row["layers"], row["mode"]].append(row)
    reads = ("fused", "deferred", "pipeline", "pipeline2")
    expected = (
        set(product(["peer"], [4, 28], reads))
        if series == "peer"
        else (
            set(product(["stage"], [4, 28], ["native", "fused", "local_chunks", "int8"]))
            | set(product(["loopback"], [4, 28], reads))
        )
    )
    require(set(grouped) == expected, "Incomplete KV benchmark")
    for phase, layers, mode in sorted(grouped):
        group = grouped[phase, layers, mode]
        require(
            sorted(r["trial"] for r in group) == list(range(meta["trials"])), "Missing KV trial"
        )
        group.sort(key=lambda x: x["trial"])
        reference = "native" if phase == "stage" else "fused"
        ref = sorted(grouped[phase, layers, reference], key=lambda r: r["trial"])
        extra = {}
        if phase == "stage":
            extra.update(distribution("d2h", [r["d2h_us"] for r in group], "us"))
            extra.update(distribution("h2d", [r["h2d_us"] for r in group], "us"))
            extra["max_abs_error"] = max(r["max_abs_error"] for r in group)
        vals = [r["total_us"] for r in group]
        yield dict(
            phase=phase,
            layers=layers,
            mode=mode,
            trials=len(group),
            pages=4,
            payload_bytes=group[0]["payload_bytes"],
            **distribution("total", vals, "us"),
            reference=reference,
            speedup=statistics.median(r["total_us"] for r in ref) / statistics.median(vals),
            paired_speedup=statistics.median(
                x["total_us"] / y for x, y in zip(ref, vals, strict=True)
            ),
            **extra,
        )


def audit_stream(row):
    require(
        row.get("ok") is True and row["output_tokens"] == 64 and row["finish"] == "length",
        ("Stream incomplete", row.get("seq")),
    )
    ts = row["content_events_us"]
    require(
        len(ts) > 1 and 0 < ts[0] and ts == sorted(ts), "Missing or reversed content timestamps"
    )
    require(ts[-1] <= row["latency_ms"] * 1000 + 1, "Event after response end")
    require(abs(row["ttft_ms"] * 1000 - ts[0]) <= 0.501, "TTFT mismatch")
    require(
        abs(row["tpot_ms"] * 1000 * (row["output_tokens"] - 1) - (ts[-1] - ts[0])) <= 1.001,
        "TPOT mismatch",
    )
    require(
        abs(row["second_event_gap_ms"] * 1000 - (ts[1] - ts[0])) <= 1.001, "Second event mismatch"
    )
    require(len(row["response_hash"]) == 16, "Missing output digest")


def audit_workload(path, mode, rep):
    blocks = lines(path / "blocks.jsonl")
    rows = lines(path / "requests.jsonl")
    warm = lines(path / "warmup.jsonl")
    require(
        len(warm) == 17 and len(rows) == 288 and len(blocks) == 6, ("Incomplete workload", path)
    )
    require(len({r["seq"] for r in warm + rows}) == len(rows) + len(warm), "Duplicate request")
    for r in warm + rows:
        audit_stream(r)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["order"]].append(r)
    for order, (clients, length) in enumerate(block_order(rep, CLIENTS, LENGTHS)):
        block = blocks[order]
        data = grouped[order]
        count = max(36, 9 * clients)
        require(
            len(data) == count == block["n"] == block["success"], (path, order, "Client count")
        )
        for r in [block, *data]:
            require(
                (r["arm"], r["round"], r["clients"], r["prompt"], r["order"], r["limit"])
                == (mode, rep, clients, length, order, 64),
                "Request tags disagree",
            )
        for i, r in enumerate(data):
            require(
                r["seq"] == rep * 10000000 + clients * 100000 + length * 10 + i,
                "Unpaired prompts",
            )
            require(r["input_tokens"] == length, "Length drift")
            require(
                0 <= r["offset_us"]
                and r["offset_us"] + r["latency_ms"] * 1000 <= block["seconds"] * 1e6 + 2,
                "Out of block bounds",
            )
        require(block["tokens"] == count * 64, "Invalid token total")
        require(
            math.isclose(block["rps"] * block["seconds"], count)
            and math.isclose(block["output_tps"] * block["seconds"], block["tokens"]),
            "Throughput mismatch",
        )
    return [(b, grouped[b["order"]]) for b in blocks], warm


def hash_manifest(base, paths):
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base).as_posix()}\n"
        for p in sorted(paths)
        if p.is_file()
    )


def read_dir(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and not p.name.startswith("."))


def summarize_blocks(group):
    rows = [r for _, data in group for r in data]
    block_tps = [b["output_tps"] for b, _ in group]
    seconds = sum(b["seconds"] for b, _ in group)
    tokens = sum(r["output_tokens"] for r in rows)
    sse_deltas = [
        (b - a) / 1e3
        for r in rows
        for a, b in zip(r["content_events_us"][:-1], r["content_events_us"][1:], strict=True)
    ]
    good = sum(r["ttft_ms"] <= TTFT_TARGET and r["tpot_ms"] <= TPOT_TARGET for r in rows)
    b = group[0][0]
    result = dict(
        arm=b["arm"],
        clients=b["clients"],
        prompt=b["prompt"],
        limit=b["limit"],
        runs=len(group),
        requests=len(rows),
        successful=sum(r["ok"] for r in rows),
        seconds=seconds,
        tokens=tokens,
        output_tps=tokens / seconds,
        rps=len(rows) / seconds,
        goodput_rps=good / seconds,
        good_requests=good,
        pass_pct=good / len(rows) * 100,
        tps_min=min(block_tps),
        tps_median=statistics.median(block_tps),
        tps_max=max(block_tps),
        sse_events=sum(len(r["content_events_us"]) for r in rows),
        events_ne_tokens=sum(len(r["content_events_us"]) != r["output_tokens"] for r in rows),
        distinct_response_digests=len(Counter(r["response_hash"] for r in rows)),
    )
    for field in ("ttft", "tpot", "second_event_gap", "latency"):
        result.update(distribution(field, [r[field + "_ms"] for r in rows]))
    result.update(distribution("content_gap", sse_deltas))
    result.update(distribution("second_event", [r["content_events_us"][1] / 1e3 for r in rows]))
    return result


def goodput_curve(group):
    rows = [r for _, data in group for r in data]
    seconds = sum(b["seconds"] for b, _ in group)
    b = group[0][0]
    for ttft, tpot in product([25, 50, 100, 200, 500], [2, 5, 10, 20]):
        n = sum(r["ttft_ms"] <= ttft and r["tpot_ms"] <= tpot for r in rows)
        yield dict(
            arm=b["arm"],
            clients=b["clients"],
            prompt=b["prompt"],
            ttft_limit_ms=ttft,
            tpot_limit_ms=tpot,
            pass_count=n,
            total=len(rows),
            pass_pct=n * 100 / len(rows),
            goodput_rps=n / seconds,
        )


def hardware(root):
    nodes = {
        name: read(root / "hardware" / (name + ".json")) for name in ["tp", "prefill", "decode"]
    }
    for name, r in nodes.items():
        require(r["versions"] == nodes["tp"]["versions"], "Engine versions differ")
        require(r["model"] == "Qwen/Qwen3-0.6B", "Unexpected model")
        require(
            {"config.json", "tokenizer.json", "model.safetensors"} <= r["model_sha256"].keys(),
            "Model manifest incomplete",
        )
        require(r["model_sha256"] == nodes["tp"]["model_sha256"], "Weights/tokenizer differ")
        require(len(r["gpus"]) == (4 if name == "tp" else 1), "GPU count")
    for direction in ("peer_read", "peer_write"):
        matrix = nodes["tp"][direction]
        require(
            all(matrix[i][j] == "OK" for i in range(4) for j in range(4) if i != j),
            "TP4 lacks directed peer connectivity",
        )
    return nodes


def config(root, path, mode, rep, role):
    cfg = read(path / "config.json")
    node = read(root / "hardware" / (role + ".json"))
    require((cfg["arm"], cfg["round"], cfg["role"]) == (mode, rep, role), "Deployment labels")
    require(
        cfg["model"] == node["model"]
        and all(node["versions"][k] == v for k, v in cfg["versions"].items()),
        "Model/engine mismatch",
    )
    require(
        cfg["clients"] == list(CLIENTS)
        and cfg["lengths"] == list(LENGTHS)
        and (cfg["minimum"], cfg["waves"], cfg["limit"], cfg["kv_mib"]) == (36, 9, 64, 2048),
        "Inconsistent workload",
    )
    require(cfg["gpus"] == list(range(len(node["gpus"]))), "GPU allocation")
    for index, card in enumerate(cfg["devices"]):
        require(
            card["name"] == node["gpus"][index]["name"]
            and card["used_mib"] <= 1024
            and card["gpu_util_pct"] <= 10,
            "GPU not idle before arm",
        )
    ev = read(path / "evidence.json")
    require(ev["worker_exit_graceful"] and not ev["forced_kill"], (path, "Teardown"))
    met = read(path / "metrics.json")
    return ev, met


def check_tp(ev, mode):
    execution, backend = mode.split("-", 1)
    require(ev["graph_capture"] == (execution == "graph"), "Capture mode")
    info = {"graph_capture": ev["graph_capture"]}
    if backend in ("push", "hierarchical"):
        require(
            ev["active_ranks"] == list(range(4))
            and ev["calls_per_rank"] > 0
            and ev["backend"] == backend,
            "TP4 kernel inactive",
        )
        info["custom_calls_per_rank"] = ev["calls_per_rank"]
        if backend == "hierarchical":
            require(
                len(ev["links"]) == 1 and "pair_cross_xor=" in ev["links"][0],
                "No measured pairing",
            )
            info["pairing"] = ev["links"][0].split("pair_cross_xor=")[1].strip()
    else:
        calls = ev["dispatch"]
        require([r["rank"] for r in calls] == list(range(4)), "Incomplete dispatch")
        require(all(r["dispatch"] for r in calls), "Missing backend calls")
        for key in sorted({k for rank in calls for k in rank["dispatch"]}):
            info[key + "_min_calls"] = min(rank["dispatch"].get(key, 0) for rank in calls)
        if backend == "nccl":
            require(info.get("pynccl_comm_min_calls", 0) > 0, "PyNCCL missing")
        if backend == "flashinfer":
            require(info.get("fi_pcie_ipc_ar_comm_min_calls", 0) > 0, "FlashInfer missing")
    return info


def audit_deployment(root, mode, rep):
    name = f"{mode}-{rep}"
    pd = mode in PD
    path = root / "pd" / "decode" / name if pd else root / "tp" / name
    ev, met = config(root, path, mode, rep, "decode" if pd else "tp")
    blocks, warm = audit_workload(path, mode, rep)
    rows = [r for _, data in blocks for r in data]
    all_rows = warm + rows
    before, after = met["before"], met["after"]
    info = dict(
        arm=mode,
        round=rep,
        requests=len(rows),
        warmups=len(warm),
        model="Qwen/Qwen3-0.6B",
        requests_on_serving_host_incl_warmup=after["request_success_total"],
        prefix_hits=after["prefix_cache_hits_total"],
        nixl_before=before["nixl_bytes"],
        nixl_after=after["nixl_bytes"],
    )
    require(after["prefix_cache_hits_total"] == 0, "Cached prefix in timed run")
    if not pd:
        info.update(check_tp(ev, mode))
        require(not after["nixl_bytes"], "Unexpected TP transfer")
    else:
        p_ev, p_met = config(root, root / "pd" / "prefill" / name, mode, rep, "prefill")
        p_after = p_met["after"]
        p_count = p_after["request_success_total"]
        info["requests_on_other_host_incl_warmup"] = p_count
        require(p_after["prefix_cache_hits_total"] == 0, "Prefill cache hit")
        if mode == "dp2":
            require(
                0 < p_count < len(all_rows)
                and p_count + after["request_success_total"] == len(all_rows),
                "DP2 must serve traffic on both physical GPUs",
            )
            require(
                p_after["nixl_bytes"] == after["nixl_bytes"] == 0,
                "NIXL present on aggregated workers",
            )
            require(
                p_after["generation_tokens_total"] + after["generation_tokens_total"]
                == len(all_rows) * 64,
                "Incomplete DP2",
            )
            require(
                p_after["prompt_tokens_total"] + after["prompt_tokens_total"]
                == sum(r["input_tokens"] for r in all_rows),
                "DP2 prompt accounting",
            )
        else:
            require(
                p_count == len(all_rows)
                and p_after["prompt_tokens_total"] == sum(r["input_tokens"] for r in all_rows),
                "Prefill accounting",
            )
            require(
                after["nixl_bytes_transferred_count"] == len(all_rows),
                "NIXL transfer count mismatch",
            )
            per_page = 28 * 2 * 64 * 8 * 128 * 2
            if mode.startswith("int8"):
                per_page = per_page // 512 * 260

            def pages(r):
                return math.ceil(r["input_tokens"] / 64)

            require(
                after["nixl_bytes"] == sum(map(pages, all_rows)) * per_page,
                (name, "Total byte mismatch"),
            )
            measured = after["nixl_bytes"] - before["nixl_bytes"]
            count = after["nixl_bytes_transferred_count"] - before["nixl_bytes_transferred_count"]
            require(
                count == len(rows) and measured == sum(map(pages, rows)) * per_page,
                (name, "Measured NIXL counters do not exactly match the timed prompts"),
            )
            info["nixl_measured_bytes"] = measured
            info["nixl_measured_operations"] = int(count)
            info["nixl_expected_bytes"] = sum(map(pages, rows)) * per_page
            if mode != "native":
                require(p_ev["active"] and ev["active"], "Missing custom KV dispatch")
                require(
                    any("direction=d2h" in item for item in p_ev["active"])
                    and any("direction=h2d" in item for item in ev["active"]),
                    "GPU stage direction",
                )
            if mode in ("pipeline", "int8"):
                require(
                    Counter(ev["chunks"]) == Counter(map(pages, all_rows)),
                    (name, "NIXL chunk count"),
                )
            else:
                require(not ev["chunks"], "Unexpected KV chunking")
            info["chunked_requests_incl_warmup"] = len(ev["chunks"])
    if mode != "dp2":
        require(
            after["request_success_total"] == len(all_rows)
            and after["generation_tokens_total"] == sum(r["output_tokens"] for r in all_rows),
            "Serving counter mismatch",
        )
    return info, blocks


def contrasts():
    for execution in ("eager", "graph"):
        yield execution + "-default", execution + "-nccl"
        for mode in ("push", "hierarchical"):
            for base in ("default", "nccl"):
                yield execution + "-" + base, execution + "-" + mode
        yield execution + "-hierarchical", execution + "-push"
    for mode in ("default", "nccl", "push", "hierarchical"):
        yield "eager-" + mode, "graph-" + mode
    yield "graph-nccl", "graph-flashinfer"
    yield "graph-default", "graph-flashinfer"
    for exp in ("graph-push", "graph-hierarchical"):
        yield "graph-flashinfer", exp
    for exp in PD[1:]:
        yield "dp2", exp
    for exp in PD[2:]:
        yield "native", exp
    yield "fused", "pipeline"
    yield "fused", "int8-bulk"
    yield "pipeline", "int8"
    yield "int8-bulk", "int8"


def comparisons(data, outputs):
    table = {(x["arm"], x["clients"], x["prompt"]): x for x in data["serving"]}
    byrun = {(x["arm"], x["clients"], x["prompt"], x["round"]): x for x in data["runs"]}
    for (base, test), c, length in product(contrasts(), CLIENTS, LENGTHS):
        if (base, c, length) not in table or (test, c, length) not in table:
            continue
        left, right = table[base, c, length], table[test, c, length]
        ratios = []
        matched = compared = 0
        for r in REPS:
            a, b = byrun.get((base, c, length, r)), byrun.get((test, c, length, r))
            if a and b:
                ratios.append((b["output_tps"] / a["output_tps"] - 1) * 100)
                ref = outputs[base, c, length, r]
                exp = outputs[test, c, length, r]
                require(ref.keys() == exp.keys(), "Unmatched request IDs in paired run")
                compared += len(ref)
                matched += sum(ref[k] == exp[k] for k in ref)
        if not ratios:
            continue
        extra = {}
        for k in (
            "output_tps",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "ttft_p99_ms",
            "tpot_p50_ms",
            "tpot_p95_ms",
            "tpot_p99_ms",
            "latency_p95_ms",
            "content_gap_p95_ms",
            "second_event_gap_p95_ms",
        ):
            extra[k + "_delta_pct"] = (right[k] / left[k] - 1) * 100 if left[k] else None
        yield dict(
            reference=base,
            test=test,
            clients=c,
            prompt=length,
            paired_runs=len(ratios),
            paired_tps_min_pct=min(ratios),
            paired_tps_median_pct=statistics.median(ratios),
            paired_tps_max_pct=max(ratios),
            wins=sum(t > 0 for t in ratios),
            same_content_digest=matched,
            paired_prompts=compared,
            same_content_pct=matched * 100 / compared,
            goodput_delta_rps=right["goodput_rps"] - left["goodput_rps"],
            **extra,
        )


def topology(rows):
    tab = {
        (r["bytes"], r["execution"], r["backend"]): r["gpu_p50_us"]
        for r in rows
        if r["series"] == "tp_phb"
    }
    for b, exec_mode in product((2048, 8192, 32768), ("eager", "graph")):
        times = {
            k: v
            for (size, e, k), v in tab.items()
            if size == b and e == exec_mode and k.startswith("fixed-")
        }
        require(len(times) == 6, "Missing pair sweep")
        dynamic = tab[b, exec_mode, "hierarchical"]
        fastest = min(times, key=times.get)
        yield dict(
            bytes=b,
            execution=exec_mode,
            selected_us=dynamic,
            fastest=fastest,
            fastest_fixed_us=times[fastest],
            slowest_fixed_us=max(times.values()),
            regret_pct=(dynamic / times[fastest] - 1) * 100,
            **times,
        )


def analyze(root, partial=False):
    raw = root / "raw"
    hardware(raw)
    tables = {}
    ar = []
    for label in ("tp_auto", "tp_phb", "decode"):
        if not partial or (raw / "micro" / label / "ranks.jsonl").exists():
            ar.extend(collective(raw / "micro", label))
    tables["allreduce"] = ar
    tables["pairing"] = list(topology(ar))
    tables["kv"] = []
    for label in ("kv", "peer"):
        if not partial or (raw / "micro" / label / "samples.jsonl").exists():
            tables["kv"].extend(kv(raw / "micro", label))
    evidence, runs, pooled, targets = [], [], [], []
    outputs = {}
    raw_keys = set()
    for arm in (*ARMS, *PD):
        groups = defaultdict(list)
        for rep in REPS:
            d = raw / ("tp" if arm in ARMS else "pd/decode") / f"{arm}-{rep}"
            if partial and (
                not (d / "evidence.json").is_file()
                or (arm in PD and not (raw / "pd/prefill" / d.name / "evidence.json").is_file())
            ):
                continue
            proof, blocks = audit_deployment(raw, arm, rep)
            raw_keys.add(d)
            evidence.append(proof)
            for b, rows in blocks:
                outputs[arm, b["clients"], b["prompt"], rep] = {
                    r["seq"]: r["response_hash"] for r in rows
                }
                groups[b["clients"], b["prompt"]].append((b, rows))
                runs.append(dict(round=rep, order=b["order"], **summarize_blocks([(b, rows)])))
        for key in sorted(groups):
            if not partial:
                require(len(groups[key]) == len(REPS), "Missing replication")
            pooled.append(summarize_blocks(groups[key]))
            targets.extend(goodput_curve(groups[key]))
    if not partial:
        require(
            {p.parent for p in raw.rglob("requests.jsonl")} == raw_keys,
            "Unclassified raw requests",
        )
        require(len(runs) == 270 and len(evidence) == 45 and len(pooled) == 90, "Serving matrix")
        require(sum(r["requests"] for r in pooled) == 12960, "Serving request total")
    tables.update(evidence=evidence, runs=runs, serving=pooled, goodput=targets)
    tables["contrasts"] = list(comparisons(tables, outputs))
    return tables


def save_tables(root, tables):
    target = root / "summary"
    target.mkdir(exist_ok=True)
    for k, rows in tables.items():
        if rows:
            csvout(target / f"{k}.csv", rows)
    return target
