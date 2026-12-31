"""Matched client metrics with independent counter and dispatch checks."""

import random
import re
from collections import defaultdict
from statistics import median
from typing import NamedTuple

from benchmarks.p1.audit import utilization
from benchmarks.p1.load import PROFILES as P1_PROFILES
from benchmarks.p1.load import SHAPES
from benchmarks.p1.stats import ROOT, grouped, meets, quantile, read, records, require
from benchmarks.workload import block_order

from .check import EXACT
from .metrics import change, expected_plan, paired, pd_service, tp_service
from .pd import PROFILES

TP = ("flashinfer", "push", "push-grid", "push-auto")
PD = ("fused", "pipeline", "adaptive", "adaptive-window")
LONG = ("flashinfer", "push-auto")
CONFIRM = ("fused", "selective")
TRACE = ("fused", "adaptive")
TAIL = ("fused", "tail", "early-tail")
TAIL_ROUNDS = (9, 10)
POOL = ("stock", "fused", "tail")
POOL_ROUNDS = (11, 12, 13, 14)
POOL_BATCH = 224
INSPECT = {"inspect1024": 1024, "inspect224": POOL_BATCH}
INSPECT_ROUNDS = (15, 16)
DIAGNOSTICS = ("trace", "inspect")


class Verification(NamedTuple):
    """One exact replay of a block that contained a response difference."""

    prefix: str
    reference: str
    source: str
    rnd: int
    profile: str
    level: int
    arms: tuple[str, ...]
    threshold: int | None = None


BYTE_CHECKS = {
    item.prefix: item
    for item in (
        Verification(
            "verify",
            "replay",
            "verify",
            2,
            "document",
            2,
            ("fused", "adaptive", "adaptive-window"),
        ),
        Verification("audit", "pool", "batch", 12, "qa", 0, ("fused", "tail"), POOL_BATCH),
    )
}

SERVICES = {
    "tp": TP,
    "pd": PD,
    "long": LONG,
    "confirm": CONFIRM,
    "trace": TRACE,
    "inspect": tuple(INSPECT),
    "tail": TAIL,
    "pool": POOL,
    "mixed": POOL,
}
DECODE = ("tp", "long")
CONFIRM_ROUNDS = (4, 5, 6, 7)
TRACE_ROUNDS = (8,)
LONG_ROUNDS = tuple(range(11, 17))
FIELDS = ("ttft_p95_ms", "tpot_p95_ms", "out_tok_s", "goodput")
KEYS = ("pairs", "length_mismatch", "hash_mismatch")


def check_deployment_blocks(headers, profiles, rnd, *, only_level=None):
    """Reconstruct block order, prompt ranges and offering rates from P1."""
    rates = read(ROOT / "plan.json")
    matrix = [(p, j) for p in P1_PROFILES for j in range(len(rates[p]))]
    random.Random(451 + rnd).shuffle(matrix)
    expected = []
    for profile, level in matrix:
        if profile not in profiles or (only_level is not None and level != only_level):
            continue
        base = 100000000 + rnd * 1000000 + P1_PROFILES.index(profile) * 10000 + 100 * level
        expected.append((profile, rates[profile][level], rnd, base, 40, 57))
    fields = ("profile", "rate", "round", "base", "count", "overhead")
    require([tuple(h[k] for k in fields) for h in headers] == expected, "P1 traffic matrix")
    for i, h in enumerate(headers):
        require(h["seconds"] > 0 and h["clients"] is None, "open loop expected")
        if i:
            prev = headers[i - 1]
            require(h["epoch_ns"] >= prev["epoch_ns"] + prev["seconds"] * 1e9, "blocks overlap")


def pd_deployments(raw, paths):
    """One row per recorded deployment, counting each mixed request only once."""
    result = []
    sequence = []
    for path in paths:
        if not path.startswith("decode/") or not path.endswith("/blocks.jsonl"):
            continue
        name = path.split("/")[1]
        prefix, rest = name.split("-", 1)
        actual, n = rest.rsplit("-", 1)
        rnd = int(n)
        arm = "stock" if prefix == "stock" else actual
        headers = records(raw / path)
        check = BYTE_CHECKS.get(prefix)
        if check:
            require(rnd == check.rnd and arm in check.arms, "incorrect replay arm or round")
            version = check.source
            profiles = (check.profile,)
        elif prefix in INSPECT:
            require(actual == "fused" and rnd in INSPECT_ROUNDS, "unexpected UCX diagnostic")
            arm = prefix
            version = "batch"
            profiles = ("qa",)
        else:
            version = {
                "replay": "initial" if rnd < 4 else "selective",
                "trace": "selective",
                "tail": "split" if arm == "early-tail" else "tail",
                "stock": "batch",
                "pool": "batch",
            }[prefix]
            profiles = {
                "tail": ("rag", "document"),
                "pool": (*PROFILES, "mixed"),
                "stock": (*PROFILES, "mixed"),
            }.get(prefix, PROFILES)
        check_deployment_blocks(headers, profiles, rnd, only_level=check.level if check else None)
        record = dict(
            run=name,
            source=version,
            round=rnd,
            arm=arm,
            blocks=len(headers),
            n=sum(h["count"] for h in headers),
            successful=sum(h["successful"] for h in headers),
            timed=check is None and prefix != "trace" and prefix not in INSPECT,
            measured_block_seconds=sum(h["seconds"] for h in headers),
        )
        first, last = headers[0], headers[-1]
        sequence.append((first["epoch_ns"], last["epoch_ns"] + last["seconds"] * 1e9, record))
    prior_end = 0
    order = defaultdict(list)
    observed_order = defaultdict(list)
    for j, (start, end, row) in enumerate(sorted(sequence), 1):
        require(start >= prior_end, "overlapping PD measurements")
        prior_end = end
        result.append(dict(order=j, **row))
        if row["source"] == "batch" and row["timed"]:
            order[row["round"]].append(row["arm"])
        if row["arm"] in INSPECT:
            observed_order[row["round"]].append(row["arm"])
    if observed_order:
        a, b = INSPECT_ROUNDS
        require(
            observed_order == {a: list(INSPECT), b: list(reversed(INSPECT))},
            "wrong UCX diagnostic order",
        )
    # Each pair must have run in either order equally often.
    if order:
        require(set(order) == set(POOL_ROUNDS), "missing service restarts")
        for items in order.values():
            require(sorted(items) == sorted(POOL), "incomplete pool comparison")
        for i, a in enumerate(POOL):
            for b in POOL[:i]:
                require(
                    sum(x.index(a) < x.index(b) for x in order.values()) * 2 == len(order),
                    "unbalanced restart order",
                )
    return result


def check_tp_run(folder, arm, rnd, *, longer=False):
    cfg = read(folder / "config.json")
    require(
        (cfg["arm"], cfg["round"]) == ("graph-" + arm, rnd)
        and cfg["gpus"] == [0, 1, 2, 3]
        and cfg["role"] == "tp"
        and cfg["kv_mib"] == 2048
        and cfg["model"] == "Qwen/Qwen3-0.6B"
        and [cfg[k] for k in ("minimum", "waves", "limit")]
        == ([32, 18, 256] if longer else [36, 9, 64])
        and cfg["clients"] == ([1, 8] if longer else [1, 4, 8])
        and cfg["lengths"] == ([1024] if longer else [128, 1024])
        and len(cfg["devices"]) == 4
        and all(
            x["used_mib"] <= 1024 and x["gpu_util_pct"] <= 10 and "RTX PRO 5000 72GB" in x["name"]
            for x in cfg["devices"]
        ),
        "wrong TP run or busy GPUs",
    )
    summaries = records(folder / "blocks.jsonl")
    require(
        [(x["clients"], x["prompt"]) for x in summaries]
        == block_order(rnd, cfg["clients"], cfg["lengths"]),
        "changed block order",
    )
    data = records(folder / "requests.jsonl")
    warmup = records(folder / "warmup.jsonl")
    require(
        len(warmup) == (9 if longer else 17) and all(x["ok"] for x in warmup), "warmup failure"
    )
    stats = read(folder / "metrics.json")["after"]
    require(
        not stats["num_requests_running"]
        and not stats["num_requests_waiting"]
        and not stats["prefix_cache_hits_total"]
        and not stats["nixl_bytes"],
        "undrained or reused prefix",
    )
    ok = [x for x in warmup + data if x["ok"]]
    require(
        len(ok) == stats["request_success_total"]
        and sum(x["input_tokens"] for x in ok) == stats["prompt_tokens_total"]
        and sum(x["output_tokens"] for x in ok) == stats["generation_tokens_total"],
        "TP request and token counts",
    )
    for summary in summaries:
        c, n = summary["clients"], summary["prompt"]
        base = rnd * 10000000 + c * 100000 + n * 10
        require(
            summary["n"] == max(cfg["minimum"], c * cfg["waves"])
            and [x["seq"] for x in data if (x["clients"], x["prompt"]) == (c, n)]
            == list(range(base, base + summary["n"])),
            "wrong prompt sequence",
        )
    e = read(folder / "evidence.json")
    shapes = {}
    if arm == "flashinfer":
        tactics = {}
        tune = read(folder / "tune.json")
        require(
            tune["_metadata"]["flashinfer_version"] == cfg["versions"]["flashinfer-python"],
            "tuning version",
        )
        for key, value in tune.items():
            if key.startswith("("):
                match = re.search(r"\(\((\d+), 1024\)", key)
                require(match and "pcie_ipc_all_reduce" in key, "unexpected FI tuning key")
                tactics[int(match[1]) * 2048] = tuple(value[1])
        for key in e["host_dispatch"]:
            size, backend, *args = key.split("/")
            n = int(size)
            if n in EXACT[:-1]:
                require(backend == "fi_pcie_ipc_ar_comm" and len(args) == 2, "FI fallback")
                plan = (int(args[0]), *map(int, args[1].split("x")))
                require(plan == tactics[n], "launch differs from tuning")
                shapes[n] = (backend, *plan)
        require(
            all(x["dispatch"].get("fi_pcie_ipc_ar_comm") for x in e["dispatch"]),
            "missing FI rank",
        )
    else:
        require(e["backend"] == arm, "unexpected custom TP mode")
        for key in e["host_dispatch"]:
            phase, size, backend, *args = key.split("/")
            n = int(size)
            if phase == "capture":
                plan = expected_plan(arm, n)
                require(
                    backend == plan.name and args == [f"{plan.blocks}x{plan.threads}"],
                    "wrong graph launch",
                )
                shapes[n] = (backend, "", plan.blocks, plan.threads)
            elif backend == "fallback":
                require(n > 32768, "unexpected fallback")
    require(set(shapes) == set(EXACT[:-1]), "incomplete graph coverage")
    return [
        dict(arm=arm, round=rnd, kib=n // 1024, kernel=k, variant=v, blocks=b, threads=t)
        for n, (k, v, b, t) in sorted(shapes.items())
    ]


def compare(rows, requests, scenario):
    """Compare within a restart round and workload, never pool individual requests."""
    axis = "clients" if scenario in DECODE else "rate"
    arms = SERVICES[scenario]
    pairs = []
    for (rnd, n, level), gr in sorted(grouped(rows, "round", "input_tokens", axis).items()):
        index = {x["arm"]: x for x in gr}
        require(len(gr) == len(index) and set(index) == set(arms), "missing service arms")
        for j, name in enumerate(arms):
            for ref in arms[:j]:
                a, b = index[name], index[ref]
                r = dict(arm=name, control=ref, round=rnd, input_tokens=n)
                r[axis] = level
                key = rnd, n, level
                r.update(paired(requests[name][key], requests[ref][key], scenario))
                for field in FIELDS:
                    r[field + "_delta"] = a[field] - b[field]
                    r[field + "_pct"] = change(a[field], b[field])
                pairs.append(r)
    return pairs


def summarize_pairs(pairs, scenario):
    axis = "clients" if scenario in DECODE else "rate"
    for (arm, ref, n, level), gr in sorted(
        grouped(pairs, "arm", "control", "input_tokens", axis).items()
    ):
        r = dict(arm=arm, control=ref, input_tokens=n, rounds=len(gr))
        r[axis] = level
        for k in KEYS:
            r[k] = sum(x[k] for x in gr)
        for field in FIELDS:
            col = field + "_pct"
            vals = [x[col] for x in gr if x[col] is not None]
            diff = [x[field + "_delta"] for x in gr]
            # A zero control makes the percentage undefined. Always keep
            # the absolute delta and all rounds, including zero-goodput cases.
            r[field + "_delta"] = median(diff)
            for label, fn in (("", median), ("_min", min), ("_max", max)):
                r[col + label] = fn(vals) if len(vals) == len(gr) else None
            r[field + "_wins"] = sum(v < 0 if field.endswith("_ms") else v > 0 for v in diff)
        yield r


def matched_blocks(pairs):
    """One sensitivity check. Drop a whole workload block across all three arms."""

    def key(row):
        return row["round"], row["input_tokens"], row["rate"]

    excluded = {
        key(row)
        for row in pairs
        if row["hash_mismatch"] or row["length_mismatch"] or row["pairs"] != 40
    }
    keep = [row for row in pairs if key(row) not in excluded]
    for result in summarize_pairs(keep, "pool"):
        n, rate = result["input_tokens"], result["rate"]
        removed = sorted(rnd for rnd, size, level in excluded if size == n and level == rate)
        yield dict(**result, excluded_rounds=",".join(map(str, removed)))


def pd_target(scenario, arm):
    """Locate the original service files without disguising an untuned Fused as a new operator."""
    if scenario == "inspect":
        require(arm in INSPECT, "unrecognized UCX diagnostic")
        return arm, "fused"
    if scenario == "mixed":
        scenario = "pool"
    if scenario == "pool" and arm == "stock":
        return "stock", "fused"
    return (scenario if scenario in ("tail", "trace", "pool") else "replay"), arm


def check_pd_run(cfg, scenario, arm):
    prefix, actual = pd_target(scenario, arm)
    require(cfg["arm"] == actual, "incorrect service variant")
    require(
        cfg.get("ucx_split_batch_size")
        == (POOL_BATCH if prefix == "pool" else INSPECT.get(prefix)),
        "unexpected UCX pool threshold",
    )
    require(
        bool(cfg.get("trace_reads")) == (scenario in DIAGNOSTICS and cfg["role"] == "decode")
        and not cfg.get("verify_kv"),
        "observation in scored service run",
    )


def service(raw, scenario, rounds=(1, 2, 3)):
    require(scenario in SERVICES, "scenario")
    arms = SERVICES[scenario]
    axis = "clients" if scenario in DECODE else "rate"
    rows, usage, counter, samples = [], [], [], []
    requests = {k: {} for k in arms}
    plan = read(ROOT / "plan.json")
    profiles = {"tail": ("rag", "document"), "inspect": ("qa",)}.get(scenario, PROFILES)
    mixed = scenario == "mixed"
    expected = (
        {(tag, r) for tag in ("all", "chat") for r in plan["mixed"]}
        if mixed
        else {(SHAPES[k][0], r) for k in profiles for r in plan[k]}
    )
    versions = None
    for rnd in rounds:
        for arm in arms:
            if scenario in DECODE:
                folder = raw / f"graph-{arm}-{rnd}"
                block, req = tp_service(folder)
                usage.extend(check_tp_run(folder, arm, rnd, longer=scenario == "long"))
            else:
                prefix, actual = pd_target(scenario, arm)
                folder = raw / "decode" / f"{prefix}-{actual}-{rnd}"
                block, req, used, counts = pd_service(raw, actual, rnd, prefix, mixed=mixed)
                if scenario in ("pool", "mixed"):
                    require(counts["n"] == 600 and counts["warm"] == 9, "incomplete pool run")
                if scenario == "inspect":
                    require(counts["n"] == 120 and counts["warm"] == 9, "incomplete UCX trace")
                if arm != actual:
                    for row in (*block, *used, counts):
                        row["arm"] = arm
                require(
                    len(block) == len(expected)
                    and {(x["input_tokens"], x["rate"]) for x in block} == expected
                    and all(
                        (x["input_tokens"], x["max_output"])
                        in ((("all", None), ("chat", 128)) if mixed else SHAPES.values())
                        for x in block
                    ),
                    "PD profile matrix",
                )
                usage.extend(used)
                counter.append(counts)
                for role in ("prefill", "decode"):
                    node = raw / role / folder.name
                    node_cfg = read(node / "config.json")
                    check_pd_run(node_cfg, scenario, arm)
                    require(
                        node_cfg["versions"] == read(folder / "config.json")["versions"],
                        "P/D version mismatch",
                    )
                    if mixed:
                        # Hardware and connector counts belong to the entire deployment.
                        continue
                    series = records(node / "samples.jsonl")
                    for h in records(folder / "blocks.jsonl"):
                        samples.append(
                            dict(
                                arm=arm,
                                round=rnd,
                                role=role,
                                input_tokens="mixed"
                                if h["profile"] == "mixed"
                                else SHAPES[h["profile"]][0],
                                rate=h["rate"],
                                **utilization(series, h),
                            )
                        )
            cfg = read(folder / "config.json")
            if "versions" in cfg:
                versions = versions or cfg["versions"]
                require(versions == cfg["versions"], "service runtime mismatch")
            require(not set(req).intersection(requests[arm]), "duplicate workload")
            requests[arm].update(req)
            rows.extend(block)
    pairs = compare(rows, requests, scenario)
    summary = []
    for (arm, n, level), gr in sorted(grouped(rows, "arm", "input_tokens", axis).items()):
        require(len(gr) == len(rounds), "wrong number of service rounds")
        r = dict(arm=arm, input_tokens=n, rounds=len(gr))
        r[axis] = level
        for k in ("n", "failed", "tokens" if scenario in DECODE else "generated_tokens"):
            r[k] = sum(x[k] for x in gr)
        for field in FIELDS:
            r[field] = median(x[field] for x in gr)
        combined = [item for x in gr for item in requests[arm][x["round"], n, level]]
        ok = [item for item in combined if item["ok"]]
        seconds = sum(x["seconds"] for x in gr)
        r["pooled_ttft_p95_ms"] = quantile([x["ttft_ms"] for x in ok], 0.95)
        r["pooled_tpot_p95_ms"] = quantile([x["tpot_ms"] for x in ok], 0.95)
        r["pooled_out_tok_s"] = sum(x["output_tokens"] for x in ok) / seconds
        good = sum(meets(x, (500, 15) if scenario not in DECODE else (100, 10)) for x in combined)
        r["pooled_slo"] = good
        r["pooled_goodput"] = good / seconds
        summary.append(r)
    tables = {
        "service-rounds": sorted(
            rows, key=lambda x: (x["round"], x["input_tokens"], x[axis], x["arm"])
        ),
        "service": summary,
        "paired-rounds": pairs,
        "paired": list(summarize_pairs(pairs, scenario)),
    }
    if mixed:
        # "all" includes the "chat" rows. Do not count GPU activity or dispatch twice.
        tables = {
            key: [
                {("cohort" if k == "input_tokens" else k): v for k, v in row.items()}
                for row in table
            ]
            for key, table in tables.items()
        }
    else:
        tables["dispatch"] = usage
    if counter and not mixed:
        tables["counters"] = counter
        tables["gpu"] = samples
    return {scenario + "-" + k: v for k, v in tables.items()}


def repeat_control(raw, arms=("push-auto", "flashinfer", "push")):
    """Exact first-round inputs, independent restarts. Excluded from speed estimates."""
    pairs = []
    for arm in arms:
        key = "graph-" + arm + "-1"
        first = raw / key
        _rows, reference = tp_service(first)
        other = raw / (key + "-repeat")
        check_tp_run(other, arm, 1)
        _rows, test = tp_service(other)
        for (_, n, c), block in sorted(test.items()):
            r = dict(arm=arm, input_tokens=n, clients=c)
            r.update(paired(block, reference[1, n, c], "tp"))
            pairs.append(r)
    return pairs


def matched_rounding(raw, rounds=(1, 2, 3)):
    """Replays the original prompt matrix. Compare response digests only."""
    result, launches = [], []
    for rnd in rounds:
        path = raw / f"graph-push-bf16-{rnd}"
        launches.extend(check_tp_run(path, "push-bf16", rnd))
        _, case = tp_service(path)
        cfg = read(path / "config.json")
        for other in ("flashinfer", "push-auto"):
            folder = raw / f"graph-{other}-{rnd}"
            require(read(folder / "config.json")["versions"] == cfg["versions"], "version drift")
            _, reference = tp_service(folder)
            require(set(case) == set(reference), "matched matrix")
            for key, block in sorted(case.items()):
                _, n, c = key
                delta = paired(block, reference[key], "tp")
                require(
                    delta["pairs"] == len(block) and not delta["length_mismatch"],
                    "unmatched outputs",
                )
                result.append(
                    dict(
                        round=rnd,
                        arm="push-bf16",
                        control=other,
                        input_tokens=n,
                        clients=c,
                        **delta,
                    )
                )
    return result, launches
