"""Reconstruct matched service experiments and export transparent per-deployment rows."""

from statistics import median

from .audit import account, check_request, decisions, expected_nixl, utilization
from .controls import REPLAY_OUTPUT
from .joint import PAIRS, TRACES, matrix
from .load import LEVELS, PROFILES
from .stats import RAW, aggregate, blocks, grouped, read, records, reduce_requests, require


def gsm_account(root=RAW):
    out = []
    for f in sorted((root / "services/decode").glob("*/gsm.jsonl")):
        d = f.parent
        gs = [read(d / "calibration.json"), *records(f)]
        rows = [
            dict(input_tokens=x["prompt_tokens"], output_tokens=x["completion_tokens"], ok=True)
            for x in gs
        ]
        out.append(
            account(
                root / "services",
                d.name,
                read(d / "config.json")["arm"],
                "gsm",
                rows[:1],
                rows[1:],
            )
        )
    return out


def sample_rows(root, run, roles):
    return {role: records(root / "services" / role / run / "samples.jsonl") for role in roles}


def gateway(root, folder, targets=None, *, capped=False):
    name = folder.name
    require(read(folder / "complete.json")["verified"], (name, "incomplete deployment"))
    cfg = read(folder / "config.json")
    arm, tp = cfg["arms"]
    purpose = "joint" if cfg["arrival"] == "closed" else "confirm"
    if capped:
        require(purpose == "confirm" and cfg["pair"] == "ref", "wrong recheck service")
    require(PAIRS[cfg["pair"]] == (arm, tp), "operator pair")
    require(
        cfg["weights"] == {"a": 2, "pd": 1}
        and not cfg["gateway_retries"]
        and not cfg["health_checks"],
        "gateway settings",
    )
    probes = records(folder / "samples.jsonl")
    require(
        {x["deployment"] for x in probes if x["sample"]} == {"cluster-a", "cluster-pd"},
        "incomplete worker telemetry",
    )
    samples = sample_rows(root, name, ["tp", "prefill", "decode"])
    formal, warm, runs, routes, gpu = [], [], [], [], []
    layout = {
        (s, base): q for s, base, q in matrix(cfg["strategies"], cfg["round"], cfg["cases"])
    }
    for s in cfg["strategies"]:
        d = folder / s
        trace = records(folder / TRACES[s]) if s in TRACES else []
        warm.extend(records(d / "warmup.jsonl"))
        cases = set()
        for h, b in blocks(d):
            if capped:
                require(
                    h["profile"] == "generation" and h["rate"] is not None, "wrong capped replay"
                )
                check_request(h, b, expected_shapes=[(128, REPLAY_OUTPUT)] * len(b))
            else:
                check_request(h, b)
            target = layout.pop((s, h["base"]), None)
            require(
                target and all(h[k] == target.get(k) for k in ("profile", "clients", "rate")),
                ("gateway design drift", name, s),
            )
            key = h["profile"] if h["rate"] else "C" + str(h["clients"])
            require(
                key not in cases and cfg["count"] == len(b) and cfg["round"] == h["round"],
                (name, s, key),
            )
            cases.add(key)
            formal.extend(b)
            tags = dict(
                run=name,
                purpose="recheck" if capped else purpose,
                pair=cfg["pair"],
                strategy=s,
                case=key,
                rate=h["rate"],
                round=h["round"],
            )
            route = decisions(s, h, b, trace)
            interval = [x for x in probes if h["mono"] <= x["time"] < h["mono"] + h["seconds"]]
            route.update(
                telemetry=len(interval), scrape_errors=sum(bool(x["error"]) for x in interval)
            )
            routes.append({**tags, **route})
            runs.append({**tags, **reduce_requests(h, b)})
            if targets is not None:
                for site in ("cluster-a", "cluster-pd"):
                    delivered = [q for q in b if q["ok"] and q["deployment"] == site]
                    if not delivered:
                        continue
                    part = reduce_requests({**h, "count": len(delivered)}, delivered)
                    targets.append(
                        {
                            **tags,
                            "target": site,
                            "window_s": h["seconds"],
                            "prompt_tokens": sum(x["input_tokens"] for x in delivered),
                            "long_prompts": sum(x["prompt"] >= 1024 for x in delivered),
                            **{
                                k: part[k]
                                for k in (
                                    "ok",
                                    "generated_tokens",
                                    "short_outputs",
                                    "slo",
                                    "slo_gap100",
                                    "ttft_p50_ms",
                                    "ttft_p95_ms",
                                    "tpot_p95_ms",
                                    "max_gap_p95_ms",
                                    "e2e_p95_ms",
                                )
                            },
                        }
                    )
            for role, series in samples.items():
                gpu.append({**tags, "role": role, **utilization(series, h)})
        require(len(cases) == len(cfg["cases"]), (name, "missing loads"))
    require(
        len({r["seq"] for r in formal + warm}) == len(formal + warm), (name, "prefix collision")
    )
    require(not layout, "missing scheduled windows")
    proof = account(root / "services", name, arm, purpose, warm, formal, tp)
    if capped:
        proof["purpose"] = "recheck"
    return runs, routes, gpu, proof


def boundary(root, folder, plan):
    name = folder.name
    cfg = read(folder / "config.json")
    arm = cfg["arm"]
    samples = sample_rows(root, name, ["prefill", "decode"])
    runs, gpu, formal, offered = [], [], [], set()
    warm = records(folder / "warmup.jsonl")
    for h, b in blocks(folder):
        check_request(h, b)
        formal.extend(b)
        profile, rate = h["profile"], h["rate"]
        level = LEVELS[plan[profile].index(rate)] if rate else None
        require((profile, level) not in offered and (rate is None or h["count"] == 40), name)
        offered.add((profile, level))
        tags = dict(run=name, arm=arm, round=h["round"], profile=profile, level=level, rate=rate)
        payload = expected_nixl(arm, [x for x in b if x["ok"]])
        planned = expected_nixl(arm, [{"input_tokens": x["prompt"]} for x in b])
        runs.append(
            {
                **tags,
                "payload_bytes": payload,
                "offered_mib_per_request": planned / len(b) / 2**20,
                "offered_gib_s": planned / len(b) * rate / 2**30 if rate is not None else None,
                "delivered_gib_s": payload / h["seconds"] / 2**30,
                **reduce_requests(h, b),
            }
        )
        for role, series in samples.items():
            gpu.append({**tags, "role": role, **utilization(series, h)})
    pilot = all(x["rate"] is None for x in runs)
    require(
        len(runs) == len(PROFILES) * (1 if pilot else len(LEVELS)),
        (name, "expected full set of blocks"),
    )
    require(len({x["seq"] for x in formal + warm}) == len(formal + warm), "reused prefix")
    proof = account(root / "services", name, arm, "boundary", warm, formal)
    return runs, gpu, proof, pilot


def gain(rows, by, treatment, reference):
    """Per-repetition contrasts against the matching backend or policy."""
    out = []
    for key, g in grouped(rows, *by).items():
        ref = {r["round"]: r for r in g if r[treatment] == reference}
        require(len(ref) == 3, ("missing comparator", reference, key))
        for (name,), group in grouped(g, treatment).items():
            if name == reference:
                continue
            require(
                {r["round"] for r in group} == set(ref) and len(group) == 3,
                ("missing repetitions", name, key),
            )
            v = dict(zip(by, key, strict=True))
            v.update(variant=name, reference=reference)
            for field in (
                "out_tok_s",
                "goodput",
                "attain_pct",
                "ttft_p95_ms",
                "tpot_p95_ms",
                "attain_gap100_pct",
                "goodput_gap100",
                "max_gap_p95_ms",
            ):
                pairs = [(r[field], ref[r["round"]][field]) for r in group]
                diffs = [a - b for a, b in pairs]
                ratio = [100 * (a / b - 1) for a, b in pairs if b > 0]
                v[field + "_difference"] = median(diffs)
                v[field + "_delta_pct"] = median(ratio) if len(ratio) == 3 else None
                lower = field.endswith("_ms")
                v[field + "_improved_in"] = sum(x < 0 if lower else x > 0 for x in diffs)
            out.append(v)
    return out


def policy_rollup(rows):
    """Keep operator pair and repetition fixed inside each treatment contrast."""
    baseline = {
        (r["case"], r["pair"], r["round"]): r for r in rows if r["strategy"] == "baseline"
    }
    report = []
    for (case, strategy), group in grouped(rows, "case", "strategy").items():
        pairs = [(r, baseline[case, r["pair"], r["round"]]) for r in group]
        count = sum(x["n"] for x in group)
        passed = sum(x["slo"] for x in group)
        routed = sum(x["routed_pd"] for x in group)
        ok = sum(x["ok"] for x in group)
        line = dict(
            case=case,
            strategy=strategy,
            blocks=len(group),
            n=count,
            ok=ok,
            slo=passed,
            attain_pct=100 * passed / count,
            routed_pd=routed,
            route_pd_pct=100 * routed / ok,
            generated_tokens=sum(x["generated_tokens"] for x in group),
            short_outputs=sum(x["short_outputs"] for x in group),
            mean_output=sum(x["generated_tokens"] for x in group) / ok,
            slo_gap100=sum(x["slo_gap100"] for x in group),
        )
        for field in (
            "out_tok_s",
            "ttft_p95_ms",
            "tpot_p95_ms",
            "goodput",
            "goodput_strict",
            "goodput_loose",
        ):
            line[field] = median(x[field] for x in group)
            changes = [100 * (a[field] / b[field] - 1) for a, b in pairs if b[field] > 0]
            line[field + "_delta_pct"] = median(changes) if len(changes) == len(group) else None
            line[field + "_improved_in"] = sum(
                a[field] < b[field] if field.endswith("_ms") else a[field] > b[field]
                for a, b in pairs
            )
        report.append(line)
    return report


TRANSFER_PAIRS = (
    ("fused", "native"),
    ("pipeline", "fused"),
    ("int8-bulk", "fused"),
    ("int8", "pipeline"),
    ("int8", "int8-bulk"),
)


def output_pairs(root, runs, contrasts=None):
    """Pair by synthetic request ID to quantify early stops and generated work."""
    data = {}
    lookup = {}
    for h in runs:
        lookup[h["run"], h["profile"], h["rate"]] = h
    for run in sorted({r["run"] for r in runs}):
        for h, b in blocks(root / "services/decode" / run):
            r = lookup[run, h["profile"], h["rate"]]
            data[r["arm"], r["profile"], r["level"], r["round"]] = b
    out = []
    matches = (
        (arm, shape, level, rnd, b, ref)
        for (arm, shape, level, rnd), b in data.items()
        for ref in (
            ["dp2"] if contrasts is None else [base for op, base in contrasts if op == arm]
        )
    )
    for arm, shape, level, rnd, b, ref in matches:
        a = data[ref, shape, level, rnd]
        pairs = list(zip(a, b, strict=True))
        for x, y in pairs:
            require(
                all(x[k] == y[k] for k in ("seq", "prompt", "limit", "planned_us")),
                "nonidentical replay",
            )
        ok = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
        diff_length = sum(x["output_tokens"] != y["output_tokens"] for x, y in ok)
        diff_digest = sum(x["response_hash"] != y["response_hash"] for x, y in ok)
        out.append(
            dict(
                arm=arm,
                reference=ref,
                profile=shape,
                level=level,
                round=rnd,
                paired=len(ok),
                changed_length=diff_length,
                changed_digest=diff_digest,
                length_matched_block=(len(ok) == len(pairs) and diff_length == 0),
                digest_matched_block=(len(ok) == len(pairs) and diff_digest == 0),
                shorter_than_limit=sum(y["output_tokens"] < y["limit"] for x, y in ok),
                tokens_reference=sum(x["output_tokens"] for x, y in ok),
                tokens_served=sum(y["output_tokens"] for x, y in ok),
            )
        )
    return out


def transfer_gains(root, runs):
    """Within 1P1D, separate staging, pipelining and quantization comparisons."""
    aligned = output_pairs(root, runs, TRANSFER_PAIRS)
    groups = grouped(aligned, "arm", "reference", "profile", "level")
    out = []
    for arm, base in TRANSFER_PAIRS:
        pair = [r for r in runs if r["arm"] in (arm, base)]
        for row in gain(pair, ("profile", "level", "rate"), "arm", base):
            streams = groups[arm, base, row["profile"], row["level"]]
            require(len(streams) == 3, "incomplete transfer pairs")
            row["length_matched_rounds"] = sum(x["length_matched_block"] for x in streams)
            row["digest_matched_rounds"] = sum(x["digest_matched_block"] for x in streams)
            for k in (
                "paired",
                "changed_length",
                "changed_digest",
                "tokens_reference",
                "tokens_served",
            ):
                row[k] = sum(x[k] for x in streams)
            out.append(row)
    return out


def gateway_output_pairs(root, runs, holdout):
    """Contrast identical IDs under different operators at a fixed policy."""
    out = []
    for (strategy, rnd), group in grouped(runs, "strategy", "round").items():
        lookup = {}
        for run, pair in grouped(group, "run", "pair"):
            for h, requests in blocks(root / "gateway" / run / strategy):
                case = h["profile"] if h["rate"] else "C" + str(h["clients"])
                lookup[pair, case, h["rate"]] = requests
        for r in group:
            if r["pair"] == "ref":
                continue
            refs = ["ref", "fi-fused"] if holdout and r["pair"] == "both" else ["ref"]
            for ref in refs:
                a = lookup[ref, r["case"], r["rate"]]
                b = lookup[r["pair"], r["case"], r["rate"]]
                pairs = list(zip(a, b, strict=True))
                require(
                    all(
                        all(x[k] == y[k] for k in ("seq", "planned_us", "prompt", "limit"))
                        for x, y in pairs
                    ),
                    "unaligned gateway replay",
                )
                ok = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
                changed = sum(x["output_tokens"] != y["output_tokens"] for x, y in ok)
                out.append(
                    dict(
                        strategy=strategy,
                        round=rnd,
                        case=r["case"],
                        rate=r["rate"],
                        reference=ref,
                        variant=r["pair"],
                        paired=len(ok),
                        changed_length=changed,
                        length_matched_block=len(ok) == len(pairs) and changed == 0,
                        changed_digest=sum(
                            x["response_hash"] != y["response_hash"] for x, y in ok
                        ),
                        changed_route=sum(x["deployment"] != y["deployment"] for x, y in ok),
                        tokens_reference=sum(x["output_tokens"] for x, y in ok),
                        tokens_variant=sum(y["output_tokens"] for x, y in ok),
                    )
                )
    return out


def gateway_tables(root, complete):
    data = []
    routes = []
    gpu = []
    proofs = []
    targets = []
    for cfg in sorted((root / "gateway").glob("*/complete.json")):
        r, t, g, p = gateway(root, cfg.parent, targets)
        data.extend(r)
        routes.extend(t)
        gpu.extend(g)
        proofs.append(p)
    tables = {}
    if data:
        tables["route-evidence"] = routes
        tables["gateway-gpu"] = gpu
        tables["gateway-targets"] = targets
        for key in ("ok", "generated_tokens", "slo", "slo_gap100"):
            require(
                sum(q[key] for q in targets) == sum(q[key] for q in data),
                ("unattributed responses", key),
            )
    for task in ("joint", "confirm"):
        rows = [r for r in data if r["purpose"] == task]
        if not rows:
            require(not complete, task)
            continue
        fields = ("pair", "strategy", "case", "rate")
        tables[task + "-runs"] = rows
        summary = aggregate(rows, fields)
        tables[task] = summary
        if complete:
            require(all(x["rounds"] == 3 for x in summary), (task, "replication"))
            tables[task + "-routes"] = policy_rollup(rows)
            tables[task + "-policy"] = gain(
                rows, ("pair", "case", "rate"), "strategy", "baseline"
            )
            tables[task + "-operators"] = gain(rows, ("strategy", "case", "rate"), "pair", "ref")
            tables[task + "-outputs"] = gateway_output_pairs(root, rows, task == "confirm")
            if task == "confirm":
                tables["confirm-tp"] = gain(
                    [r for r in rows if r["pair"] != "ref"],
                    ("strategy", "case", "rate"),
                    "pair",
                    "fi-fused",
                )
    return tables, proofs


def boundary_tables(root, complete):
    runs = []
    probes = []
    pilot = []
    proofs = []
    plan = read(root.parent / "plan.json") if (root.parent / "plan.json").is_file() else None
    for f in sorted((root / "services/decode").glob("*/blocks.jsonl")):
        b, g, p, scout = boundary(root, f.parent, plan)
        (pilot if scout else runs).extend(b)
        probes.extend(g)
        proofs.append(p)
    tables = {}
    if pilot:
        tables["calibration"] = pilot
        tables["boundary-gpu"] = probes
    if runs:
        tables["boundary-runs"] = runs
        tables["boundary"] = aggregate(runs, ("arm", "profile", "level", "rate"))
        if complete:
            require(len(pilot) == 6 and len(runs) == 6 * 3 * 6 * 3, "incomplete sweep")
            tables["boundary-outputs"] = output_pairs(root, runs)
            tables["boundary-transfer"] = transfer_gains(root, runs)
            tables["boundary-gains"] = gain(runs, ("profile", "level", "rate"), "arm", "dp2")
    elif complete:
        raise ValueError("Missing sweep")
    return tables, proofs


def tables(root=RAW, complete=True):
    ga, proof1 = gateway_tables(root, complete)
    bu, proof2 = boundary_tables(root, complete)
    results = gsm_account(root) + proof1 + proof2
    if complete:
        require(len(results) == len({r["run"] for r in results}), "duplicate service records")
        for role in ("prefill", "decode", "tp"):
            paths = {p.name for p in (root / "services" / role).iterdir() if p.is_dir()}
            require(
                paths == {r["run"] for r in results if role != "tp" or r["tp"]},
                ("unaligned", role),
            )
    return {**ga, **bu, "deployments": results}
