"""Rebalance the six-GPU reference run without changing max_tokens or engine code.

For each of the three rounds, two cyclic permutations complement the original
policy assignment. Each policy sees the same three 96-request prefix blocks
in its own set of deployments, occupying each within-case position once.
"""

from itertools import product

from .joint import TRACES, rotated
from .load import STRATEGIES
from .serving import gain, gateway, policy_rollup
from .stats import RAW, aggregate, blocks, grouped, meets, read, records, reduce_requests, require

ORDERS = [rotated(list(STRATEGIES), i) for i in range(3)]
ROUNDS = (4, 5, 6)


def pair_requests(a, b):
    """Pair on design parameters, keeping failures and variable responses visible."""
    pairs = list(zip(a, b, strict=True))
    fields = ("seq", "prompt", "limit", "position", "planned_us")
    require(
        all(all(x[k] == y[k] for k in fields) for x, y in pairs),
        "different crossover requests",
    )
    ok = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
    return dict(
        n=len(pairs),
        paired_success=len(ok),
        changed_length=sum(x["output_tokens"] != y["output_tokens"] for x, y in ok),
        changed_digest=sum(x["response_hash"] != y["response_hash"] for x, y in ok),
        changed_route=sum(x["deployment"] != y["deployment"] for x, y in ok),
        tokens_reference=sum(x["output_tokens"] for x, y in ok),
        tokens_variant=sum(y["output_tokens"] for x, y in ok),
        gained_slo=sum(not meets(x) and meets(y) for x, y in pairs),
        lost_slo=sum(meets(x) and not meets(y) for x, y in pairs),
    )


def deployment_grid(raw, cases):
    grid = {}
    reference = None
    for base in (raw, raw / "crossover"):
        for file in sorted((base / "gateway").glob("*/complete.json")):
            cfg = read(file.parent / "config.json")
            if base == raw and (cfg["arrival"] != "open" or cfg["pair"] != "ref"):
                continue
            rnd = cfg["round"]
            require(cfg["strategies"] in ORDERS, "non-cyclic assignment")
            rotation = ORDERS.index(cfg["strategies"])
            require(
                cfg["pair"] == "ref"
                and cfg["arrival"] == "open"
                and cfg["count"] == 96
                and cfg["cases"] == cases
                and (rotation == 0) == (base == raw),
                "incorrect crossover design",
            )
            fixed = {k: v for k, v in cfg.items() if k not in ("round", "strategies")}
            if reference is None:
                reference = fixed
            require(fixed == reference, "gateway settings changed across rotations")
            require((rnd, rotation) not in grid, "duplicate crossover rotation")
            grid[rnd, rotation] = (base, file.parent)
    require(set(grid) == set(product(ROUNDS, range(3))), "missing crossover rotation")
    return grid


def pool(entries):
    """Pool the three disjoint blocks, summing measured wall times without idle gaps."""
    ordered = sorted(entries, key=lambda x: x[0]["rotation"])
    tags = [v for v, _, _ in ordered]
    checks = [v["position"] for v in tags]
    require(
        [v["rotation"] for v in tags] == [0, 1, 2] and sorted(checks) == [0, 1, 2],
        "rotation balance",
    )
    rows = [r for _, _, batch in ordered for r in batch]
    require(len(rows) == len({r["seq"] for r in rows}) == 288, "prefix balance")
    require(len({h["overhead"] for _, h, _ in ordered}) == 1, "different templates")
    header = dict(seconds=sum(h["seconds"] for _, h, _ in ordered), count=len(rows))
    source = {f"source{i}": t["run"] for i, t in enumerate(tags)}
    common = {k: tags[0][k] for k in ("round", "case", "strategy", "rate", "pair")}
    return dict(**common, **source, **reduce_requests(header, rows))


def audit_window(row, h, probes, trace, ttl):
    """Publication times bound freshness. The proxy's exact read time isn't logged."""
    start = h["mono"]
    end = start + h["seconds"]
    chosen = [x for x in trace if start <= x["at"] < end + 0.0001 and not x["chosen"]]
    require(len(chosen) == row["no_choice"], "fallback coverage")
    delays = []
    stale = 0
    for event in chosen:
        t = event["at"]
        latest = []
        for name in ("cluster-a", "cluster-pd"):
            usable = [
                s for s in probes if s["deployment"] == name and s["sample"] and s["time"] <= t
            ]
            if usable:
                last = max(usable, key=lambda q: q["time"])
                if t - last["sample"]["at"] <= ttl:
                    latest.append(last["time"])
        if latest:
            delays.append((t - max(latest)) * 1000)
        else:
            stale += 1
    published = [q for q in probes if start <= q["time"] < end and q["sample"]]
    return dict(
        base=h["base"],
        stale_seconds=ttl,
        fallback_without_recent_publication=stale,
        fallback_with_recent_publication=len(delays),
        fallback_recent_pub_max_ms=max(delays, default=None),
        first_fallback_ms=(chosen[0]["at"] - start) * 1000 if chosen else None,
        last_fallback_ms=(chosen[-1]["at"] - start) * 1000 if chosen else None,
        max_sample_to_publish_ms=max(
            ((q["time"] - q["sample"]["at"]) * 1000 for q in published), default=None
        ),
    )


def sensitivity(windows, decisions):
    """Drop matched prefixes or whole rounds across policies, never only slow requests."""
    flagged = [
        v
        for v in decisions
        if v["no_choice"] or v["scrape_errors"] or v["complete_scores"] < v["decisions"]
    ]
    bases = {v["base"] for v in flagged}
    rounds = {v["round"] for v in flagged}
    out = []
    for rule in ("all", "exclude_matched_prefix", "exclude_affected_round"):
        for (case,), group in grouped(windows, "case").items():
            eligible = [
                v
                for v in group
                if not (
                    rule == "exclude_matched_prefix"
                    and v["base"] in bases
                    or rule == "exclude_affected_round"
                    and v["round"] in rounds
                )
            ]
            strata = grouped(eligible, "round", "base")
            require(
                all(
                    len(g) == 3 and {v["strategy"] for v in g} == set(STRATEGIES)
                    for g in strata.values()
                ),
                "partial matched group",
            )
            for s in STRATEGIES:
                kept = [v for v in eligible if v["strategy"] == s]
                n = sum(r["n"] for r in kept)
                duration = sum(r["seconds"] for r in kept)
                good = sum(r["slo"] for r in kept)
                out.append(
                    dict(
                        case=case,
                        rule=rule,
                        strategy=s,
                        blocks=len(kept),
                        n=n,
                        slo=good,
                        attain_pct=100 * good / n if n else None,
                        seconds=duration,
                        pooled_goodput=good / duration if duration else None,
                    )
                )
    return out


def tables(raw=RAW):
    cases = read(raw.parent / "confirmation.json")
    grid = deployment_grid(raw, cases)
    proofs, windows, decisions, targets, gpus = [], [], [], [], []
    by_block = {}
    samples = []
    for (rnd, rotation), (base, folder) in sorted(grid.items()):
        destinations = []
        rows, trace, readings, proof = gateway(base, folder, destinations)
        if rotation:
            proofs.append({**proof, "purpose": "crossover"})
        for export, items in ((targets, destinations), (gpus, readings)):
            export.extend({**r, "rotation": rotation} for r in items)
        probes = records(folder / "samples.jsonl")
        raw_traces = {s: records(folder / file) for s, file in TRACES.items()}
        ttl = read(folder / "config.json")["opts"]["scheduler"]["stale_seconds"]
        audit = {(x["case"], x["strategy"]): x for x in trace}
        lookup = {(r["case"], r["strategy"]): r for r in rows}
        batch = [(h, s, b) for s in STRATEGIES for h, b in blocks(folder / s)]
        for (name,), events in grouped([x[0] for x in batch], "profile").items():
            timeline = sorted(events, key=lambda h: h["mono"])
            require(
                len(timeline) == 3
                and all(
                    x["mono"] + x["seconds"] <= y["mono"]
                    for x, y in zip(timeline, timeline[1:], strict=False)
                ),
                "overlapping crossover windows",
            )
            positions = {h["base"]: idx for idx, h in enumerate(timeline)}
            for h, s, b in batch:
                if h["profile"] != name:
                    continue
                v = dict(
                    **lookup[name, s],
                    rotation=rotation,
                    position=positions[h["base"]],
                    base=h["base"],
                )
                decision = audit[name, s]
                extra = audit_window(decision, h, probes, raw_traces.get(s, []), ttl)
                decisions.append({**decision, "rotation": rotation, **extra})
                windows.append(v)
                samples.append((v, h, b))
                key = (rnd, name, h["base"], s)
                require(key not in by_block, "duplicate crossover block")
                by_block[key] = (v, h, b)
    for role in ("tp", "prefill", "decode"):
        dirs = {p.name for p in (raw / "crossover/services" / role).iterdir() if p.is_dir()}
        require(dirs == {x["run"] for x in proofs}, "crossover service records")
    require(len(proofs) == 6 and len(samples) == 27 * len(cases), "incorrect crossover count")
    paired = []
    for (rnd, name, base, s), (v, h, b) in sorted(by_block.items()):
        if s == "baseline":
            continue
        ref, old, a = by_block[rnd, name, base, "baseline"]
        require(
            old["overhead"] == h["overhead"] and old["rate"] == h["rate"], "unmatched crossover"
        )
        matched = pair_requests(a, b)
        require(matched["gained_slo"] - matched["lost_slo"] == v["slo"] - ref["slo"], "SLO flips")
        paired.append(
            dict(
                round=rnd,
                case=name,
                base=base,
                strategy=s,
                reference=ref["run"],
                run=v["run"],
                reference_position=ref["position"],
                position=v["position"],
                **matched,
            )
        )
    runs = []
    for rnd, case, s in product(ROUNDS, cases, STRATEGIES):
        subset = [
            (v, h, b)
            for v, h, b in samples
            if (v["round"], v["case"], v["strategy"]) == (rnd, case["profile"], s)
        ]
        runs.append(pool(subset))
    for metric in ("ok", "generated_tokens", "slo", "slo_gap100"):
        require(
            sum(r[metric] for r in targets) == sum(r[metric] for r in runs),
            "destination accounting",
        )
    return {
        "crossover-deployments": proofs,
        "crossover-windows": windows,
        "crossover-decisions": decisions,
        "crossover-sensitivity": sensitivity(windows, decisions),
        "crossover-gpu": gpus,
        "crossover-targets": targets,
        "crossover-runs": runs,
        "crossover-paired": paired,
        "crossover": aggregate(runs, ("pair", "strategy", "case", "rate")),
        "crossover-policy": gain(runs, ("pair", "case", "rate"), "strategy", "baseline"),
        "crossover-routes": policy_rollup(runs),
    }
