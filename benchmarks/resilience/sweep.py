"""Conservative offline verification of a predeclared rate × seed matrix."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from benchmarks.capacity.probe import TEMPLATE_ID, workload_order
from benchmarks.capacity.report import VERSION, number

from .fleet_report import FLEET_SCHEMA, analyze_fleet
from .report import SCHEMA, analyze, confirmed_restore, phase

SWEEP_SCHEMA = "infershuttle.resilience.sweep/v1"
_BAD_INPUT = (
    KeyError,
    TypeError,
    IndexError,
    ValueError,
    OverflowError,
    AttributeError,
    RecursionError,
)


class Inconsistent(ValueError):
    """Errors with a public, data-free reason."""


def _check(ok, reason):
    if not ok:
        raise Inconsistent(reason)


def _object(pairs):
    fields = dict(pairs)
    _check(len(fields) == len(pairs), "duplicate_json_key")
    return fields


def _finite(_):
    raise Inconsistent("non_finite_number")


def _plan(rates, seeds, scope, source, floor):
    _check(
        scope in ("single", "fleet") and source in ("inference", "simulation"), "invalid_scope"
    )
    _check(rates and seeds, "empty_plan")
    for rate in rates:
        number(rate, "rate", 0.01, 10_000)
    for seed in seeds:
        number(seed, "seed", 0, 2**31 - 1, integer=True)
    _check(list(rates) == sorted(set(rates)), "rates_must_be_strictly_increasing")
    _check(len(set(seeds)) == len(seeds), "duplicate_planned_seed")
    if floor is not None:
        number(floor, "min_goodput_fraction", 0.000001, 1)


def _saved_plan(path, **options):
    from .batch import validate_plan

    content = Path(path).read_bytes()
    try:
        plan = json.loads(content, object_pairs_hook=_object, parse_constant=_finite)
        validate_plan(plan)
    except _BAD_INPUT:
        raise ValueError("invalid or inconsistent fleet-sweep plan.json") from None
    for key, value in options.items():
        expected = "fleet" if key == "scope" else plan[key]
        if value is not None and value != expected:
            raise ValueError(f"--{key.replace('_', '-')} conflicts with --plan")
    return plan, hashlib.sha256(content).hexdigest()


def _check_trial_plan(plan, conditions, payload, windows):
    """Check actual measurements against the independent plan, not only each other."""
    for key in (
        "pools",
        "policy",
        "topology_id",
        "model",
        "hardware",
        "config_id",
        "profile",
        "prefix_mode",
        "max_tokens",
        "max_inflight",
        "timeout_s",
    ):
        _check(conditions[key] == plan[key], "plan_mismatch_" + key)
    _check(payload["gateways"] == plan["gateways"], "plan_mismatch_gateways")
    _check(conditions["attempts"] == plan["requests_per_phase"], "plan_mismatch_requests")
    _check(conditions["strategy"]["evidence"] == "admin_status", "missing_effective_strategy")
    # The collector writes windows serially and creates rows in arrival order.
    # Bind each row to that window as well as to the independent control-plane record.
    order, count = plan["phase_order"], plan["requests_per_phase"]
    _check(len(payload["rows"]) == len(order) * count, "plan_mismatch_requests")
    for index, row in enumerate(payload["rows"]):
        window, seq = divmod(index, count)
        _check(
            row["phase"] == row["window"] == order[window] and row["seq"] == seq,
            "plan_mismatch_window",
        )
    for kind, size in conditions["input_size"].items():
        _check(size == plan[kind + "_input"], "plan_mismatch_" + kind + "_input")
    # analyze_fleet has checked that every gateway observed these same anonymous IDs.
    stages = payload["stages"]
    writes = []
    for stage in stages[1:]:
        _check(confirmed_restore(stage), "missing_recovery_receipt")
        writes.append(stage["before"]["g0"]["fleet_revision"])
        writes.append(stage["restore"]["g0"]["fleet_revision"])
    start, finish = payload.get("started_utc_ms"), payload.get("finished_utc_ms")
    if "started_utc_ms" in payload or "finished_utc_ms" in payload:
        _check(
            type(start) is int and type(finish) is int and 0 < start <= finish,
            "invalid_collection_times",
        )
        # The collector runs windows and maintenance transitions serially. A clock
        # reset must not make old measurements appear fresh. UTC is truncated to ms.
        minimum_ms = sum(w["duration_ms"] for w in windows.values()) + sum(
            s["drain_ms"] + s["restore_ms"] for s in stages[1:]
        )
        _check(finish - start + 1 >= minimum_ms, "impossible_collection_duration")
    return stages[0]["before"]["g0"]["fleet_revision"], writes, start, finish


def _stage(window, policy, floor):
    """Qualify each group against its own offered fraction of a common window."""
    failed = []

    def examine(name, stats):
        if stats["attainment"] < policy["min_attainment"]:
            failed.append(name + "/attainment")
        fraction = stats["attempts"] / window["attempts"]
        if floor is not None and stats["goodput_rps"] < window["rate"] * fraction * floor:
            failed.append(name + "/goodput")

    examine("all", window)
    for kind, group in window["by_workload"].items():
        examine(kind, group)
    for entry, stats in window["by_gateway"].items():
        examine(entry, stats)
        for kind, group in stats["by_workload"].items():
            examine(f"{entry}/{kind}", group)
    return dict(
        planned=window["attempts"],
        met=window["met"],
        attainment=window["attainment"],
        goodput_rps=window["goodput_rps"],
        counts=window["counts"],
        failed=failed,
    )


def _conditions(bundle, report):
    first = report["windows"]["healthy"]
    config = {
        k: first[k]
        for k in (
            "pool",
            "model",
            "hardware",
            "config_id",
            "profile",
            "prefix_mode",
            "template_id",
            "attempts",
            "timeout_s",
            "max_inflight",
            "gateway_count",
            "gateway_policy",
            "topology_id",
        )
    }
    _check(config["pool"] == "all" and config["template_id"] == TEMPLATE_ID, "incorrect_template")
    _check(config["prefix_mode"] in ("unique", "replay"), "unverified_prefix_mode")
    _check(bundle["policy"] == report["policy"], "incomplete_slo_policy")
    identities = {
        name: group["gateway_fingerprint"] for name, group in first["by_gateway"].items()
    }
    for w in report["windows"].values():
        _check(
            w["gateway_verified"]
            and {g: v["gateway_fingerprint"] for g, v in w["by_gateway"].items()} == identities,
            "different_gateway_receipts",
        )
    config.update(
        policy=report["policy"],
        pools=bundle["pools"],
        slots=bundle["stages"][0]["serving_slots"],
        gateway_fingerprints=identities,
        strategy=dict(
            evidence="admin_status" if report["effective_strategy"] else "config_id_only",
            config_id=first["config_id"],
            effective_strategy=report["effective_strategy"],
        ),
    )
    _check(all("serving_slots" in s for s in bundle["stages"]), "missing_slot_observation")
    if report["gateway_scope"] == "fleet":
        config.update(
            domain_id=report["domain_id"],
            manifest=report["manifest"],
            local_revisions={
                k: v["local_revision"] for k, v in bundle["stages"][0]["before"].items()
            },
        )
    return config


def _audit(bundle, report, rate, seed, source):
    conditions = _conditions(bundle, report)
    order = workload_order(conditions["profile"], conditions["attempts"], seed)
    inputs, limits, successes = {}, set(), defaultdict(list)
    for row in bundle["rows"]:
        _check(row["schema_version"] == VERSION and row["source"] == source, "source_mismatch")
        _check(row["rate"] == rate and row["seed"] == seed, "mixed_rate_or_seed")
        i = row["seq"]
        kind = order[i]
        _check(row["workload"] == kind, "workload_order_changed")
        _check(
            inputs.setdefault(kind, row["input_size"]) == row["input_size"], "input_size_changed"
        )
        limits.add(row["max_tokens"])
        if row["outcome"] == "ok":
            _check(row["status"] == 200, "unverified_success")
            successes[i].append((row["prompt_tokens"], row["completion_tokens"]))
    _check(len(limits) == 1, "output_plan_changed")
    if conditions["profile"] == "mixed":
        _check(inputs["short"] < inputs["long"], "invalid_input_sizes")
    conditions.update(input_size=inputs, max_tokens=limits.pop())
    return conditions, successes


def _unknown(trial, reason):
    trial["status"] = "unknown"
    if reason not in trial["issues"]:
        trial["issues"].append(reason)


def _measure(trial, payload, scope, source, floor, plan):
    _check(payload["source"] == source, "source_mismatch")
    multi = scope == "fleet"
    _check(
        payload["schema"] == (FLEET_SCHEMA if multi else SCHEMA)
        and payload.get("gateway_scope", "single") == scope
        and payload["shared_pools"] is multi,
        "scope_mismatch",
    )
    report = analyze_fleet(payload) if multi else analyze(payload)
    windows = report["windows"]
    phases = trial["phases"] = {
        name: _stage(w, report["policy"], floor) for name, w in windows.items()
    }
    if report["status"] != "measured":
        for issue in report["issues"]:
            _unknown(trial, issue)
        return None
    conditions, successes = _audit(payload, report, trial["rate"], trial["seed"], source)
    receipt = _check_trial_plan(plan, conditions, payload, windows) if plan is not None else None
    trial["status"] = (
        "pass"
        if report["meets_slo"] and not any(item["failed"] for item in phases.values())
        else "fail"
    )
    trial["worst"] = {
        k: report["n_minus_one"][k]
        for k in ("goodput_without", "goodput_rps", "attainment_without", "attainment")
    }
    return (conditions, successes, [w["prefix_id"] for w in windows.values()]), receipt


def _read(path):
    content = Path(path).read_bytes()
    doc = json.loads(content, object_pairs_hook=_object, parse_constant=_finite)
    first = doc["rows"][0]
    pair = (
        number(first["rate"], "rate", 0.01, 10000),
        number(first["seed"], "seed", 0, 2**31 - 1, integer=True),
    )
    return pair, doc, hashlib.sha256(content).hexdigest()


def _level(rate, trials, planned_per_trial):
    statuses = {t["status"] for t in trials}
    failed = sorted({name for t in trials for name, w in t["phases"].items() if w["failed"]})
    measured = [t for t in trials if t["status"] != "unknown"]
    worst = None
    if measured:
        slow = min(measured, key=lambda t: t["worst"]["goodput_rps"])
        low = min(measured, key=lambda t: t["worst"]["attainment"])
        worst = dict(
            goodput_rps=slow["worst"]["goodput_rps"],
            goodput_without=slow["worst"]["goodput_without"],
            goodput_seed=slow["seed"],
            attainment=low["worst"]["attainment"],
            attainment_without=low["worst"]["attainment_without"],
            attainment_seed=low["seed"],
        )
    stages = [w for t in trials for w in t["phases"].values()]
    return dict(
        rate=rate,
        status="unknown" if "unknown" in statuses else "fail" if "fail" in statuses else "pass",
        planned=planned_per_trial * len(trials) if planned_per_trial else None,
        observed=sum(w["planned"] for w in stages),
        met=sum(w["met"] for w in stages),
        failed_phases=failed,
        worst=worst,
        trials=trials,
    )


def _by_pool(levels, pools, source):
    """A planned operation needs the healthy and target windows to pass together."""
    result = {}
    for pool in pools:
        passed, failures = [], []
        for level in levels:
            for trial in level["trials"]:
                for name in ("healthy", phase(pool)):
                    failed = trial["phases"][name]["failed"]
                    if failed:
                        failures.append(dict(phase=name, seed=trial["seed"], failed=failed))
            if failures:
                break
            passed.append(level["rate"])
        highest = passed[-1] if passed else None
        result[pool] = dict(
            contiguous_passed_rates=passed,
            highest_verified_rate=highest if source == "inference" else None,
            highest_simulated_rate=highest if source == "simulation" else None,
            first_stop=levels[len(passed)]["rate"] if failures else None,
            first_failures=failures,
        )
    return result


def maintenance_check(report, rate, pool=None):
    """Evaluate an exact tested rate, never interpolate or infer current readiness."""
    number(rate, "check_rate", 0.01, 10_000)
    if not report["matrix_complete"]:
        return dict(status="unknown", reason="incomplete_matrix")
    if report["source"] != "inference":
        return dict(status="unknown", reason="simulation")
    if rate not in report["rates"]:
        return dict(status="unknown", reason="untested_rate")
    grouped = report["by_pool"]
    if pool is not None and pool not in grouped:
        return dict(status="unknown", reason="untested_pool")
    selected = [pool] if pool is not None else list(grouped)
    blocked = [p for p in selected if rate not in grouped[p]["contiguous_passed_rates"]]
    return dict(
        status="block" if blocked else "pass",
        rate=rate,
        pool=pool,
        blocked_pools=blocked,
    )


def sweep(
    paths,
    *,
    rates=None,
    seeds=None,
    scope=None,
    source=None,
    min_goodput_fraction=None,
    plan=None,
):
    """Only a complete matrix can support a claim. Never step past a failed rate."""
    if plan is not None:
        plan, plan_hash = _saved_plan(
            plan,
            rates=rates,
            seeds=seeds,
            scope=scope,
            source=source,
            min_goodput_fraction=min_goodput_fraction,
        )
        rates, seeds = plan["rates"], plan["seeds"]
        source, min_goodput_fraction = plan["source"], plan["min_goodput_fraction"]
    elif rates is None or seeds is None:
        raise ValueError("supply --plan or both --rates and --seeds")
    if scope is None:
        scope = "fleet"
    if source is None:
        source = "inference"
    _plan(rates, seeds, scope, source, min_goodput_fraction)
    trials = {
        (rate, seed): dict(rate=rate, seed=seed, status="unknown", issues=[], phases={})
        for rate in rates
        for seed in seeds
    }
    issues = []
    records, revisions = {}, {}
    for index, path in enumerate(paths):
        try:
            pair, payload, checksum = _read(path)
            _check(pair in trials, "unexpected_rate_or_seed")
        except (OSError, *_BAD_INPUT) as exc:
            reason = str(exc) if isinstance(exc, Inconsistent) else "invalid_or_unreadable_file"
            issues.append(dict(file_index=index, reason=reason))
            continue
        trial = trials[pair]
        if "sha256" in trial:
            _unknown(trial, "duplicate_rate_and_seed")
            continue
        trial["sha256"] = checksum
        try:
            result = _measure(trial, payload, scope, source, min_goodput_fraction, plan)
            if result is not None:
                records[pair], revisions[pair] = result
        except _BAD_INPUT as exc:
            _unknown(trial, str(exc) if isinstance(exc, Inconsistent) else "invalid_evidence")

    reference = None
    unique = {}
    tokens = defaultdict(list)
    # File order is immaterial. A batch always ran rate-major in its declared seed order.
    expected_revision = plan["initial_revision_id"] if plan is not None else None
    seen_revisions = {expected_revision}
    has_times = batch_start = batch_finish = None
    for pair, trial in trials.items():
        if "sha256" not in trial:
            _unknown(trial, "missing_rate_and_seed")
        if pair not in records or trial["status"] == "unknown":
            continue
        if plan is not None:
            initial, writes, start, finish = revisions[pair]
            if initial != expected_revision:
                _unknown(trial, "plan_revision_mismatch")
            # Only the boundary between a restore and the next healthy stage can repeat.
            if not seen_revisions.isdisjoint(writes):
                _unknown(trial, "plan_reused_revision")
            seen_revisions.update(writes)
            expected_revision = writes[-1]
            if has_times is None:
                has_times = start is not None
                batch_start = start
            if has_times != (start is not None):
                _unknown(trial, "incomplete_collection_times")
            elif has_times:
                if batch_finish is not None and start < batch_finish:
                    _unknown(trial, "overlapping_collection_times")
                batch_finish = finish
        conditions, observed, prefixes = records[pair]
        if reference is None:
            reference = conditions
        for k in sorted(conditions.keys() | reference.keys()):
            if conditions.get(k) != reference.get(k):
                _unknown(trial, "different_" + k)
        if conditions["prefix_mode"] == "unique":
            for prefix in prefixes:
                other = unique.setdefault(prefix, pair)
                if other != pair:
                    _unknown(trial, "reused_prefix")
                    _unknown(trials[other], "reused_prefix")
        for seq, values in observed.items():
            tokens[pair[1], seq].extend((pair, prompt, output) for prompt, output in values)

    prompt_delta = 2 if reference and reference["prefix_mode"] == "unique" else 0
    for values in tokens.values():
        pairs, prompts, outputs = zip(*values, strict=True)
        if max(prompts) - min(prompts) > prompt_delta or len(set(outputs)) != 1:
            for pair in set(pairs):
                _unknown(trials[pair], "inconsistent_token_counts")
    planned = reference["attempts"] * (1 + len(reference["pools"])) if reference else None
    levels = [_level(r, [trials[r, s] for s in seeds], planned) for r in rates]
    prefix = []
    for level in levels:
        if level["status"] != "pass":
            break
        prefix.append(level["rate"])
    complete = not issues and all(level["status"] != "unknown" for level in levels)
    highest = prefix[-1] if prefix and complete else None
    report = dict(
        schema=SWEEP_SCHEMA,
        source=source,
        gateway_scope=scope,
        rates=rates,
        seeds=seeds,
        status="unknown" if not complete else "measured",
        matrix_complete=complete,
        min_goodput_fraction=min_goodput_fraction,
        max_prompt_token_delta=prompt_delta,
        conditions=reference,
        by_pool=_by_pool(levels, reference["pools"], source) if complete else {},
        issues=issues,
        levels=levels,
        contiguous_passed_rates=prefix,
        first_stop=rates[len(prefix)] if len(prefix) < len(rates) else None,
        highest_verified_rate=highest if source == "inference" else None,
        highest_simulated_rate=highest if source == "simulation" else None,
    )
    if plan is not None:
        report["plan_sha256"] = plan_hash
        report["final_revision_id"] = expected_revision if complete else None
        report["started_utc_ms"] = batch_start if complete else None
        report["finished_utc_ms"] = batch_finish if complete else None
    return report
