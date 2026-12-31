"""Recheck an existing release bundle. No network calls or deployment operations."""

import argparse
import hashlib
import json
import re
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.capacity import compare, summarize
from benchmarks.capacity.probe import PROFILES, TEMPLATE_ID, workload_order
from benchmarks.capacity.report import DEFAULTS, PREFIX_MODES, SLO_REASONS, VERSION, label, number
from benchmarks.resilience.report import checked_policy, phase, validate_pools

from . import scope
from .gate import EXIT, INPUT_ERRORS, Check, Policy, evaluate, require, verdict

WORKLOAD = dict(
    profile="mixed",
    prefix_mode="unique",
    requests=40,
    seed=1,
    short_input=16,
    long_input=512,
    max_tokens=64,
    max_inflight=32,
    timeout_s=30,
)
LIMITS = dict(
    min_repeats=2,
    max_regression=0.05,
    min_goodput_fraction=0.90,
    max_rejection_rate=0.01,
    max_interruption_rate=0.0,
    max_prompt_token_delta=2,
    max_output_token_delta=0,
)
FILES = dict(
    baseline="baseline/samples.jsonl",
    candidate="candidate/samples.jsonl",
    resilience="resilience.json",
    operators="operators.toml",
)
REQUIRED = {
    "schema",
    "baseline",
    "candidate",
    "model",
    "hardware",
    "pools",
    "changes",
    "rates",
    "withdrawal_rate",
}
OPTIONAL = {
    "policy",
    "limits",
    "workload",
    "files",
    "operator_policy",
    "expires_at",
    "gateway_scope",
    "gateway_count",
    "topology_id",
}
ERRORS = (*INPUT_ERRORS, AttributeError, IndexError, RecursionError)


def _section(plan, name, defaults):
    values = plan.get(name, {})
    require(isinstance(values, dict) and set(values) <= set(defaults), f"invalid {name} keys")
    return {**defaults, **values}


def _plan(path, candidate):
    spec = tomllib.loads(path.read_text(encoding="utf-8"))
    require(REQUIRED <= set(spec) <= REQUIRED | OPTIONAL, "missing or unknown preflight keys")
    require(type(spec["schema"]) is int and spec["schema"] == 1, "unsupported plan schema")
    for key in ("baseline", "candidate", "model", "hardware"):
        label(spec[key], key)
    require(spec["candidate"] == candidate, "wrong candidate for this release")
    require(spec["baseline"] != candidate, "baseline and candidate IDs must differ")
    validate_pools(spec["pools"])
    scope.layout(spec)
    changes = spec["changes"]
    require(
        isinstance(changes, list)
        and changes
        and len(changes) == len(set(changes))
        and set(changes) <= {"gateway", "pd", "agent"},
        "declare gateway, pd or agent changes",
    )
    if "expires_at" in spec:
        expires = spec["expires_at"]
        require(
            isinstance(expires, datetime) and expires.tzinfo and expires > datetime.now(UTC),
            "expired or invalid expires_at, expected a TOML timestamp with time zone",
        )
        spec["expires_at"] = expires.isoformat()
    spec["files"] = _section(spec, "files", FILES)
    if "operator_policy" in spec:
        require(set(changes) & {"pd", "agent"}, "operator policy without an operator change")
        Policy(**spec["operator_policy"])
    spec["policy"] = checked_policy(spec.get("policy", {}))
    limits = spec["limits"] = _section(spec, "limits", LIMITS)
    for key in ("max_regression", "max_rejection_rate", "max_interruption_rate"):
        number(limits[key], key, 0, 1)
    for key in ("max_prompt_token_delta", "max_output_token_delta"):
        number(limits[key], key, 0, 4096, integer=True)
    number(limits["min_goodput_fraction"], "min_goodput_fraction", 0.000001, 1)
    repeats = number(limits["min_repeats"], "min_repeats", 1, 100, integer=True)
    rates = spec["rates"]
    require(isinstance(rates, list) and 0 < len(rates) <= 100, "expected 1-100 capacity rates")
    for rate in [*rates, spec["withdrawal_rate"]]:
        number(rate, "rate", 0.01, 10_000)
    require(min(Counter(rates).values()) >= repeats, "insufficient planned repeats per rate")
    defaults = {**WORKLOAD, "requests": 120} if scope.fleet(spec) else WORKLOAD
    w = spec["workload"] = _section(spec, "workload", defaults)
    require(w["profile"] in PROFILES, "invalid workload profile")
    require(w["prefix_mode"] in PREFIX_MODES, "invalid prefix mode")
    number(w["requests"], "requests", 1, 100_000 // len(rates), integer=True)
    number(w["seed"], "seed", 0, 2**31 - len(rates), integer=True)
    number(w["max_inflight"], "max_inflight", 1, 1024, integer=True)
    number(w["max_tokens"], "max_tokens", 1, 4096, integer=True)
    number(w["timeout_s"], "timeout_s", 0.001, 600)
    for key in ("short_input", "long_input"):
        number(w[key], key, 0, 65_536, integer=True)
    require(
        w["profile"] != "mixed" or w["short_input"] < w["long_input"],
        "short and long inputs must differ",
    )
    return spec


def _unique_fields(pairs):
    fields = dict(pairs)
    require(len(pairs) == len(fields), "ambiguous JSON with duplicate keys")
    return fields


def _read(path, name, report):
    data = path.read_bytes()
    report["sha256"][name] = hashlib.sha256(data).hexdigest()
    return data


def _verify_windows(windows, plan, side, report):
    """The expected workload comes from the release plan, never from a surviving subset."""
    w = plan["workload"]
    withdrawal = side == "resilience"
    phases = [phase(None)] + ([phase(p) for p in plan["pools"]] if withdrawal else [])
    rates = [plan["withdrawal_rate"]] if withdrawal else plan["rates"]
    expected = {(name, w["seed"] + i): rate for i, rate in enumerate(rates) for name in phases}
    expected_id = plan["candidate" if withdrawal else side]
    batches = set()
    prefixes = {row["prefix_id"] for rows in report["prefixes"].values() for row in rows}
    cache = []
    for window in windows:
        key = (window["phase"], window["seed"])
        require(
            expected.pop(key, None) == window["rate"], f"{side}: unplanned phase, seed or rate"
        )
        require(window["source"] == "inference", f"{side}: requires inference samples")
        require(window["prefix_mode"] == w["prefix_mode"], f"{side}: prefix mode mismatch")
        # capacity.summarize has already checked format, per-row consistency and
        # the deterministic prefix for replay. Isolation also spans both runs and N-1.
        if w["prefix_mode"] == "unique":
            require(window["prefix_id"] not in prefixes, f"{side}: reused prefix ID")
            prefixes.add(window["prefix_id"])
        cache.append(
            {
                key: window[key]
                for key in (
                    "window",
                    "phase",
                    "seed",
                    "prefix_mode",
                    "prefix_id",
                    "cached_tokens_observed",
                    "cached_tokens_total",
                    "cache_hit_requests",
                )
            }
        )
        if not withdrawal:
            match = re.fullmatch(r"([0-9a-f]{12})-([0-9]+)", window["window"])
            require(
                match and match[2] == str(window["seed"] - w["seed"]),
                f"{side}: expected the original capacity run window IDs",
            )
            batches.add(match[1])
        require(
            window["pool"] == "all"
            and window["config_id"] == expected_id
            and window["model"] == plan["model"]
            and window["hardware"] == plan["hardware"],
            f"{side}: pool, deployment ID, model or hardware mismatch",
        )
        require(
            window["template_id"] == TEMPLATE_ID
            and window["attempts"] == w["requests"]
            and all(window[k] == w[k] for k in ("profile", "max_inflight", "timeout_s")),
            f"{side}: workload mismatch",
        )
        require(
            not set(window["reasons"]) - SLO_REASONS,
            f"{side}: missing or invalid observations {window['reasons']}",
        )
        require(
            all(
                group["attempts"] >= plan["policy"]["min_per_workload"]
                for group in window["by_workload"].values()
            ),
            f"{side}: undersampled class",
        )
        scope.verify_instance_set(window, plan, side, report)
    require(not expected, f"{side}: missing windows")
    if not withdrawal:
        require(len(batches) == 1, f"{side}: windows from multiple capacity runs")
        run_id = batches.pop()
        require(run_id not in report["capacity_runs"].values(), "reused capacity run ID")
        report["capacity_runs"][side] = run_id
    report["prefixes"][side] = cache


def _verify_rows(rows, plan):
    """Validate shapes and arrival order using the same request generator as capacity run."""
    w = plan["workload"]
    scope.verify_rows(rows, plan)
    sequences = {}
    successes = {}
    for row in rows:
        require(
            row["schema_version"] == VERSION and row["source"] == "inference",
            "expected versioned inference samples",
        )
        require(row["outcome"] != "ok" or row["status"] == 200, "unverified success")
        seed = row["seed"]
        require(w["seed"] <= seed < w["seed"] + len(plan["rates"]), "unexpected seed")
        if seed not in sequences:
            sequences[seed] = workload_order(w["profile"], w["requests"], seed)
        kind = sequences[seed][row["seq"]]
        require(
            row["workload"] == kind
            and row["input_size"] == w[kind + "_input"]
            and row["max_tokens"] == w["max_tokens"],
            "input plan changed",
        )
        if row["outcome"] == "ok":
            successes[(row["phase"], seed, row["seq"])] = (
                row["prompt_tokens"],
                row["completion_tokens"],
            )
    return successes


def _match_tokens(successes, candidate, plan, check):
    """Compare every phase to one fixed, successful candidate request. Never chain deltas."""
    limits = plan["limits"]
    unique = plan["workload"]["prefix_mode"] == "unique"
    prompt_limit = limits["max_prompt_token_delta"] if unique else 0
    output_limit = limits["max_output_token_delta"]
    matches = check.metrics["token_comparison"] = dict(
        matched=0,
        unmatched_successes=0,
        out_of_tolerance=0,
        max_prompt_delta=0,
        max_output_delta=0,
    )
    first_difference = None
    for (name, seed, seq), (prompt, output) in successes.items():
        reference = candidate.get(("healthy", seed, seq))
        if reference is None:
            # A rejection has no usage. Count it in the SLO denominator, not as a
            # missing measurement that would hide a confirmed failure.
            matches["unmatched_successes"] += 1
            continue
        dp, do = abs(prompt - reference[0]), abs(output - reference[1])
        matches["matched"] += 1
        matches["max_prompt_delta"] = max(dp, matches["max_prompt_delta"])
        matches["max_output_delta"] = max(do, matches["max_output_delta"])
        if dp > min(prompt_limit, reference[0] // 10) or do > min(
            output_limit, reference[1] // 10
        ):
            matches["out_of_tolerance"] += 1
            if first_difference is None:
                first_difference = f"{name} seed={seed} seq={seq}"
    require(
        not matches["out_of_tolerance"],
        f"{matches['out_of_tolerance']} requests exceed tolerance for candidate token counts "
        f"(first at {first_difference})",
    )


def _assess(check, windows, limits):
    summaries = []
    for w in windows:
        name = f"{w['phase']} seed={w['seed']} rate={w['rate']:g}"
        if not w["qualified"]:
            check.blockers.append(f"{name}: candidate misses SLO")
        groups = {"overall": w, **w["by_workload"]}
        if w.get("gateway_scope") == "fleet":
            for key, gateway in w["by_gateway"].items():
                groups[key] = gateway
                groups.update({f"{key}/{k}": g for k, g in gateway["by_workload"].items()})
        for kind, group in groups.items():
            offered = w["rate"] * group["attempts"] / w["attempts"]
            if group["goodput_rps"] < offered * limits["min_goodput_fraction"]:
                check.blockers.append(f"{name} {kind}: insufficient goodput")
            for key in ("rejection_rate", "interruption_rate"):
                if group[key] > limits["max_" + key]:
                    check.blockers.append(f"{name} {kind}: {key} exceeded")
        summaries.append(
            {
                key: w[key]
                for key in (
                    "phase",
                    "seed",
                    "rate",
                    "attempts",
                    "attainment",
                    "goodput_rps",
                    "plan_id",
                    "qualified",
                    "by_workload",
                )
            }
        )
        if w.get("gateway_scope") == "fleet":
            summaries[-1]["by_gateway"] = w["by_gateway"]
    check.metrics["windows"] = summaries


def _capacity(plan, files, report, check, candidate):
    policy = {k: plan["policy"][k] for k in DEFAULTS}
    runs = {}
    before = {}
    for side in ("baseline", "candidate"):
        data = _read(files[side], side, report)
        rows = [
            json.loads(line, object_pairs_hook=_unique_fields)
            for line in data.splitlines()
            if line.strip()
        ]
        runs[side] = summarize(rows, **policy)
        _verify_windows(runs[side]["windows"], plan, side, report)
        observations = _verify_rows(rows, plan)
        if side == "baseline":
            before = observations
        else:
            candidate.update(observations)
    _match_tokens(before, candidate, plan, check)
    limits = plan["limits"]
    _assess(check, runs["candidate"]["windows"], limits)
    comparison = compare(runs["baseline"], runs["candidate"], tolerance=limits["max_regression"])
    check.metrics["comparison"] = comparison
    for pair in comparison["windows"]:
        for group, values in pair["metrics"].items():
            losses = [k for k, change in values.items() if change["regression"]]
            if losses:
                check.blockers.append(
                    f"{pair['candidate']} {group}: regression {', '.join(losses)}"
                )
    if comparison["status"] != "pass" and not check.blockers:
        check.blockers.append("capacity comparison failed")


def _resilience(plan, files, report, check, candidate):
    bundle = json.loads(
        _read(files["resilience"], "resilience", report), object_pairs_hook=_unique_fields
    )
    require(bundle["source"] == "inference", "requires an isolated inference exercise")
    require(bundle["pools"] == plan["pools"], "different pool set or exercise order")
    require(bundle["policy"] == plan["policy"], "different or incomplete resilience policy")
    result = scope.analyze_exercise(bundle, plan)
    _match_tokens(_verify_rows(bundle["rows"], plan), candidate, plan, check)
    require(
        result["gateway_scope"] == plan.get("gateway_scope", "single"),
        "unexpected exercise scope",
    )
    require(result["inference_gate"] in ("pass", "fail"), f"unknown exercise: {result['issues']}")
    require(
        all(step.get("serving_slots") for step in result["transitions"].values()),
        "missing per-phase serving slot records",
    )
    windows = list(result["windows"].values())
    _verify_windows(windows, plan, "resilience", report)
    _assess(check, windows, plan["limits"])
    check.metrics.update(
        n_minus_one=result["n_minus_one"],
        transitions=result["transitions"],
        gateway_scope=result["gateway_scope"],
        effective_strategy=result["effective_strategy"],
    )
    if scope.fleet(plan):
        check.metrics.update(
            domain_id=result["domain_id"],
            gateway_count=result["gateway_count"],
            topology_id=result["topology_id"],
        )
    if result["inference_gate"] != "pass" and not check.blockers:
        check.blockers.append("withdrawal SLO failed")


def _operators(plan, files, report, check):
    release = {key: plan[key] for key in ("baseline", "candidate", "hardware", "model")}
    release["source"] = "inference"
    policy = Policy(**plan.get("operator_policy", {}))
    result = evaluate(files["operators"], check.suite, policy, release=release)
    check.metrics["operator_report"] = result
    for case in result["cases"]:
        check.blockers.extend(f"{case['case']}: {r}" for r in case["blockers"])
        check.missing.extend(f"{case['case']}: {r}" for r in case["missing"])
    if result["status"] == "block":
        check.blockers.append("operator service regression")
    if result["status"] == "inconclusive":
        check.missing.append("operator service evidence incomplete")
    check.missing.extend(result["missing"])


def preflight(path, candidate):
    checks = []
    report = dict(
        schema="infershuttle.preflight/v1",
        status="inconclusive",
        checks=checks,
        sha256={},
        capacity_runs={},
        prefixes={},
        missing=[],
    )
    try:
        plan = _plan(path, candidate)
        files = {k: path.parent / v for k, v in plan["files"].items()}
        report["plan"] = {k: v for k, v in plan.items() if k != "files"}
    except ERRORS as exc:
        report["missing"].append(f"plan: {exc}")
        return report
    candidate_tokens = {}
    for name, assess in (
        ("capacity", _capacity),
        ("resilience", _resilience),
        ("pd", _operators),
        ("agent", _operators),
    ):
        if assess is _operators and name not in plan["changes"]:
            continue
        check = Check(name, candidate)
        try:
            if assess is _operators:
                assess(plan, files, report, check)
            else:
                assess(plan, files, report, check, candidate_tokens)
        except ERRORS as exc:
            check.missing.append(str(exc))
        checks.append(check.result())
    report["status"] = verdict(checks)
    return report


def main(argv):
    parser = argparse.ArgumentParser(prog="./di release-gate preflight", description=__doc__)
    parser.add_argument(
        "--plan", type=Path, required=True, help="release TOML with expected evidence"
    )
    parser.add_argument("--candidate", required=True, help="expected deployment config ID")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = preflight(args.plan, args.candidate)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(f"preflight {report['status'].upper()} (offline)")
        plan = report.get("plan", {})
        if scope.fleet(plan):
            print(f"  fleet {plan['topology_id']}: {plan['gateway_count']} direct gateways")
        for issue in report["missing"]:
            print(f"  inconclusive: {issue}")
        for check in report["checks"]:
            print(f"  [{check['status']}] {check['suite']} {check['case']}")
            tokens = check["metrics"].get("token_comparison")
            if tokens:
                print(
                    f"    vs candidate: {tokens['matched']} matched,"
                    f" {tokens['unmatched_successes']} unmatched successes,"
                    f" max token deltas {tokens['max_prompt_delta']} input,"
                    f" {tokens['max_output_delta']} output"
                )
            for w in check["metrics"].get("windows", []):
                print(
                    f"    {w['phase']} seed={w['seed']} at {w['rate']:g} req/s"
                    f"  goodput={w['goodput_rps']:.3f}/s  met={w['attainment']:.2%}"
                )
            for reason in check["blockers"] + check["missing"]:
                print(f"    {reason}")
    return EXIT[report["status"]]
