"""Read-only N−1 comparison. Never estimate unobserved capacity from pool weights."""

import re
from collections import defaultdict

from benchmarks.capacity.report import DEFAULTS as CAPACITY_DEFAULTS
from benchmarks.capacity.report import SLO_REASONS, number, receipt_signature

SCHEMA = "infershuttle.resilience/v1"
DEFAULTS = {**CAPACITY_DEFAULTS, "min_per_workload": 5}
_PLAN = (
    "pool",
    "model",
    "hardware",
    "config_id",
    "source",
    "profile",
    "rate",
    "attempts",
    "max_inflight",
    "seed",
    "timeout_s",
    "plan_id",
)


def validate_pools(pools):
    if (
        not isinstance(pools, list)
        or len(pools) < 2
        or not all(
            isinstance(p, str) and re.fullmatch(r"[A-Za-z0-9_][\w.-]{0,119}", p, re.ASCII)
            for p in pools
        )
        or len(set(pools)) != len(pools)
    ):
        raise ValueError("specify at least two distinct pool IDs")
    return pools


def phase(lost):
    return "healthy" if lost is None else f"without-{lost}"


def checked_policy(options):
    policy = {**DEFAULTS, **options}
    if policy.keys() != DEFAULTS.keys():
        raise ValueError("invalid measurement policy")
    for key in ("min_requests", "min_per_workload"):
        number(policy[key], key, 1, integer=True)
    for key in ("ttft_ms", "tpot_ms"):
        number(policy[key], key, 0.001)
    number(policy["max_lag_ms"], "max_lag_ms")
    number(policy["min_attainment"], "min_attainment", 0.000001, 1)
    return policy


def _worst(healthy, degraded):
    """Different withdrawals may minimize goodput and attainment."""
    slow = min(degraded, key=lambda pool: degraded[pool]["goodput_rps"])
    low = min(degraded, key=lambda pool: degraded[pool]["attainment"])
    goodput = degraded[slow]["goodput_rps"]
    baseline = healthy["goodput_rps"]
    return {
        "goodput_rps": goodput,
        "goodput_without": slow,
        "attainment": degraded[low]["attainment"],
        "attainment_without": low,
        "retained_fraction": goodput / baseline if baseline else None,
    }


def _window(rows, policy):
    from benchmarks.capacity import summarize

    opts = {k: v for k, v in policy.items() if k != "min_per_workload"}
    windows = summarize(rows, **opts)["windows"]
    if len(windows) != 1:
        raise ValueError("expected exactly one window per phase")
    return windows[0]


def confirmed_restore(stage, *, allow_legacy=False):
    """A saved batch needs all receipts. Legacy runs can omit flags but never contradict them."""
    return (
        stage.get("drain_acknowledged", allow_legacy) is True
        and stage.get("shared_drain_cleared", allow_legacy) is True
        and stage.get("recovery", "confirmed" if allow_legacy else None) == "confirmed"
    )


def _observed_strategy(bundle):
    """Accept older records without observations, never a partial or changing policy."""
    entries = [bundle, *bundle.get("stages", []), *bundle["rows"]]
    if all("effective_strategy" not in item for item in entries):
        return None
    actual = bundle.get("effective_strategy")
    if actual not in ("baseline", "load-aware", "token-aware") or any(
        item.get("effective_strategy") != actual for item in entries
    ):
        raise ValueError("inconsistent_effective_strategy")
    return actual


def _same_lengths(rows, prefix_mode, token_limits):
    # Run this after validating the full schedule. Equal sequences across phases
    # share a seed, input class and output budget. Only successes have usage.
    prompt_delta, output_delta = token_limits
    number(prompt_delta, "prompt token delta", 0, integer=True)
    number(output_delta, "output token delta", 0, integer=True)
    if prefix_mode != "unique":
        prompt_delta = 0
    observed = defaultdict(list)
    for row in rows:
        if row["outcome"] == "ok":
            observed[row["seq"]].append((row["prompt_tokens"], row["completion_tokens"]))
    for pairs in observed.values():
        prompts, outputs = zip(*pairs, strict=True)
        if (
            max(prompts) - min(prompts) > prompt_delta
            or max(outputs) - min(outputs) > output_delta
        ):
            return False
    return True


def analyze(bundle, *, token_limits=(2, 0)):
    """Recompute all numbers from request rows, including rejects and interruptions."""
    if bundle.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    return _analyze(bundle, fleet=False, token_limits=token_limits)


def _analyze(bundle, *, fleet, token_limits):
    pools = validate_pools(bundle["pools"])
    source = bundle["source"]
    if source not in ("simulation", "inference", "import"):
        raise ValueError("invalid measurement source")
    policy = checked_policy(bundle.get("policy", {}))
    min_class = policy["min_per_workload"]

    issues = []
    if not fleet and bundle.get("shared_pools", False) is not False:
        issues.append("unsupported_gateway_scope")
    expected = [phase(p) for p in (None, *pools)]
    grouped = defaultdict(list)
    for row in bundle["rows"]:
        if not isinstance(row, dict) or row.get("phase") not in expected:
            issues.append("unexpected_phase")
            continue
        grouped[row["phase"]].append(row)

    transitions = {}
    if source != "import":
        stages = bundle.get("stages", [])
        if not isinstance(stages, list) or not all(isinstance(s, dict) for s in stages):
            raise ValueError("invalid stages")
        if [stage.get("phase") for stage in stages] != expected:
            issues.append("incomplete_exercise")
        has_slots = any("serving_slots" in stage for stage in stages)
        baseline = {}
        for stage in stages:
            name = stage.get("phase")
            if name not in expected:
                continue
            if stage.get("complete") is not True:
                issues.append(f"{name}:not_completed")
            transitions[name] = {}
            if has_slots:
                slots = stage.get("serving_slots")
                active = {p for p in pools if phase(p) != name}
                if (
                    not isinstance(slots, dict)
                    or set(slots) != active
                    or any(type(n) is not int or n < 1 for n in slots.values())
                ):
                    issues.append(f"{name}:invalid_serving_slots")
                else:
                    transitions[name]["serving_slots"] = slots
                    if name == "healthy":
                        baseline = slots
                    elif any(n != baseline.get(p) for p, n in slots.items()):
                        issues.append(f"{name}:changed_serving_slots")
            if name == "healthy":
                continue
            transitions[name]["restored"] = stage.get("restored") is True
            if not transitions[name]["restored"]:
                issues.append(f"{name}:not_restored")
            elif not confirmed_restore(stage, allow_legacy=True):
                issues.append(f"{name}:unconfirmed_recovery")
                transitions[name]["restored"] = False
            for field in ("drain_ms", "restore_ms"):
                try:
                    transitions[name][field] = number(stage.get(field), field)
                except ValueError:
                    issues.append(f"{name}:invalid_{field}")

    reference = None
    windows = {}
    for name in expected:
        rows = grouped[name]
        if not rows:
            issues.append(f"{name}:missing")
            continue
        try:
            window = _window(rows, policy)
            # capacity validates seq, planned_ms, rate and the class sequence.
            plan = tuple(window[key] for key in _PLAN)
            if None in plan:
                raise ValueError("incomplete plan")
        except (KeyError, TypeError, ValueError, OverflowError):
            issues.append(f"{name}:invalid_window")
            continue
        if any(w["window"] == window["window"] for w in windows.values()):
            issues.append(f"{name}:duplicate_window")
        if source != "import" and source != window["source"]:
            issues.append(f"{name}:source_mismatch")
        windows[name] = window
        if not fleet and window.get("gateway_scope", "single") != "single":
            issues.append(f"{name}:expected_single_gateway")
        if reference is None:
            reference = plan
        if plan != reference:
            issues.append(f"{name}:different_config_or_arrivals")
        for reason in window["reasons"]:
            if reason not in SLO_REASONS:
                issues.append(f"{name}:{reason}")
        profile = rows[0]["profile"]
        categories = ("short", "long") if profile == "mixed" else (profile,)
        for key in categories:
            if window["by_workload"].get(key, {}).get("attempts", 0) < min_class:
                issues.append(f"{name}:{key}:insufficient_requests")

    modes = {w.get("prefix_mode", "legacy") for w in windows.values()}
    prefix_mode = next(iter(modes)) if len(modes) == 1 else None
    if len(modes) > 1:
        issues.append("different_prefix_modes")
    if prefix_mode in ("unique", "replay"):
        markers = {w.get("prefix_id") for w in windows.values()}
        if None in markers:
            issues.append("missing_prefix_id")
        elif prefix_mode == "unique" and len(markers) != len(windows):
            issues.append("reused_window_prefix")
        elif prefix_mode == "replay" and len(markers) != 1:
            issues.append("different_replay_prefixes")

    strategy = None
    if len({receipt_signature(w) for w in windows.values()}) > 1:
        issues.append("different_gateway_receipts")
    if not issues and source != "import":
        try:
            strategy = _observed_strategy(bundle)
        except ValueError as exc:
            issues.append(str(exc))
    if (
        not issues
        and source == "inference"
        and not _same_lengths(bundle["rows"], prefix_mode, token_limits)
    ):
        issues.append("inconsistent_token_counts")

    summary = None
    if not issues:
        healthy = windows["healthy"]
        rest = {p: windows[phase(p)] for p in pools}
        summary = _worst(healthy, rest)
        summary["by_workload"] = {
            k: _worst(v, {p: w["by_workload"][k] for p, w in rest.items()})
            for k, v in healthy["by_workload"].items()
        }
    meets = None if issues else all(w["qualified"] for w in windows.values())
    gate = "unknown" if issues or source != "inference" else "pass" if meets else "fail"
    return {
        "schema": bundle["schema"] + "/report",
        "source": source,
        "effective_strategy": strategy,
        "scope": "observed_at_tested_rate",
        "gateway_scope": "single" if bundle.get("shared_pools") is False else "unverified",
        "prefix_mode": prefix_mode,
        "pools": pools,
        "policy": policy,
        "status": "unknown" if issues else "measured",
        "meets_slo": meets,
        "inference_gate": gate,
        "issues": list(dict.fromkeys(issues)),
        "n_minus_one": summary,
        "windows": windows,
        "transitions": transitions,
    }
