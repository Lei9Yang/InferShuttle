"""Aggregate complete fixed-rate request windows without dropping failed attempts."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from statistics import median

from benchmarks.workload import payload

from .gateways import read_layout, validate_assignment

VERSION = 1
SOURCES = ("unspecified", "simulation", "inference")
PREFIX_MODES = ("unique", "replay")
LABELS = ("pool", "model", "hardware", "config_id", "phase", "profile")
OUTCOMES = ("ok", "rejected", "timeout", "interrupted", "error", "dropped")
SLO_REASONS = {
    "attainment",
    "workload_attainment",
    "gateway_attainment",
    "gateway_workload_attainment",
}
DEFAULTS = dict(ttft_ms=500, tpot_ms=15, min_attainment=0.95, min_requests=30, max_lag_ms=50)


def label(value, field):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}", value)
        or "://" in value
    ):
        raise ValueError(f"invalid public label: {field}")
    return value


def number(value, field, low=0, high=1e12, *, integer=False):
    if (
        not (type(value) is int or (not integer and type(value) is float))
        or not low <= value <= high
    ):
        raise ValueError(f"invalid {field}, expected a number in [{low}, {high}]")
    return value


def _digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _record_number(*parts):
    """Use a fixed 18 decimal digits, with no user, clock or machine data."""
    return 10**17 + int(_digest(parts), 16) % (9 * 10**17)


TEMPLATE_ID = _digest(payload("model", _record_number("template", 0), 1, 2))[:16]


def prefix_id_for_seed(seed):
    number(seed, "seed", 0, 2**31 - 1, integer=True)
    return str(_record_number("replay", seed))


def validate_prefix(row):
    """Allow old v1 files to be read, without implying that their prefixes were isolated."""
    mode, prefix = row.get("prefix_mode", "legacy"), row.get("prefix_id")
    if mode == "legacy" and prefix is None:
        return mode
    if (
        mode not in PREFIX_MODES
        or not isinstance(prefix, str)
        or not re.fullmatch(r"[1-9][0-9]{17}", prefix)
    ):
        raise ValueError("invalid prefix mode or identifier")
    if mode == "replay" and prefix != prefix_id_for_seed(row.get("seed")):
        raise ValueError("replay prefix does not match seed")
    return mode


def _p95(values):
    values = sorted(v for v in values if v is not None)
    return values[math.ceil(len(values) * 0.95) - 1] if values else None


def _validate(row):
    if (
        not isinstance(row, dict)
        or type(row.get("schema_version", VERSION)) is not int
        or row.get("schema_version", VERSION) != VERSION
    ):
        raise ValueError("invalid capacity sample version")
    for key in ("window", *LABELS):
        label(row.get(key), key)
    if row.get("source", "unspecified") not in SOURCES:
        raise ValueError("invalid measurement source")
    if row.get("template_id") is not None:
        label(row["template_id"], "template_id")
    label(row.get("workload", row["profile"]), "workload")
    number(row.get("seq"), "seq", integer=True)
    validate_assignment(row)
    number(row.get("rate"), "rate", 0.01, 10_000)
    if row.get("outcome") not in OUTCOMES:
        raise ValueError("invalid outcome")
    if row.get("status") is not None:
        number(row["status"], "status", 100, 599, integer=True)
        if row["outcome"] == "ok" and row["status"] != 200:
            raise ValueError("successful sample must have HTTP status 200")
    planned = number(row.get("planned_ms"), "planned_ms")
    if not math.isclose(planned, row["seq"] * 1000 / row["rate"], abs_tol=0.001):
        raise ValueError("planned_ms does not match fixed-rate schedule")
    sent = row.get("sent_ms")
    if row["outcome"] == "dropped":
        if sent is not None:
            raise ValueError("locally dropped request cannot have sent_ms")
    else:
        number(sent, "sent_ms", planned)
    end = number(row.get("end_ms"), "end_ms", sent if sent is not None else planned)
    for k in ("ttft_ms", "tpot_ms"):
        if row.get(k) is not None:
            number(row[k], k, 0, end - (sent or 0) + 0.001)
    for k in (
        "prompt_tokens",
        "completion_tokens",
        "max_tokens",
        "planned_count",
        "max_inflight",
    ):
        if row.get(k) is not None:
            number(row[k], k, 1, integer=True)
    for k in ("input_size", "seed"):
        if row.get(k) is not None:
            number(row[k], k, integer=True)
    if row.get("timeout_s") is not None:
        number(row["timeout_s"], "timeout_s", 0.001)
    if row.get("cached_tokens") is not None:
        number(
            row["cached_tokens"], "cached_tokens", 0, row.get("prompt_tokens") or -1, integer=True
        )
    if (
        row.get("completion_tokens")
        and row.get("max_tokens")
        and row["completion_tokens"] > row["max_tokens"]
    ):
        raise ValueError("output exceeds max_tokens")
    if (
        row.get("completion_tokens")
        and row.get("ttft_ms") is not None
        and row.get("tpot_ms") is not None
        and sent is not None
    ):
        measured = row["ttft_ms"] + (row["completion_tokens"] - 1) * row["tpot_ms"]
        if measured > end - sent + 0.001:
            raise ValueError("token timing exceeds request duration")


def request_stats(rows, seconds, policy):
    """Describe a non-empty subset of validated attempts over an explicit duration.

    Used by fault drills to slice a continuous run without renumbering attempts.
    Only summarize() qualifies complete rate windows as capacity evidence.
    """
    n = len(rows)
    if not n:
        raise ValueError("expected at least one planned request")
    number(seconds, "duration in seconds", 0.000001)
    for key in ("ttft_ms", "tpot_ms"):
        number(policy.get(key), key, 0.001)
    counts = Counter(r["outcome"] for r in rows)
    ok = [r for r in rows if r["outcome"] == "ok"]
    cached = [r["cached_tokens"] for r in ok if r.get("cached_tokens") is not None]
    measured = [
        r
        for r in ok
        if r.get("prompt_tokens")
        and (r.get("completion_tokens") or 0) > 1
        and r.get("ttft_ms") is not None
        and r.get("tpot_ms") is not None
    ]
    met = sum(
        r["ttft_ms"] <= policy["ttft_ms"] and r["tpot_ms"] <= policy["tpot_ms"] for r in measured
    )
    lag = [r["sent_ms"] - r["planned_ms"] for r in rows if r.get("sent_ms") is not None]
    return dict(
        attempts=n,
        counts={k: counts[k] for k in OUTCOMES},
        http_status=dict(Counter(str(r["status"]) for r in rows if r.get("status") is not None)),
        met=met,
        unknown=len(ok) - len(measured),
        cached_tokens_observed=len(cached),
        cached_tokens_total=sum(cached) if cached else None,
        cache_hit_requests=sum(count > 0 for count in cached) if cached else None,
        attainment=met / n,
        miss_rate=(n - met) / n,
        rejection_rate=counts["rejected"] / n,
        interruption_rate=counts["interrupted"] / n,
        goodput_rps=met / seconds,
        throughput_rps=len(ok) / seconds,
        sent_rps=len(lag) / seconds,
        lag_ms_p95=_p95(lag),
        lag_ms_max=max(lag, default=None),
        ttft_ms_p95=_p95(r.get("ttft_ms") for r in ok),
        tpot_ms_p95=_p95(r["tpot_ms"] for r in measured),
        prompt_tokens_p95=_p95(r.get("prompt_tokens") for r in ok),
        completion_tokens_p95=_p95(r.get("completion_tokens") for r in ok),
    )


def _gateway_stats(rows, count, seconds, policy):
    if len(rows) < count:
        raise ValueError("too few planned requests to cover every gateway")
    result = {}
    identities = set()
    for index in range(count):
        subset = rows[index::count]  # validated fixed round robin, including unsent attempts
        classes = defaultdict(list)
        for row in subset:
            classes[row.get("workload", row["profile"])].append(row)
        receipts = Counter(
            r["gateway_fingerprint"] for r in subset if r.get("gateway_fingerprint")
        )
        observed = sum(receipts.values())
        fingerprint = next(iter(receipts)) if len(receipts) == 1 else None
        if fingerprint and observed == len(subset):
            identities.add(fingerprint)
        result[f"g{index}"] = dict(
            **request_stats(subset, seconds, policy),
            gateway_fingerprint=fingerprint,
            receipt_observed=observed,
            distinct_instances=len(receipts),
            by_workload={k: request_stats(v, seconds, policy) for k, v in classes.items()},
        )
    return result, len(identities) == count


def receipt_signature(window):
    """Ordered process identities. Only a wholly unobserved single gateway is legacy."""
    return tuple(
        group["gateway_fingerprint"]
        for _, group in sorted(window.get("by_gateway", {}).items())
        if group["receipt_observed"]
    )


def inconsistent_receipts(windows):
    """A process restart changes the experiment, even if the topology label is unchanged."""
    groups = defaultdict(list)
    for w in windows:
        key = (
            *(w[k] for k in LABELS),
            tuple(read_layout(w).values()),
            w.get("source", "unspecified"),
        )
        groups[key].append(w)
    for group in groups.values():
        if len({receipt_signature(w) for w in group}) > 1:
            yield from group


def _collapsed_inputs(rows):
    """Check the order of measured input lengths, without assuming one token per word."""
    first = rows[0]
    if (
        first.get("source") != "inference"
        or first.get("template_id") != TEMPLATE_ID
        or first["profile"] != "mixed"
    ):
        return False
    lengths = {"short": [], "long": []}
    padding = {"short": [], "long": []}
    for row in rows:
        kind = row.get("workload")
        if kind not in lengths or row.get("input_size") is None:
            return False  # handled by the plan checks
        if row["outcome"] == "ok" and row.get("prompt_tokens"):
            lengths[kind].append(row["prompt_tokens"])
            padding[kind].append(row["input_size"])
    # Rejections have no usable length; never hide a failed class behind missing usage.
    # Two tokens of prompt variation on either side can swamp a small padding gap.
    return (
        bool(lengths["short"] and lengths["long"])
        and min(padding["long"]) - max(padding["short"]) > 4
        and median(lengths["long"]) <= median(lengths["short"])
    )


def _window(rows, policy):
    rows.sort(key=lambda r: r["seq"])
    first = rows[0]
    layout = read_layout(first)
    fleet = layout["gateway_count"] > 1
    metadata = {
        k: first.get(k)
        for k in (
            *LABELS,
            "source",
            "rate",
            "timeout_s",
            "max_inflight",
            "seed",
            "template_id",
            "prefix_mode",
            "prefix_id",
        )
    }
    mode = validate_prefix(first)
    planned_count = first.get("planned_count")
    if planned_count is not None and planned_count != len(rows):
        raise ValueError("window does not contain all planned attempts")
    classes = defaultdict(list)
    distribution = Counter()
    plan = []
    for i, row in enumerate(rows):
        if i != row["seq"] or row.get("planned_count") != planned_count:
            raise ValueError("missing, duplicate or inconsistent attempt")
        if read_layout(row) != layout or any(row.get(k) != v for k, v in metadata.items()):
            raise ValueError("inconsistent labels or load settings within a window")
        kind = row.get("workload", row["profile"])
        classes[kind].append(row)
        shape = (kind, row.get("input_size"), row.get("max_tokens"))
        distribution[shape] += 1
        plan.append(shape)
    inputs = [
        dict(workload=k, input_size=size, max_tokens=limit, requests=n)
        for (k, size, limit), n in sorted(distribution.items(), key=lambda item: str(item[0]))
    ]
    # Include both the final arrival interval and any outstanding work after it.
    offered_ms = len(rows) * 1000 / first["rate"]
    duration_ms = max(offered_ms, max(r["end_ms"] for r in rows))
    stats = request_stats(rows, duration_ms / 1000, policy)
    by_workload = {k: request_stats(v, duration_ms / 1000, policy) for k, v in classes.items()}
    by_gateway, verified = _gateway_stats(
        rows, layout["gateway_count"], duration_ms / 1000, policy
    )
    endpoints = list(by_gateway.values()) if fleet else []
    subgroups = [group for endpoint in endpoints for group in endpoint["by_workload"].values()]
    checks = dict(
        incomplete_plan=planned_count is None
        or (first["profile"] == "mixed" and set(classes) != {"short", "long"})
        or any(size is None or limit is None for _, size, limit in distribution),
        invalid_request=any(r.get("status") in (400, 401, 403, 404, 422) for r in rows),
        insufficient_requests=len(rows) < policy["min_requests"],
        unknown=stats["unknown"] > 0,
        dropped=stats["counts"]["dropped"] > 0,
        send_lag=any(
            (group["lag_ms_p95"] or 0) > policy["max_lag_ms"]
            for group in (stats, *by_workload.values(), *endpoints, *subgroups)
        ),
        attainment=stats["attainment"] < policy["min_attainment"],
        workload_attainment=any(
            v["attainment"] < policy["min_attainment"] for v in by_workload.values()
        ),
        collapsed_mixed_inputs=_collapsed_inputs(rows)
        or (
            fleet
            and any(_collapsed_inputs(rows[i :: len(endpoints)]) for i in range(len(endpoints)))
        ),
        gateway_unverified=not verified and (fleet or bool(by_gateway["g0"]["receipt_observed"])),
        gateway_workload_coverage=any(
            v["by_workload"].keys() != classes.keys() for v in endpoints
        ),
        gateway_attainment=any(v["attainment"] < policy["min_attainment"] for v in endpoints),
        gateway_workload_attainment=any(
            v["attainment"] < policy["min_attainment"] for v in subgroups
        ),
    )
    reasons = [k for k, failed in checks.items() if failed]
    metadata["source"] = first.get("source", "unspecified")
    metadata["prefix_mode"] = mode
    if metadata["timeout_s"] is not None:
        metadata["timeout_s"] = float(metadata["timeout_s"])
    # Vary the prompt identifier only. The seed and request shapes still have to match.
    signature = [first.get("template_id"), first.get("seed"), plan]
    if mode != "legacy":
        signature.insert(0, mode)
    if fleet:
        signature.append(layout)
    return dict(
        **metadata,
        **layout,
        window=first["window"],
        **stats,
        duration_ms=duration_ms,
        drain_ms=duration_ms - offered_ms,
        input_distribution=inputs,
        by_workload=by_workload,
        gateway_verified=verified,
        by_gateway=by_gateway,
        plan_id=_digest(signature),
        qualified=not reasons,
        reasons=reasons,
    )


def _context(w):
    return {
        key: w[key]
        for key in (
            *LABELS,
            "gateway_scope",
            "gateway_count",
            "gateway_policy",
            "topology_id",
            "source",
            "prefix_mode",
            "template_id",
            "timeout_s",
            "max_inflight",
            "input_distribution",
        )
    }


def _capacity(windows):
    groups = defaultdict(lambda: defaultdict(list))
    for w in windows:
        groups[_digest(_context(w))][w["rate"]].append(w)
    for rates in groups.values():
        best = offered = None
        evidence = []
        blockers = {}
        for rate, trials in sorted(rates.items()):
            # Do not step past a failed lower rate or cherry-pick a single lucky repeat.
            blockers = {w["window"]: w["reasons"] for w in trials if not w["qualified"]}
            if blockers:
                break
            bound = min(w["goodput_rps"] for w in trials)
            if best is None or bound > best:
                best, offered = bound, rate
                evidence = [w["window"] for w in trials]
        yield dict(
            **_context(trials[0]),
            status="verified" if best is not None else "unverified",
            verified_goodput_rps=best,
            offered_rps=offered,
            windows=evidence,
            blockers=blockers,
        )


def validate_policy(*, ttft_ms, tpot_ms, min_attainment, min_requests, max_lag_ms):
    return dict(
        ttft_ms=number(ttft_ms, "ttft_ms", 0.001),
        tpot_ms=number(tpot_ms, "tpot_ms", 0.001),
        min_attainment=number(min_attainment, "min_attainment", 0.000001, 1),
        min_requests=number(min_requests, "min_requests", 1, integer=True),
        max_lag_ms=number(max_lag_ms, "max_lag_ms"),
    )


def summarize(
    rows, *, ttft_ms=500, tpot_ms=15, min_attainment=0.95, min_requests=30, max_lag_ms=50
):
    """Summarize public numeric telemetry only. Never copy response bodies or headers."""
    policy = validate_policy(
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        min_attainment=min_attainment,
        min_requests=min_requests,
        max_lag_ms=max_lag_ms,
    )
    groups = defaultdict(list)
    for row in rows:
        _validate(row)
        groups[row["window"]].append(row)
    if not groups:
        raise ValueError("no capacity samples")
    windows = [_window(group, policy) for group in groups.values()]
    for w in inconsistent_receipts(windows):
        w["reasons"].append("different_gateway_receipts")
        w["qualified"] = False
    unique_ids = [w["prefix_id"] for w in windows if w["prefix_mode"] == "unique"]
    if len(unique_ids) != len(set(unique_ids)):
        raise ValueError("unique prefix reused across windows")
    return dict(
        schema_version=VERSION, policy=policy, windows=windows, capacity=list(_capacity(windows))
    )
