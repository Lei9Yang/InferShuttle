"""Regression gate for two runs of identical request plans."""

import re

from .gateways import read_layout
from .report import (
    DEFAULTS,
    LABELS,
    OUTCOMES,
    SLO_REASONS,
    SOURCES,
    VERSION,
    _digest,
    inconsistent_receipts,
    label,
    number,
    validate_policy,
    validate_prefix,
)

_METRICS = ("goodput_rps", "attainment", "ttft_ms_p95", "tpot_ms_p95")


def _check_metrics(stats, seconds):
    n = number(stats["attempts"], "attempts", 1, integer=True)
    counts = stats["counts"]
    if sum(number(counts[k], k, 0, n, integer=True) for k in OUTCOMES) != n:
        raise ValueError("inconsistent outcome counts")
    met = number(stats["met"], "met", 0, counts["ok"], integer=True)
    number(stats["unknown"], "unknown", 0, counts["ok"] - met, integer=True)
    if stats["attainment"] != met / n or stats["goodput_rps"] != met / seconds:
        raise ValueError("inconsistent SLO metrics")


def _partition(total, groups):
    if any(sum(c[k] for c in groups) != total[k] for k in ("attempts", "met", "unknown")) or any(
        sum(c["counts"][k] for c in groups) != total["counts"][k] for k in OUTCOMES
    ):
        raise ValueError("inconsistent workload or gateway counts")


def _check_gateways(w, count, seconds):
    if count == 1 and "by_gateway" not in w:  # original v1 reports
        return
    gateways = w["by_gateway"]
    if set(gateways) != {f"g{i}" for i in range(count)}:
        raise ValueError("incomplete gateway coverage")
    fingerprints = set()
    for i in range(count):
        g = gateways[f"g{i}"]
        if g["attempts"] != len(range(i, w["attempts"], count)):
            raise ValueError("inconsistent round-robin attempt count")
        if g["by_workload"].keys() != w["by_workload"].keys():
            raise ValueError("incomplete gateway workload coverage")
        _check_metrics(g, seconds)
        for stats in g["by_workload"].values():
            _check_metrics(stats, seconds)
        _partition(g, g["by_workload"].values())
        if count > 1 or g["receipt_observed"]:
            if (
                g["distinct_instances"] != 1
                or g["receipt_observed"] != g["attempts"]
                or not re.fullmatch(r"[0-9a-f]{24}", g["gateway_fingerprint"] or "")
            ):
                raise ValueError("unconfirmed gateway response")
            fingerprints.add(g["gateway_fingerprint"])
        elif g["distinct_instances"] or g["gateway_fingerprint"] is not None:
            raise ValueError("inconsistent gateway response counts")
    if w["gateway_verified"] is not (len(fingerprints) == count):
        raise ValueError("gateway instances are not distinct")
    if count > 1 and not w["gateway_verified"]:
        raise ValueError("unverified gateway group")
    _partition(w, gateways.values())
    for kind, summary in w["by_workload"].items():
        _partition(summary, [g["by_workload"][kind] for g in gateways.values()])


def _series(w):
    groups = {"overall": w}
    for kind, stats in w["by_workload"].items():
        groups["workload/" + label(kind, "workload")] = stats
    if w.get("gateway_count", 1) > 1:
        for name, gateway in w["by_gateway"].items():
            groups[f"gateway/{name}"] = gateway
            for kind, stats in gateway["by_workload"].items():
                groups[f"gateway/{name}/workload/{kind}"] = stats
    return groups


def _index(report):
    if (
        not isinstance(report, dict)
        or type(report.get("schema_version")) is not int
        or report["schema_version"] != VERSION
        or not isinstance(report.get("windows"), list)
        or not report["windows"]
        or not isinstance(report.get("policy"), dict)
        or set(report["policy"]) != set(DEFAULTS)
    ):
        raise ValueError("expected a nonempty capacity report v1")
    policy = validate_policy(**report["policy"])
    out = {}
    for w in report["windows"]:
        for k in (*LABELS, "window", "plan_id"):
            label(w[k], k)
        number(w["rate"], "rate", 0.01, 10_000)
        if w.get("source", "unspecified") not in SOURCES:
            raise ValueError("invalid measurement source")
        seconds = number(w["duration_ms"], "duration_ms", 0.001) / 1000
        _check_metrics(w, seconds)
        layout = read_layout(w)
        _check_gateways(w, layout["gateway_count"], seconds)
        classes = w["by_workload"].values()
        for stats in classes:
            _check_metrics(stats, seconds)
        _partition(w, classes)
        series = _series(w).values()
        if (
            set(w["reasons"]) - SLO_REASONS
            or w["attempts"] < policy["min_requests"]
            or w["unknown"]
            or w["counts"]["dropped"]
            or not w["by_workload"]
            or any((c["lag_ms_p95"] or 0) > policy["max_lag_ms"] for c in series)
        ):
            raise ValueError("load cannot be compared, inspect the window reasons")
        meets = all(c["attainment"] >= policy["min_attainment"] for c in series)
        if w["qualified"] is not meets or bool(w["reasons"]) == meets:
            raise ValueError("inconsistent qualification")
        key = (
            *(w[k] for k in LABELS if k != "config_id"),
            tuple(layout.values()),
            w.get("source", "unspecified"),
            validate_prefix(w),
            w.get("template_id"),
            w.get("seed"),
            w["rate"],
            w["attempts"],
            w["timeout_s"],
            w["max_inflight"],
            w["plan_id"],
            _digest(w["input_distribution"]),
        )
        if key in out:
            raise ValueError("ambiguous repeats, use a distinct replay seed for each trial")
        out[key] = w
    if any(inconsistent_receipts(out.values())):
        raise ValueError("gateway identities changed between windows")
    return out


def _metrics(before, after, tolerance):
    if before["attempts"] != after["attempts"] or not before["counts"]["ok"]:
        raise ValueError("different workload sizes or no usable baseline")
    changes = {}
    for key in _METRICS:
        x = number(before[key], key)
        y = after[key]
        if y is None and not after["counts"]["ok"]:
            worse = True
        else:
            number(y, key)
            if key == "attainment":
                worse = y + tolerance < x
            elif key == "goodput_rps":
                worse = y < x * (1 - tolerance)
            else:
                worse = y > x * (1 + tolerance)
        changes[key] = dict(baseline=x, candidate=y, regression=worse)
    return changes


def _measurement(w):
    # Recomputing historical v1 single-endpoint rows adds receipt diagnostics
    # without creating a second measurement of the same prompt prefix.
    if w.get("gateway_count", 1) == 1:
        extra = {*read_layout(w), "gateway_verified", "by_gateway"}
        return {k: v for k, v in w.items() if k not in extra}
    return w


def compare(baseline, candidate, *, tolerance=0.05):
    """Return a structured verdict. Raise ValueError when no fair comparison is possible."""
    number(tolerance, "tolerance", 0, 1)
    try:
        before, after = _index(baseline), _index(candidate)
        if baseline["policy"] != candidate["policy"] or before.keys() != after.keys():
            raise ValueError("different SLO policy, load plan or target labels")
        prefixes = {}
        for w in (*before.values(), *after.values()):
            if w.get("prefix_mode") == "unique":
                measurement = _measurement(w)
                if prefixes.setdefault(w["prefix_id"], measurement) != measurement:
                    raise ValueError("unique prefix reused across distinct measurements")
        windows = []
        for key, a in before.items():
            b = after[key]
            series_a, series_b = _series(a), _series(b)
            if series_a.keys() != series_b.keys():
                raise ValueError("different workload classes")
            groups = {
                name: _metrics(stats, series_b[name], tolerance)
                for name, stats in series_a.items()
            }
            lost = a["qualified"] and not b["qualified"]
            regression = not b["qualified"] or any(
                m["regression"] for g in groups.values() for m in g.values()
            )
            windows.append(
                dict(
                    **read_layout(a),
                    baseline=a["window"],
                    candidate=b["window"],
                    pool=a["pool"],
                    phase=a["phase"],
                    source=a.get("source", "unspecified"),
                    prefix_mode=a.get("prefix_mode", "legacy"),
                    rate=a["rate"],
                    baseline_config=a["config_id"],
                    candidate_config=b["config_id"],
                    metrics=groups,
                    qualification_lost=lost,
                    candidate_slo_failed=not b["qualified"],
                    regression=regression,
                )
            )
        failed = any(w["regression"] for w in windows)
        return dict(
            schema_version=VERSION,
            tolerance=tolerance,
            windows=windows,
            status="regression" if failed else "pass",
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed capacity report") from exc
