"""Bind capacity and withdrawal observations to the planned set of direct gateways."""

import re

from .gate import require


def fleet(plan):
    return plan.get("gateway_scope", "single") == "fleet"


def layout(plan):
    if not fleet(plan):
        require(
            plan.get("gateway_scope", "single") == "single"
            and "gateway_count" not in plan
            and "topology_id" not in plan,
            "gateway_count and topology_id require gateway_scope = fleet",
        )
        return dict(
            gateway_scope="single", gateway_count=1, gateway_policy="single", topology_id=None
        )
    from benchmarks.capacity.gateways import gateway_layout

    require(
        "gateway_count" in plan and "topology_id" in plan,
        "gateway_scope = fleet requires both gateway_count and topology_id",
    )
    expected = gateway_layout(plan["gateway_count"], plan["topology_id"])
    require(expected["gateway_scope"] == "fleet", "a fleet needs at least two direct gateways")
    return expected


def verify_rows(rows, plan):
    expected = layout(plan)
    multi = fleet(plan)
    n = expected["gateway_count"]
    for row in rows:
        # Old single-gateway v1 files had no topology labels. Never infer a fleet.
        require(
            all(row.get(k, None if multi else v) == v for k, v in expected.items()),
            "gateway scope, count, distribution or topology changed",
        )
        index = row.get("gateway_index", None if multi else 0)
        require(type(index) is int and index == row["seq"] % n, "unexpected gateway assignment")


def verify_instance_set(window, plan, side, report):
    """Keep one ordered set of process receipts per run, across all loads and phases."""
    n = plan.get("gateway_count", 1)
    entries = window["by_gateway"]
    legacy = n == 1 and entries["g0"]["receipt_observed"] == 0
    require(
        (legacy or window["gateway_verified"] is True)
        and set(entries) == {f"g{i}" for i in range(n)},
        f"{side}: unverified or incomplete gateway set",
    )
    fingerprints = {}
    for name, group in entries.items():
        if legacy:
            continue
        fingerprint = group["gateway_fingerprint"]
        require(
            isinstance(fingerprint, str)
            and re.fullmatch("[0-9a-f]{24}", fingerprint)
            and group["distinct_instances"] == 1
            and group["receipt_observed"] == group["attempts"] > 0,
            f"{side} {name}: missing or inconsistent server receipts",
        )
        classes = group["by_workload"]
        require(
            classes.keys() == window["by_workload"].keys()
            and all(
                g["attempts"] >= plan["policy"]["min_per_workload"] for g in classes.values()
            ),
            f"{side} {name}: missing or undersampled class",
        )
        fingerprints[name] = fingerprint
    require(legacy or len(set(fingerprints.values())) == n, f"{side}: duplicate gateway process")
    instances = report.setdefault("gateway_instances", {})
    require(
        instances.setdefault(side, fingerprints) == fingerprints,
        f"{side}: gateway identities changed during measurement",
    )
    # A missing comparison is already inconclusive in the capacity check. Keep
    # any independently verified withdrawal failure visible in that case.
    if side == "resilience" and "candidate" in instances:
        require(
            instances.get("candidate") == fingerprints,
            "candidate capacity and withdrawal must measure the same gateway instances",
        )


def analyze_exercise(bundle, plan):
    limits = plan["limits"]
    token_limits = (limits["max_prompt_token_delta"], limits["max_output_token_delta"])
    if not fleet(plan):
        from benchmarks.resilience import analyze

        require(
            bundle.get("shared_pools") is False
            and bundle.get("gateway_scope", "single") == "single"
            and type(bundle.get("gateway_count", 1)) is int
            and bundle.get("gateway_count", 1) == 1
            and bundle.get("gateway_policy", "single") == "single"
            and bundle.get("topology_id") is None,
            "requires a verified single-gateway exercise",
        )
        return analyze(bundle, token_limits=token_limits)

    from benchmarks.resilience import analyze_fleet
    from benchmarks.resilience.fleet_report import FLEET_SCHEMA

    require(
        bundle["schema"] == FLEET_SCHEMA and bundle["shared_pools"] is True,
        "a fleet plan requires a shared-pool withdrawal exercise",
    )
    require(
        all(bundle[k] == v for k, v in layout(plan).items()),
        "fleet exercise layout differs from the release plan",
    )
    require(
        bundle["gateways"] == [f"g{i}" for i in range(plan["gateway_count"])],
        "unexpected fleet gateway list",
    )
    require(
        set(bundle["manifest"]) == set(plan["pools"])
        and all(p["model"] == plan["model"] for p in bundle["manifest"].values()),
        "shared pool manifest differs from the release plan",
    )
    return analyze_fleet(bundle, token_limits=token_limits)
