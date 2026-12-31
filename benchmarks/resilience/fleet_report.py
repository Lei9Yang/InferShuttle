"""Validate per-process witnesses before accepting a shared-pool withdrawal."""

import hashlib
import json
import re

from benchmarks.capacity.gateways import gateway_layout

from .report import _analyze, _worst, phase

FLEET_SCHEMA = "infershuttle.resilience.fleet/v1"


def tag(value):
    """Short, non-authorizing references to revisions, owners and manifests."""
    text = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def identifier(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{24}", value) is not None


def _require(ok, issue):
    if not ok:
        raise ValueError(issue)


def manifest_for(pools, model):
    """Use the public parts of RedisFleet's model and capacity contract only."""
    manifest = {}
    for pool, item in pools.items():
        _require(item["model"] == model, "different_models")
        version = item["version"]
        _require(
            isinstance(version, str) and re.fullmatch(r"[\w.-]{1,128}", version, re.ASCII),
            "invalid_version",
        )
        for key, minimum in (("slots", 1), ("token_capacity", 0)):
            _require(type(item[key]) is int and item[key] >= minimum, "invalid_pool_limit")
        member = {k: item[k] for k in ("model", "version", "slots", "token_capacity")}
        for field in ("contract", "context_limit", "supports_tools"):
            if (value := item.get(field)) is None:
                continue
            if field == "contract":
                _require(
                    isinstance(value, str) and re.fullmatch(r"[\w.-]{1,128}", value, re.ASCII),
                    "invalid_contract",
                )
            elif field == "context_limit":
                _require(type(value) is int and value > 0, "invalid_context_limit")
            else:
                _require(type(value) is bool, "invalid_tools_capability")
            member[field] = value
        manifest[pool] = member
    return manifest


def _witnesses(bundle, windows, report):
    count = bundle["gateway_count"]
    topology = bundle["topology_id"]
    layout = gateway_layout(count, topology)
    _require(layout["gateway_scope"] == "fleet", "invalid_gateway_count")
    names = [f"g{i}" for i in range(count)]
    domain = bundle["domain_id"]
    _require(identifier(domain), "invalid_domain")
    _require(
        bundle["shared_pools"] is True
        and bundle["gateway_scope"] == "fleet"
        and bundle["gateway_policy"] == "round-robin"
        and bundle["gateways"] == names,
        "invalid_gateway_scope",
    )
    pools = bundle["pools"]
    manifest = manifest_for(bundle["manifest"], windows["healthy"]["model"])
    _require(set(manifest) == set(pools), "missing_pool")
    stages = bundle["stages"]
    _require([s["phase"] for s in stages] == [phase(p) for p in (None, *pools)], "missing_stage")
    _require(bundle["source"] in ("inference", "simulation"), "invalid_source")
    initial = stages[0]["before"]
    identities = {k: initial[k]["gateway_fingerprint"] for k in names}
    _require(
        all(identifier(v) for v in identities.values())
        and len(set(identities.values())) == count,
        "duplicate_or_invalid_instance",
    )
    locals_ = {k: initial[k]["local_revision"] for k in names}
    _require(all(identifier(v) for v in locals_.values()), "invalid_local_revision")
    revisions, owners = set(), set()
    full = {p: item["slots"] for p, item in manifest.items()}
    minimum = report["policy"]["min_per_workload"]

    def verify(witnesses, lost, owner, revision):
        _require(set(witnesses) == set(names), "incomplete_gateway_observation")
        slots = {p: n for p, n in full.items() if p != lost}
        for key in names:
            entry = witnesses[key]
            _require(
                entry["gateway_fingerprint"] == identities[key]
                and entry["local_revision"] == locals_[key]
                and entry["domain_id"] == domain
                and entry["fleet_revision"] == entry["effective_revision"] == revision
                and entry["manifest_id"] == tag(manifest)
                and tag(entry["serving_slots"]) == tag(slots)
                and entry["drained"] == lost
                and entry["owner_id"] == owner
                and type(entry["active"]) is int
                and entry["active"] == 0,
                "inconsistent_gateway_observation",
            )

    for stage, lost in zip(stages, (None, *pools), strict=True):
        name = phase(lost)
        window = windows[name]
        _require(
            window["gateway_scope"] == "fleet"
            and window["gateway_count"] == count
            and window["gateway_policy"] == "round-robin"
            and window["topology_id"] == topology
            and window["gateway_verified"] is True
            and set(window["by_gateway"]) == set(names),
            "gateway_receipts_missing_or_mismatched",
        )
        _require(window.get("prefix_mode") in ("unique", "replay"), "missing_prefix_mode")
        for key, entry in window["by_gateway"].items():
            _require(
                entry["gateway_fingerprint"] == identities[key], "data_plane_instance_mismatch"
            )
            groups = entry["by_workload"]
            _require(
                set(groups) == set(window["by_workload"])
                and all(group["attempts"] >= minimum for group in groups.values()),
                "insufficient_gateway_class_samples",
            )
        _require(
            tag(stage["serving_slots"]) == tag({p: n for p, n in full.items() if p != lost}),
            "serving_slots_mismatch",
        )
        first = stage["before"]["g0"]
        revision = first["fleet_revision"]
        _require(identifier(revision) and revision not in revisions, "repeated_fleet_revision")
        revisions.add(revision)
        owner = first["owner_id"]
        if lost is None:
            _require(owner is None, "prior_drain")
        else:
            _require(identifier(owner) and owner not in owners, "invalid_drain_owner")
            owners.add(owner)
        verify(stage["before"], lost, owner, revision)
        verify(stage["after"], lost, owner, revision)
        if lost:
            restored = stage["restore"]["g0"]["fleet_revision"]
            _require(
                identifier(restored) and restored not in revisions, "missing_resume_revision"
            )
            revisions.add(restored)
            verify(stage["restore"], None, None, restored)
        report["transitions"][name]["confirmed_gateways"] = names
    report.update(
        gateway_count=count,
        gateways=names,
        topology_id=topology,
        domain_id=domain,
        gateway_policy="round-robin",
        gateway_fingerprints=identities,
        manifest=manifest,
    )


def analyze_fleet(bundle, *, token_limits=(2, 0)):
    """Recompute one global arrival stream, not a sum of gateway capacities."""
    if not isinstance(bundle, dict) or bundle.get("schema") != FLEET_SCHEMA:
        raise ValueError(f"expected {FLEET_SCHEMA}")
    report = _analyze(bundle, fleet=True, token_limits=token_limits)
    report["gateway_scope"] = "fleet"
    try:
        _witnesses(bundle, report["windows"], report)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError) as exc:
        issue = str(exc) if isinstance(exc, ValueError) else "incomplete_fleet_evidence"
        report["issues"].append(issue)
        report.update(
            status="unknown", inference_gate="unknown", n_minus_one=None, meets_slo=None
        )
    if report["n_minus_one"] is not None:
        windows = report["windows"]
        report["n_minus_one"]["by_gateway"] = {
            name: _worst(
                windows["healthy"]["by_gateway"][name],
                {p: windows[phase(p)]["by_gateway"][name] for p in report["pools"]},
            )
            for name in report["gateways"]
        }
    return report
