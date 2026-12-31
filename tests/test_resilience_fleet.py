"""Synthetic fleet evidence for validator tests. No physical capacity claims."""

import os
import unittest
from copy import deepcopy
from unittest.mock import patch

from benchmarks.capacity.gateways import gateway_layout
from benchmarks.resilience import analyze, analyze_fleet
from benchmarks.resilience.cli import _fleet_targets, _parser
from benchmarks.resilience.fleet_report import FLEET_SCHEMA, tag
from benchmarks.resilience.report import phase
from tests.test_resilience import data, httpx


def fleet_bundle(rows, pools, policy):
    """Build matching control-plane fixtures for a caller's synthetic global stream."""
    first = rows[0]
    layout = gateway_layout(first["gateway_count"], first["topology_id"])
    names = [f"g{i}" for i in range(layout["gateway_count"])]
    fingerprints = {f"g{r['gateway_index']}": r["gateway_fingerprint"] for r in rows}
    manifest = {
        p: dict(version="v1", model=first["model"], slots=i + 1, token_capacity=0)
        for i, p in enumerate(pools)
    }
    domain = tag("fixture-domain")

    def witnesses(lost, step):
        return {
            k: dict(
                gateway_fingerprint=fingerprints[k],
                local_revision=tag("local-" + k),
                domain_id=domain,
                fleet_revision=tag(step),
                effective_revision=tag(step),
                manifest_id=tag(manifest),
                drained=lost,
                owner_id=tag(lost) if lost else None,
                serving_slots={p: m["slots"] for p, m in manifest.items() if p != lost},
                active=0,
            )
            for k in names
        }

    stages = []
    for i, lost in enumerate((None, *pools)):
        before = witnesses(lost, 2 * i)
        stage = dict(
            phase=phase(lost),
            complete=True,
            before=before,
            after=deepcopy(before),
            serving_slots=before["g0"]["serving_slots"].copy(),
        )
        if lost:
            stage.update(
                restored=True, drain_ms=1.2, restore_ms=1.5, restore=witnesses(None, 2 * i + 1)
            )
        stages.append(stage)
    return dict(
        schema=FLEET_SCHEMA,
        shared_pools=True,
        source=first["source"],
        domain_id=domain,
        policy=policy,
        manifest=manifest,
        rows=rows,
        pools=pools,
        stages=stages,
        gateways=names,
        **layout,
    )


def sample():
    fixture = data()
    for i, row in enumerate(fixture["rows"]):
        index = row["seq"] % 2
        long = row["seq"] < 2
        row.update(
            source="inference",
            gateway_index=index,
            gateway_fingerprint=tag(index),
            prefix_mode="unique",
            prefix_id=str(10**17 + i // 8),
            input_size=512 if long else 16,
            workload="long" if long else "short",
            **gateway_layout(2, "fixture"),
        )
    return fleet_bundle(
        fixture["rows"],
        fixture["pools"],
        dict(min_requests=8, min_per_workload=1, min_attainment=0.8),
    )


class FleetAnalysis(unittest.TestCase):
    def test_independent_class_budget_on_each_gateway(self):
        bundle = sample()
        with self.assertRaises(ValueError):
            analyze(bundle)
        valid = analyze_fleet(bundle)
        self.assertEqual(valid["inference_gate"], "pass", valid["issues"])
        self.assertEqual(valid["n_minus_one"]["goodput_rps"], 10)
        self.assertEqual(valid["n_minus_one"]["by_gateway"]["g0"]["goodput_rps"], 5)
        bundle["rows"][10].update(outcome="rejected", status=429)
        report = analyze_fleet(bundle)
        self.assertEqual(report["inference_gate"], "fail", report["issues"])
        self.assertEqual(report["windows"]["without-a"]["attainment"], 7 / 8)
        self.assertEqual(report["n_minus_one"]["goodput_rps"], 8.75)
        self.assertEqual(report["windows"]["without-a"]["by_gateway"]["g0"]["attainment"], 3 / 4)

    def test_unknown_if_gateway_scope_or_receipts_are_incomplete(self):
        for case, change in {
            "missing": lambda b: b["stages"][1]["before"].pop("g1"),
            "stale": lambda b: b["stages"][1]["after"]["g0"].update(
                effective_revision=tag("old")
            ),
            "owner": lambda b: b["stages"][1]["before"]["g1"].update(owner_id=tag("other")),
            "not ready": lambda b: b["stages"][2]["after"]["g1"].update(active=1),
            "restart": lambda b: b["stages"][1]["after"]["g1"].update(
                gateway_fingerprint=tag("new")
            ),
            "missing resume": lambda b: b["stages"][1].pop("restore"),
            "no drain receipt": lambda b: b["stages"][1].update(drain_acknowledged=False),
            "no clearance": lambda b: b["stages"][2].update(shared_drain_cleared=False),
            "missing confirmation": lambda b: b["stages"][2].update(
                recovery="observed_without_receipt"
            ),
            "invalid flag": lambda b: b["stages"][1].update(drain_acknowledged=1),
            "changed slots": lambda b: b["stages"][1]["restore"]["g0"]["serving_slots"].update(
                a=4
            ),
            "different authority": lambda b: b["stages"][2]["before"]["g0"].update(
                domain_id=tag(99)
            ),
            "version drift": lambda b: b["manifest"]["a"].update(version="changed"),
            "wrong topology": lambda b: b.update(topology_id="elsewhere"),
            "local only": lambda b: b.update(shared_pools=False),
            "missing receipt": lambda b: b["rows"][0].pop("gateway_fingerprint"),
            "replayed receipt": lambda b: b["rows"][1].update(gateway_fingerprint=tag(0)),
            "wrong index": lambda b: b["rows"][3].update(gateway_index=0),
            "insufficient subgroup": lambda b: b["policy"].update(min_per_workload=2),
            "wrong instance": lambda b: [
                r.update(gateway_fingerprint=tag(3)) for r in b["rows"] if r["gateway_index"] == 1
            ],
        }.items():
            with self.subTest(case=case):
                bundle = sample()
                change(bundle)
                result = analyze_fleet(bundle)
                self.assertEqual(result["status"], "unknown", result["issues"])
                self.assertIsNone(result["n_minus_one"])
                self.assertEqual(result["inference_gate"], "unknown")

    @unittest.skipIf(httpx is None, "fleet target validation uses the platform HTTP client")
    def test_target_validation_never_contacts_external_services(self):
        cli = _parser()
        base = [
            "fleet",
            "--isolated-test",
            "--pools",
            "a,b",
            "--topology-id",
            "pair",
            "--fleet-revision",
            "b" * 32,
            "--source",
            "simulation",
            "--rate",
            "8",
            "--output",
            "unused",
            "--model",
            "chat",
            "--hardware",
            "fixture",
            "--config-id",
            "local",
            "--base-url",
            "http://127.0.0.1:3000/v1",
        ]
        with patch.dict(os.environ, INFER_API_KEY="tenant", INFER_ADMIN_KEY="admin"):
            for candidate in (
                "http://127.0.0.1:3000/v1/",
                "http://example.invalid/v1",
                "https://example.invalid/v1",
                "http://127.0.0.1:3333/admin/v1",
                "http://127.0.0.1:3333/v1?token=a",
            ):
                with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                    _fleet_targets(cli.parse_args(base + ["--base-url", candidate]), {})
            allowed = cli.parse_args(
                base + ["--allow-remote", "--base-url", "https://test.invalid/v1"]
            )
            self.assertEqual(len(_fleet_targets(allowed, {})), 2)
