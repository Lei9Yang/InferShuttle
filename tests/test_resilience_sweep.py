"""Closed-file matrix checks. All samples are hand-built validator fixtures."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.capacity.gateways import gateway_layout
from benchmarks.capacity.probe import TEMPLATE_ID, workload_order
from benchmarks.capacity.report import prefix_id_for_seed
from benchmarks.resilience import analyze, analyze_fleet
from benchmarks.resilience.batch import _preview
from benchmarks.resilience.fleet_report import tag
from benchmarks.resilience.report import DEFAULTS, SCHEMA
from benchmarks.resilience.sweep import maintenance_check, sweep
from tests.test_resilience_fleet import fleet_bundle


def fixture(rate, seed, *, source="inference", fleet=True, replay=False, measured=False):
    count = 16
    layout = gateway_layout(2, "test-pair") if fleet else gateway_layout(1)
    rows = []
    for step, phase in enumerate(("healthy", "without-a", "without-b")):
        unique = str(10**17 + 1000 * rate + 10 * seed + step)
        for i, kind in enumerate(workload_order("mixed", count, seed)):
            start = i * 1000 / rate
            index = i % layout["gateway_count"]
            rows.append(
                dict(
                    **layout,
                    schema_version=1,
                    gateway_index=index,
                    gateway_fingerprint=tag(index),
                    source=source,
                    template_id=TEMPLATE_ID,
                    phase=phase,
                    window=phase,
                    seed=seed,
                    prefix_mode="replay" if replay else "unique",
                    prefix_id=prefix_id_for_seed(seed) if replay else unique,
                    model="chat",
                    config_id="unit-test",
                    pool="all",
                    hardware="fixture",
                    rate=rate,
                    seq=i,
                    profile="mixed",
                    workload=kind,
                    input_size=16 if kind == "short" else 128,
                    planned_count=count,
                    max_inflight=16,
                    max_tokens=8,
                    timeout_s=30,
                    prompt_tokens=33 if kind == "short" else 145,
                    completion_tokens=4,
                    ttft_ms=10,
                    tpot_ms=2,
                    planned_ms=start,
                    sent_ms=start + 1,
                    end_ms=start + 25,
                    outcome="ok",
                    status=200,
                )
            )
    policy = dict(DEFAULTS, min_per_workload=2, min_requests=16, min_attainment=0.7)
    bundle = fleet_bundle(rows, ["a", "b"], policy)
    if not fleet:
        bundle = dict(
            schema=SCHEMA,
            shared_pools=False,
            source=source,
            policy=policy,
            rows=rows,
            stages=[
                {k: v for k, v in s.items() if k not in ("before", "after", "restore")}
                for s in bundle["stages"]
            ],
            pools=["a", "b"],
        )
    if measured:
        for item in [bundle, *bundle["rows"], *bundle["stages"]]:
            item["effective_strategy"] = "load-aware"
    return bundle


def batch_fixture(directory, rates=(8,), seeds=(1,), *, floor=None, source="inference"):
    """Use the collector's real plan and receipts chained in collection order."""
    runs = [fixture(r, s, source=source, measured=True) for r in rates for s in seeds]
    args = SimpleNamespace(
        rates=list(rates),
        seeds=list(seeds),
        source=source,
        min_goodput_fraction=floor,
        requests=16,
        pools=["a", "b"],
        topology_id="test-pair",
        model="chat",
        hardware="fixture",
        config_id="unit-test",
        profile="mixed",
        prefix_mode="unique",
        short_input=16,
        long_input=128,
        max_tokens=8,
        max_inflight=16,
        timeout_s=30,
        settle_s=10,
        fleet_revision="a" * 32,
    )
    plan = _preview(args, runs[0])
    path = Path(directory) / "plan.json"
    path.write_text(json.dumps(plan))
    revision = plan["initial_revision_id"]
    for i, run in enumerate(runs):
        for event in ("before", "after"):
            for gateway in run["stages"][0][event].values():
                gateway.update(fleet_revision=revision, effective_revision=revision)
        for j, stage in enumerate(run["stages"][1:]):
            stage.update(recovery="confirmed", drain_acknowledged=True, shared_drain_cleared=True)
            drained = tag(f"drained-{i}-{j}")
            revision = tag(f"restored-{i}-{j}")
            for event in ("before", "after", "restore"):
                stamp = revision if event == "restore" else drained
                for gateway in stage[event].values():
                    gateway.update(fleet_revision=stamp, effective_revision=stamp)
    return path, runs


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write(self, *runs):
        paths = []
        for i, run in enumerate(runs):
            path = self.directory / f"stage-{i}.json"
            path.write_text(json.dumps(run))
            paths.append(path)
        return paths

    def batch(self, rates=(8,), seeds=(1,), *, floor=None, source="inference"):
        return batch_fixture(self.directory, rates, seeds, floor=floor, source=source)

    def test_plan_cli_inherits_goodput_floor_and_rejects_conflicts(self):
        plan, runs = self.batch(floor=0.9)
        runs[0]["rows"][-1]["end_ms"] = 3500
        path = self.write(*runs)[0]

        def invoke(*options):
            return subprocess.run(
                [
                    "./di",
                    "resilience",
                    "sweep",
                    *options,
                    "--check-rate",
                    "8",
                    "--check-pool",
                    "b",
                    str(path),
                ],
                env={"DI_PYTHON": sys.executable, "PATH": os.environ["PATH"]},
                cwd=Path(__file__).parents[1],
                text=True,
                capture_output=True,
                timeout=15,
            )

        original = invoke("--plan", str(plan))
        self.assertEqual(original.returncode, 1, original.stderr)
        report = json.loads(original.stdout)
        self.assertEqual(report["plan_sha256"], hashlib.sha256(plan.read_bytes()).hexdigest())
        self.assertEqual(report["min_goodput_fraction"], 0.9)
        self.assertEqual(report["maintenance_check"]["status"], "block")
        # A measured performance failure is still a complete, restored collection.
        self.assertEqual(report["final_revision_id"], tag("restored-0-1"))
        self.assertIsNone(report["started_utc_ms"])
        self.assertIsNone(report["finished_utc_ms"])
        independent = invoke("--rates", "8", "--seeds", "1")
        self.assertEqual(independent.returncode, 0, independent.stderr)
        self.assertEqual(json.loads(independent.stdout)["maintenance_check"]["status"], "pass")
        for field in ("final_revision_id", "started_utc_ms", "finished_utc_ms"):
            self.assertNotIn(field, json.loads(independent.stdout))
        conflict = invoke("--plan", str(plan), "--min-goodput-fraction", "0.5")
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("conflicts with --plan", conflict.stderr)
        for key, value in (
            ("scope", "single"),
            ("source", "simulation"),
            ("seeds", [2]),
            ("rates", [12]),
        ):
            with self.subTest(option=key), self.assertRaisesRegex(ValueError, "conflicts"):
                sweep([path], plan=plan, **{key: value})

    def test_plan_verifies_the_original_batch_across_files(self):
        plan, runs = self.batch((8, 12), (2, 1), source="simulation")
        paths = self.write(*runs)
        report = sweep(reversed(paths), plan=plan, rates=[8, 12], seeds=[2, 1])
        self.assertEqual(report["highest_simulated_rate"], 12)
        self.assertEqual(maintenance_check(report, 8)["status"], "unknown")
        self.assertFalse(sweep(paths[:-1], plan=plan)["matrix_complete"])
        for i in (0, 2):
            with self.subTest(disconnected_run=i):
                for event in ("before", "after"):
                    for g in runs[i]["stages"][0][event].values():
                        g.update(
                            fleet_revision=tag("different"), effective_revision=tag("different")
                        )
                paths[i].write_text(json.dumps(runs[i]))
                self.assertEqual(analyze_fleet(runs[i])["status"], "measured")
                report = sweep(paths, plan=plan)
                self.assertFalse(report["matrix_complete"])
                self.assertIsNone(report["highest_simulated_rate"])
                self.assertIsNone(report["final_revision_id"])
                trial = report["levels"][i // 2]["trials"][i % 2]
                self.assertIn("plan_revision_mismatch", trial["issues"])

    def test_plan_binds_last_restore_and_collection_times_in_one_read(self):
        plan, runs = self.batch((8, 12), (2, 1))
        for i, run in enumerate(runs):
            run.update(started_utc_ms=1000 + 7000 * i, finished_utc_ms=8000 + 7000 * i)
        paths = self.write(*runs)
        with patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as read:
            report = sweep(reversed(paths), plan=plan)
        self.assertEqual(read.call_count, len(paths) + 1)
        self.assertTrue(report["matrix_complete"])
        self.assertEqual(report["final_revision_id"], tag("restored-3-1"))
        self.assertNotIn("a" * 32, json.dumps(report))
        self.assertEqual(report["started_utc_ms"], 1000)
        self.assertEqual(report["finished_utc_ms"], 29_000)
        self.assertEqual(report["conditions"]["strategy"]["effective_strategy"], "load-aware")
        self.assertEqual(
            report["conditions"]["local_revisions"],
            {"g0": tag("local-g0"), "g1": tag("local-g1")},
        )
        for incomplete in (paths[:-1], paths[1:], paths + [paths[0]]):
            report = sweep(incomplete, plan=plan)
            self.assertFalse(report["matrix_complete"])
            for field in ("final_revision_id", "started_utc_ms", "finished_utc_ms"):
                self.assertIsNone(report[field])

    def test_plan_times_are_all_or_none_positive_integers_in_collection_order(self):
        plan, runs = self.batch((8, 12))
        first = dict(started_utc_ms=1, finished_utc_ms=7001)
        last = dict(started_utc_ms=7001, finished_utc_ms=14_001)
        valid = [dict(runs[0], **first), dict(runs[1], **last)]
        self.assertTrue(sweep(self.write(*valid), plan=plan)["matrix_complete"])
        for earlier, later in (
            ({}, last),
            (first, {}),
            (first, {"started_utc_ms": 3}),
            ({"finished_utc_ms": 3}, last),
            (dict(first, started_utc_ms=True), last),
            (dict(first, finished_utc_ms=True), last),
            (dict(first, started_utc_ms=0), last),
            (dict(first, finished_utc_ms=7001.0), last),
            (dict(first, started_utc_ms=7002), last),
            (first, dict(last, started_utc_ms=7000)),
            (dict(started_utc_ms=None, finished_utc_ms=None), {}),
        ):
            with self.subTest(first=earlier, last=later):
                paths = self.write(dict(runs[0], **earlier), dict(runs[1], **later))
                report = sweep(paths, plan=plan)
                self.assertEqual(report["status"], "unknown")
                for field in ("final_revision_id", "started_utc_ms", "finished_utc_ms"):
                    self.assertIsNone(report[field])

    def test_wall_time_must_cover_the_windows_tails_and_transitions(self):
        plan, (run,) = self.batch()
        # Three 2-second windows plus two 1.2 ms drains and two 1.5 ms restores.
        run.update(started_utc_ms=1000, finished_utc_ms=7000)
        self.assert_unbound(plan, [run], "impossible_collection_duration")
        run["finished_utc_ms"] = 7005
        self.assertTrue(sweep(self.write(run), plan=plan)["matrix_complete"])
        run["rows"][-1]["end_ms"] = 3000
        self.assert_unbound(plan, [run], "impossible_collection_duration")

    def assert_unbound(self, plan, runs, issue):
        report = sweep(self.write(*runs), plan=plan)
        self.assertIsNone(report["final_revision_id"])
        self.assertEqual(maintenance_check(report, 8)["status"], "unknown")
        self.assertIn(issue, report["levels"][-1]["trials"][0]["issues"])

    def test_plan_requires_the_same_observed_strategy_in_each_run(self):
        plan, runs = self.batch((8, 12))
        last = runs[-1]
        for item in [last, *last["stages"], *last["rows"]]:
            item["effective_strategy"] = "token-aware"
        self.assert_unbound(plan, runs, "different_strategy")
        for run in runs:
            for item in [run, *run["stages"], *run["rows"]]:
                del item["effective_strategy"]
        self.assert_unbound(plan, runs, "missing_effective_strategy")

    def test_plan_binds_each_local_revision_and_rejects_repeated_writes(self):
        plan, runs = self.batch((8, 12))
        stages = runs[-1]["stages"]
        stages[-1]["restore"]["g1"]["local_revision"] = tag("different")
        self.assert_unbound(plan, runs, "inconsistent_gateway_observation")
        for stage in stages:
            for event in ("before", "after", "restore"):
                if event in stage:
                    stage[event]["g1"]["local_revision"] = tag("different")
        self.assert_unbound(plan, runs, "different_local_revisions")

        plan, runs = self.batch((8, 12))
        stale = json.loads(plan.read_text())["initial_revision_id"]
        for gateway in runs[-1]["stages"][-1]["restore"].values():
            gateway.update(fleet_revision=stale, effective_revision=stale)
        self.assert_unbound(plan, runs, "plan_reused_revision")

    def test_plan_requires_receipts_and_independent_checks_reject_explicit_failures(self):
        for key in ("drain_acknowledged", "recovery", "shared_drain_cleared"):
            with self.subTest(missing=key):
                plan, runs = self.batch()
                del runs[-1]["stages"][-1][key]
                self.assert_unbound(plan, runs, "missing_recovery_receipt")
        plan, runs = self.batch()
        runs[-1]["stages"][-1]["recovery"] = "observed_without_receipt"
        self.assert_unbound(plan, runs, "without-b:unconfirmed_recovery")
        separate = sweep(self.write(*runs), rates=[8], seeds=[1])
        self.assertFalse(separate["matrix_complete"])

    def test_consistent_but_wrong_workload_never_passes_a_saved_plan(self):
        plan, runs = self.batch()
        paths = self.write(*runs)
        original = json.loads(plan.read_text())
        self.assertEqual(maintenance_check(sweep(paths, plan=plan), 8)["status"], "pass")
        for key, value in {
            "model": "other",
            "topology_id": "other",
            "hardware": "other",
            "config_id": "other",
            "short_input": 15,
            "long_input": 129,
            "max_tokens": 32,
            "timeout_s": 20,
            "max_inflight": 15,
            "prefix_mode": "replay",
            "policy": dict(original["policy"], min_attainment=0.9),
            "pools": ["a", "c"],
        }.items():
            with self.subTest(field=key):
                doc = {**original, key: value}
                if key == "pools":
                    doc["phase_order"] = ["healthy", "without-a", "without-c"]
                plan.write_text(json.dumps(doc))
                report = sweep(paths, plan=plan)
                self.assertEqual(maintenance_check(report, 8)["status"], "unknown")
                self.assertIsNone(report["highest_verified_rate"])
                trial = report["levels"][0]["trials"][0]
                self.assertIn("plan_mismatch_" + key, trial["issues"])

    def test_plan_is_complete_strict_json_including_an_explicit_nullable_floor(self):
        plan, runs = self.batch()
        paths = self.write(*runs)
        original = json.loads(plan.read_text())
        for field in ("min_goodput_fraction", "policy", "initial_revision_id"):
            copy = original.copy()
            del copy[field]
            plan.write_text(json.dumps(copy))
            with self.subTest(field=field), self.assertRaises(ValueError):
                sweep(paths, plan=plan)
        for raw in (
            '{"seeds": [9],' + json.dumps(original)[1:],
            json.dumps(dict(original, min_goodput_fraction=float("nan"))),
            json.dumps(dict(original, schema="future-version")),
            json.dumps(dict(original, total_trials=2)),
            json.dumps(dict(original, per_phase_by_seed={})),
        ):
            plan.write_text(raw)
            with self.assertRaises(ValueError):
                sweep(paths, plan=plan)
        with self.assertRaises(ValueError):
            sweep(paths, seeds=[1])

    def test_observed_highest_and_one_unlucky_class_at_a_middle_rate(self):
        rates, seeds = [8, 12, 16, 20, 24], [1, 2, 3]
        docs = [fixture(r, s) for r in rates for s in seeds]
        good = sweep(self.write(*docs), rates=rates, seeds=seeds)
        self.assertEqual(good["highest_verified_rate"], 24, good["issues"])
        self.assertEqual(good["conditions"]["strategy"]["evidence"], "config_id_only")
        self.assertIsNone(good["first_stop"])
        # One long class on a single gateway misses a threshold. All other
        # levels pass, even the ones above this point.
        row = next(
            r
            for r in docs[7]["rows"]
            if r["phase"] == "without-b" and r["workload"] == "long" and r["gateway_index"] == 0
        )
        row.update(outcome="rejected", status=429, prompt_tokens=None, completion_tokens=None)
        report = sweep(reversed(self.write(*docs)), rates=rates, seeds=seeds)
        self.assertTrue(report["matrix_complete"])
        self.assertEqual(report["highest_verified_rate"], 12)
        self.assertEqual(report["first_stop"], 16)
        level = report["levels"][2]
        self.assertEqual(level["planned"], 144)
        self.assertEqual(level["met"], 143)
        self.assertEqual(level["failed_phases"], ["without-b"])
        self.assertEqual(level["worst"]["attainment_without"], "b")
        self.assertEqual(
            level["trials"][1]["phases"]["without-b"]["failed"], ["g0/long/attainment"]
        )
        self.assertEqual(report["levels"][-1]["status"], "pass")
        a, b = report["by_pool"]["a"], report["by_pool"]["b"]
        self.assertEqual(a["highest_verified_rate"], 24)
        self.assertEqual(b["highest_verified_rate"], 12)
        self.assertEqual(b["first_stop"], 16)
        self.assertEqual(
            b["first_failures"],
            [dict(phase="without-b", seed=2, failed=["g0/long/attainment"])],
        )
        self.assertEqual(maintenance_check(report, 16)["blocked_pools"], ["b"])
        self.assertEqual(maintenance_check(report, 16, "a")["status"], "pass")
        self.assertEqual(maintenance_check(report, 24, "b")["status"], "block")
        self.assertEqual(maintenance_check(report, 13)["reason"], "untested_rate")
        self.assertEqual(maintenance_check(report, 8, "c")["reason"], "untested_pool")

    def test_tail_time_floor_is_an_additional_constraint(self):
        run = fixture(8, 1)
        run["rows"][-1]["end_ms"] = 3500
        paths = self.write(run)
        base = sweep(paths, rates=[8], seeds=[1])
        strict = sweep(paths, rates=[8], seeds=[1], min_goodput_fraction=0.9)
        self.assertEqual(base["highest_verified_rate"], 8)
        self.assertTrue(strict["matrix_complete"])
        self.assertIsNone(strict["highest_verified_rate"])
        self.assertEqual(maintenance_check(strict, 8)["blocked_pools"], ["b"])
        self.assertIsNone(strict["by_pool"]["b"]["highest_verified_rate"])
        self.assertIn(
            "all/goodput", strict["levels"][0]["trials"][0]["phases"]["without-b"]["failed"]
        )

    def test_ambiguous_input_never_yields_a_release_rate(self):
        paths = self.write(*(fixture(r, s) for r in (8, 12, 16) for s in (1, 2)))
        for files in (
            paths[:2] + paths[3:],
            paths + [paths[-1]],
            paths + [self.directory / "missing.json"],
        ):
            with self.subTest(length=len(files)):
                result = sweep(files, rates=[8, 12, 16], seeds=[1, 2])
                self.assertFalse(result["matrix_complete"])
                self.assertIsNone(result["highest_verified_rate"])
                self.assertEqual(result["by_pool"], {})
                self.assertEqual(maintenance_check(result, 8, "a")["status"], "unknown")
        result = sweep(paths[:2] + paths[3:], rates=[8, 12, 16], seeds=[1, 2])
        self.assertEqual(result["contiguous_passed_rates"], [8])
        self.assertEqual(result["first_stop"], 12)
        self.assertEqual(result["levels"][1]["planned"], 96)
        self.assertEqual(result["levels"][1]["observed"], 48)
        self.assertEqual(sweep(paths, rates=[8, 12], seeds=[1, 2])["status"], "unknown")

    def test_mismatches_are_not_performance_regressions(self):
        for case, mutate in {
            "mixed_source": lambda b: b.update(source="simulation"),
            "row_source": lambda b: b["rows"][0].update(source="simulation"),
            "policy": lambda b: b["policy"].update(ttft_ms=800),
            "partial_telemetry": lambda b: b["rows"][0].update(tpot_ms=None),
            "revision": lambda b: b["stages"][1]["after"]["g0"].update(local_revision=tag("new")),
            "new_process": lambda b: b["rows"][0].update(gateway_fingerprint=tag(29)),
            "strategy": lambda b: b.update(effective_strategy="baseline"),
            "template": lambda b: [r.update(template_id="other") for r in b["rows"]],
            "config": lambda b: [r.update(config_id="another") for r in b["rows"]],
            "shape": lambda b: [
                r.update(input_size=129) for r in b["rows"] if r["workload"] == "long"
            ],
            "output": lambda b: b["rows"][1].update(completion_tokens=3),
            "prompt": lambda b: b["rows"][1].update(
                prompt_tokens=b["rows"][1]["prompt_tokens"] + 3
            ),
            "different_seed_order": lambda b: [r.update(seed=2) for r in b["rows"]],
            "missing_restoration": lambda b: b["stages"][1].pop("restore"),
            "reused_prefix": lambda b: [
                r.update(prefix_id=str(10**17 + 8010)) for r in b["rows"][:16]
            ],
        }.items():
            run = fixture(12, 1)
            mutate(run)
            with self.subTest(case=case):
                result = sweep(self.write(fixture(8, 1), run), rates=[8, 12], seeds=[1])
                self.assertEqual(result["status"], "unknown", case)
                self.assertIsNone(result["highest_verified_rate"])

    def test_declared_and_observed_strategy_cannot_mix(self):
        kwargs = dict(rates=[8, 12], seeds=[1])
        before = fixture(8, 1, measured=True)
        latter = fixture(12, 1, measured=True)
        self.assertEqual(sweep(self.write(before, latter), **kwargs)["highest_verified_rate"], 12)
        self.assertEqual(sweep(self.write(before, fixture(12, 1)), **kwargs)["status"], "unknown")
        latter["rows"][-1]["effective_strategy"] = "token-aware"
        self.assertEqual(sweep(self.write(before, latter), **kwargs)["status"], "unknown")

    def test_individual_exercise_and_matrix_reject_the_same_inconsistent_evidence(self):
        for fleet, scope, run in ((False, "single", analyze), (True, "fleet", analyze_fleet)):
            for issue, mutate in (
                (
                    "inconsistent_effective_strategy",
                    lambda b: b["stages"][1].update(effective_strategy="baseline"),
                ),
                (
                    "inconsistent_effective_strategy",
                    lambda b: b["rows"][-1].pop("effective_strategy"),
                ),
                (
                    "inconsistent_token_counts",
                    lambda b: b["rows"][-1].update(completion_tokens=3),
                ),
                (
                    "inconsistent_token_counts",
                    lambda b: b["rows"][0].update(
                        prompt_tokens=b["rows"][0]["prompt_tokens"] + 3
                    ),
                ),
                (
                    "collapsed_mixed_inputs",
                    lambda b: [r.update(prompt_tokens=33) for r in b["rows"]],
                ),
                (
                    "different_gateway_receipts",
                    lambda b: [
                        r.update(gateway_fingerprint=tag("new"))
                        for r in b["rows"]
                        if r["phase"] == "without-a" and r["gateway_index"] == 0
                    ],
                ),
            ):
                with self.subTest(scope=scope, issue=issue):
                    bundle = fixture(8, 1, fleet=fleet, measured=True)
                    mutate(bundle)
                    result = run(bundle)
                    self.assertEqual(result["inference_gate"], "unknown")
                    self.assertIn(issue, " ".join(result["issues"]))
                    matrix = sweep(self.write(bundle), rates=[8], seeds=[1], scope=scope)
                    self.assertIsNone(matrix["highest_verified_rate"])
                    self.assertFalse(matrix["matrix_complete"])

    def test_replay_requires_exact_token_lengths(self):
        for replay in (True, False):
            run = fixture(8, 1, replay=replay)
            run["rows"][0]["prompt_tokens"] += 1
            report = sweep(self.write(run), rates=[8], seeds=[1])
            self.assertEqual(report["matrix_complete"], not replay)

    def test_healthy_is_mandatory_for_every_pool_even_when_only_one_is_selected(self):
        for scope in ("single", "fleet"):
            run = fixture(8, 1, fleet=scope == "fleet")
            for row in run["rows"]:
                if row["phase"] == "healthy":
                    row["ttft_ms"] = 1400
                    row["end_ms"] += 1500
            data = sweep(self.write(run), rates=[8], seeds=[1], scope=scope)
            self.assertEqual(maintenance_check(data, 8)["blocked_pools"], ["a", "b"])
            for p in ("a", "b"):
                self.assertEqual(data["by_pool"][p]["first_failures"][0]["phase"], "healthy")
                self.assertEqual(maintenance_check(data, 8, p)["status"], "block")

    def test_selected_pool_table_separates_general_and_target_verdicts(self):
        # The lower rate misses one gateway's long class only when withdrawing a.
        low, high = fixture(8, 1), fixture(12, 1)
        row = next(
            r
            for r in low["rows"]
            if r["phase"] == "without-a" and r["workload"] == "long" and r["gateway_index"] == 0
        )
        row.update(status=429, outcome="rejected", prompt_tokens=None, completion_tokens=None)
        paths = self.write(low, high)

        def invoke(pool, rate, floor=None):
            out = self.directory / f"result-{pool}-{rate}.json"
            expected = sweep(paths, rates=[8, 12], seeds=[1], min_goodput_fraction=floor)
            expected["maintenance_check"] = maintenance_check(expected, rate, pool)
            command = [
                "./di",
                "resilience",
                "sweep",
                "--scope",
                "fleet",
                "--source",
                "inference",
                "--rates",
                "8,12",
                "--seeds",
                "1",
                "--output",
                out,
                "--check-rate",
                str(rate),
                "--check-pool",
                pool,
            ]
            if floor is not None:
                command.extend(["--min-goodput-fraction", str(floor)])
            result = subprocess.run(
                [*command, *paths],
                cwd=Path(__file__).parents[1],
                env={"DI_PYTHON": sys.executable, "PATH": os.environ["PATH"]},
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, int(pool == "a"), result.stderr)
            self.assertEqual(json.loads(out.read_text()), expected)
            return result.stdout

        selected = invoke("b", 8)
        self.assertIn("Any one pool at 8/s offered | block | blocked pools a", selected)
        self.assertIn("Selected pool b | each group >= 70.0% | no goodput floor", selected)
        self.assertIn("healthy | met 16/16 | rejected 0 | worst trial goodput 8.00/s", selected)
        self.assertIn("without-b | met 16/16 | rejected 0 | worst trial goodput 8.00/s", selected)
        self.assertIn("Maintenance of b at 8/s: pass", selected)
        failed = invoke("a", 8)
        self.assertIn("without-a | met 15/16 | rejected 1 | worst trial goodput 7.50/s", failed)
        self.assertIn("Maintenance of a at 8/s: block", failed)
        later = invoke("a", 12, 0.5)
        self.assertIn("goodput floor 50.0%", later)
        self.assertIn("without-a | met 16/16", later)
        self.assertIn("first stop 8/s | seed 1 | without-a | g0/long/attainment", later)
        self.assertIn("Maintenance of a at 12/s: block", later)

    def test_read_only_entry_point_and_single_gateway_scope(self):
        runs = self.write(fixture(8, 1, source="simulation", fleet=False))
        out = self.directory / "output.json"
        args = [
            "./di",
            "resilience",
            "sweep",
            "--rates",
            "8",
            "--seeds",
            "1",
            "--scope",
            "single",
            "--source",
            "simulation",
            "--output",
            str(out),
            str(runs[0]),
        ]

        def invoke(argv):
            return subprocess.run(
                argv,
                env={"DI_PYTHON": sys.executable, "PATH": os.environ["PATH"]},
                cwd=Path(__file__).parents[1],
                text=True,
                capture_output=True,
                timeout=15,
            )

        first = invoke(args)
        self.assertEqual(first.returncode, 0, first.stderr or first.stdout[:500])
        self.assertIn("Highest simulated rate in consecutive tested levels: 8/s", first.stdout)
        self.assertIn("48/48", first.stdout)
        self.assertNotIn("verified", first.stdout)
        summary = json.loads(out.read_text())
        self.assertEqual(summary, json.loads(invoke(args[:-3] + [args[-1]]).stdout))
        self.assertIsNone(summary["highest_verified_rate"])
        self.assertEqual(summary["highest_simulated_rate"], 8)
        self.assertIsNone(summary["by_pool"]["b"]["highest_verified_rate"])
        self.assertEqual(summary["by_pool"]["b"]["highest_simulated_rate"], 8)
        plan = args[:-3] + ["--check-rate", "8", "--check-pool", "a", args[-1]]
        simulated = invoke(plan)
        self.assertEqual(simulated.returncode, 1)
        self.assertEqual(
            json.loads(simulated.stdout)["maintenance_check"]["reason"], "simulation"
        )
        self.assertEqual(invoke(args[:-3] + ["--check-pool", "b", args[-1]]).returncode, 2)
        self.assertEqual(invoke(args).returncode, 2)
        wrong_scope = invoke(args[:7] + ["--source", "simulation", str(runs[0])])
        self.assertEqual(wrong_scope.returncode, 1)
        trial = json.loads(wrong_scope.stdout)["levels"][0]["trials"][0]
        self.assertIn("scope_mismatch", trial["issues"])
        self.write(fixture(8, 1, source="inference", fleet=False))
        plan[plan.index("simulation")] = "inference"
        self.assertEqual(invoke(plan).returncode, 0)
        plan[plan.index("--check-rate") + 1] = "7"
        self.assertEqual(invoke(plan).returncode, 1)

    def test_invalid_plan_and_duplicate_json_fields(self):
        for rates, seeds in (([12, 8], [1]), ([8, 8], [1]), ([8], [1, 1]), ([float("nan")], [1])):
            with self.assertRaises(ValueError):
                sweep([], rates=rates, seeds=seeds)
        path = self.write(fixture(8, 1))[0]
        path.write_text('{"source": "simulation",' + path.read_text()[1:])
        report = sweep([path], rates=[8], seeds=[1])
        self.assertEqual(report["issues"][0]["reason"], "duplicate_json_key")
