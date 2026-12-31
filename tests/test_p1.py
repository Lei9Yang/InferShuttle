"""Offline contracts for P1. No network, GPU, service process or model required."""

import json
import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

from benchmarks.p1 import (
    accuracy,
    audit,
    control_results,
    controls,
    crossover,
    fetch,
    gsm,
    joint,
    load,
    plan,
    profiles,
    recheck,
    report,
    serving,
    stats,
    streaming,
)
from benchmarks.p1.control import require_name


class Designs(unittest.TestCase):
    def test_cyclic_permutations_balance_inputs_and_positions(self):
        cases = ["generation", "document", "mixed"]
        for rnd in crossover.ROUNDS:
            all_runs = [list(joint.matrix(order, rnd, cases)) for order in crossover.ORDERS]
            for case in cases:
                positions = {s: [] for s in load.STRATEGIES}
                prefixes = {s: [] for s in load.STRATEGIES}
                for design in all_runs:
                    batch = [(s, base) for s, base, c in design if c == case]
                    for i, (s, base) in enumerate(batch):
                        positions[s].append(i)
                        prefixes[s].append(base)
                for s in load.STRATEGIES:
                    self.assertEqual(set(positions[s]), {0, 1, 2})
                    self.assertEqual(len(set(prefixes[s])), 3)
                    self.assertCountEqual(prefixes[s], prefixes["baseline"])

    def test_crossover_requires_all_rotations_and_identical_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            last = None
            for rnd, rotation in product(crossover.ROUNDS, range(3)):
                home = root if not rotation else root / "crossover"
                out = home / "gateway" / f"run-{rnd}-{rotation}"
                out.mkdir(parents=True)
                cfg = dict(
                    pair="ref",
                    arrival="open",
                    round=rnd,
                    strategies=crossover.ORDERS[rotation],
                    count=96,
                    cases=[],
                    opts={"foo": 1},
                )
                last = out / "config.json"
                last.write_text(json.dumps(cfg))
                if (rnd, rotation) == (6, 2):
                    with self.assertRaisesRegex(ValueError, "missing crossover"):
                        crossover.deployment_grid(root, [])
                (out / "complete.json").write_text('{"verified":true}')
            grid = crossover.deployment_grid(root, [])
            self.assertEqual(len(grid), 9)
            last.write_text(json.dumps({**cfg, "opts": {"foo": 2}}))
            with self.assertRaisesRegex(ValueError, "gateway settings changed"):
                crossover.deployment_grid(root, [])

    def test_shortened_generation_does_not_renumber_the_inputs(self):
        plan = [
            dict(profile="generation", rate=2.71),
            dict(profile="document", rate=2.35),
            dict(profile="mixed", rate=4.23),
        ]
        with self.assertRaisesRegex(ValueError, "index 0"):
            recheck.point(plan[::-1])
        for rnd in (4, 5, 6):
            baseline = [x for x in joint.matrix(load.STRATEGIES, rnd, plan) if x[2] == plan[0]]
            self.assertEqual(
                baseline, list(joint.matrix(load.STRATEGIES, rnd, recheck.point(plan)))
            )

    def test_standalone_control_client_uses_declared_overrides(self):
        rates = {k: [1, 2, 3] for k in load.PROFILES}
        before = dict(load.SHAPES)
        points = []

        def fake_point(d, port, model, profile, rnd, base, overhead, n, clients, rate):
            points.append((profile, base, rate, n, clients, load.workloads(profile, n, rnd)))
            return {"seconds": 1, "successful": n}, []

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text("{}")
            with (
                patch.object(load, "run_point", side_effect=fake_point),
                patch.object(load, "calibrate", return_value=57),
                patch("benchmarks.p1.controls.time.sleep"),
                patch("builtins.print"),
            ):
                controls.driver(root, 2, rates)
        self.assertEqual(before, load.SHAPES)
        self.assertEqual(len(points), 10)
        self.assertEqual(sum(x[3] for x in points), 288)
        seen = set()
        for k, base, rate, n, c, work in points:
            ids = set(range(base, base + n))
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)
            self.assertEqual(work, controls.expected_shapes(k, n, 2, rate))
            if rate is None:
                self.assertEqual((c, n), (1, 12))
                self.assertEqual(set(t for _, t in work), {128})
            else:
                self.assertEqual(work.count((128, 384)), 5 if k == "mixed" else 40)
                self.assertNotIn((128, 1024), work)
                self.assertIsNone(c)

    def test_control_rejects_mismatched_replay(self):
        h = {"overhead": 57, "seconds": 1, "count": 1}
        x = fake_request(seq=42, position=0, limit=1024)
        y = {**x, "limit": 384}
        result = stats.reduce_requests(h, [y])
        paired = control_results.compare((h, [x]), h, [y], result)
        self.assertEqual(paired["changed_caps"], 1)
        for k in ("limit", "seq", "prompt", "planned_us", "position"):
            with self.assertRaises(ValueError):
                control_results.compare((h, [x]), h, [{**y, k: y[k] + 1}], result)

    def test_design_rejects_replaced_blocks_and_drift(self):
        from benchmarks.p1.node import MODES

        rates = {k: [1, 2, 3] for k in load.PROFILES}
        cases = [{"profile": "chat", "rate": 3}, {"profile": "mixed", "rate": 2}]
        tables = {
            "deployments": [{} for _ in range(51)],
            "joint-runs": [
                dict(pair=a, strategy=b, round=c, case=d, n=96)
                for a, b, c, d in product(joint.PAIRS, load.STRATEGIES, (1, 2, 3), ("C4", "C16"))
            ],
            "confirm-runs": [
                dict(pair=a, strategy=b, round=c, case=d["profile"], rate=d["rate"], n=96)
                for a, b, c, d in product(
                    ("ref", "both", "fi-fused"), load.STRATEGIES, (4, 5, 6), cases
                )
            ],
            "boundary-runs": [
                dict(
                    arm=a, profile=b, round=c, level=d, rate=rates[b][load.LEVELS.index(d)], n=40
                )
                for a, b, c, d in product(MODES, load.PROFILES, (1, 2, 3), load.LEVELS)
            ],
            "calibration": [dict(arm="dp2", profile=k, round=1, n=48) for k in rates],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plan.json").write_text(json.dumps(rates))
            (root / "confirmation.json").write_text(json.dumps(cases))
            report.validate_design(tables, root)
            for key in ("joint-runs", "confirm-runs", "boundary-runs", "calibration"):
                data = tables[key]
                bad = [data[1], *data[1:]]
                with self.assertRaisesRegex(ValueError, "matrix mismatch"):
                    report.validate_design({**tables, key: bad}, root)
            tables["boundary-runs"][0]["rate"] += 0.01
            with self.assertRaisesRegex(ValueError, "changed rate"):
                report.validate_design(tables, root)

    def test_input_mix_and_new_holdout(self):
        a = load.workloads("gateway", 96, 1)
        self.assertEqual(Counter(a), {(128, 64): 72, (1024, 256): 24})
        self.assertEqual(a, load.workloads("gateway", 96, 1))
        mix = load.workloads("mixed", 40, 2)
        self.assertEqual(Counter(mix)[(128, 128)], 20)
        self.assertNotEqual(mix, load.workloads("mixed", 40, 4))
        with self.assertRaises(ValueError):
            load.workloads("mixed", 41, 1)

    def test_open_arrivals_share_burst_pattern(self):
        fast = load.relative_arrivals(40, 12, 917)
        slow = load.relative_arrivals(40, 6, 917)
        self.assertEqual((fast[0], fast[-1]), (0, 3250000))
        self.assertEqual(fast, sorted(fast))
        self.assertLessEqual(max(abs(a * 2 - b) for a, b in zip(fast, slow, strict=True)), 1)
        self.assertNotEqual(fast, load.relative_arrivals(40, 12, 918))
        for n, rate in [(0, 1), (2, 0), (1, 1)]:
            with self.assertRaises(ValueError):
                load.relative_arrivals(n, rate, 0)

    def test_matrix_excludes_prefix_reuse(self):
        bases = set()
        for rnd in range(1, 7):
            design = list(joint.matrix(load.STRATEGIES, rnd, ["a", "b", "c"]))
            self.assertEqual(len(design), 9)
            for _, base, _ in design:
                ids = set(range(base, base + 96))
                self.assertFalse(ids & bases)
                bases.update(ids)
        self.assertEqual(len(bases), 6 * 9 * 96)

    def test_no_private_paths_or_injection_in_export_names(self):
        for x in ["../a", "foo;bar", "a/b", "a b", "*", ".", "a" * 81]:
            with self.assertRaises(ValueError):
                require_name(x)
        self.assertEqual(fetch.files("tp", "boundary", ["b"]), {})
        self.assertEqual(len(fetch.files("decode", "boundary", ["b"])), 8)
        for role in ("tp", "decode", "prefill"):
            for key in fetch.files(role, "profiles", []):
                self.assertTrue(key.endswith((".json", ".jsonl")))
                self.assertNotIn("..", key)

    def test_frozen_selection(self):
        rows = []
        for i, k in enumerate(load.PROFILES):
            for mode in ("dp2", "fused"):
                for rate in (1, 2, 3):
                    for rnd in (1, 2, 3):
                        d = sample()
                        d.update(profile=k, round=rnd, rate=rate, arm=mode)
                        # The first and second profiles have the biggest
                        # positive and negative gaps at the middle load.
                        d["attain_pct"] = 50 + (
                            [20, -10, 0, 0, 0, 1][i] if mode == "fused" and rate == 2 else 0
                        )
                        rows.append(d)
        target = [{"profile": k, "rate": 2} for k in ("chat", "generation", "mixed")]
        self.assertEqual(plan.pick(rows), target)
        with self.assertRaises(ValueError):
            plan.pick(rows[1:])


def fake_request(**kwargs):
    x = dict(
        ok=True,
        output_tokens=3,
        input_tokens=128,
        prompt=128,
        limit=3,
        ttft_ms=100,
        tpot_ms=10,
        latency_ms=122,
        offset_us=0,
        planned_us=0,
        content_events_us=[100000, 110000, 120000],
        second_event_gap_ms=10,
        deployment="local",
        response_hash="0" * 16,
    )
    return {**x, **kwargs}


def sample():
    return stats.reduce_requests({"seconds": 2, "count": 1}, [fake_request()])


class Reduction(unittest.TestCase):
    def test_fallback_uses_publication_time_and_sample_age(self):
        header = dict(mono=100.0, seconds=10, base=789)
        probes = [
            dict(time=101.2, deployment="cluster-pd", sample={"at": 100.0}),
            dict(time=102.9, deployment="cluster-a", sample={"at": 102.0}),
        ]
        trace = [dict(at=t, chosen=None) for t in (99.0, 102.0, 102.8, 102.95, 113.0)]
        row = crossover.audit_window({"no_choice": 3}, header, probes, trace, 2.0)
        self.assertEqual(row["fallback_with_recent_publication"], 2)
        self.assertEqual(row["fallback_without_recent_publication"], 1)
        self.assertAlmostEqual(row["max_sample_to_publish_ms"], 1200)
        self.assertAlmostEqual(row["fallback_recent_pub_max_ms"], 800)
        with self.assertRaisesRegex(ValueError, "coverage"):
            crossover.audit_window({"no_choice": 2}, header, probes, trace, 2.0)

    def test_exclusions_remove_matching_triplets(self):
        points = []
        for rnd, idx, policy in product((4, 5), (0, 1), load.STRATEGIES):
            points.append(
                dict(
                    round=rnd,
                    base=rnd * 100 + idx,
                    strategy=policy,
                    case="mixed",
                    seconds=10,
                    n=96,
                    slo=50 + idx,
                )
            )
        decisions = [
            dict(
                base=400, round=4, scrape_errors=1, decisions=96, complete_scores=96, no_choice=0
            )
        ]
        out = crossover.sensitivity(points, decisions)
        for rule, n in (
            ("all", 384),
            ("exclude_matched_prefix", 288),
            ("exclude_affected_round", 192),
        ):
            kept = [r for r in out if r["rule"] == rule]
            self.assertEqual([r["n"] for r in kept], [n] * 3)
        with self.assertRaisesRegex(ValueError, "partial matched group"):
            crossover.sensitivity(points[1:], decisions)

    def test_crossover_rejects_arrival_drift_and_accounts_for_request_pairs(self):
        x = dict(
            seq=91,
            prompt=128,
            position=0,
            planned_us=1200,
            limit=1024,
            output_tokens=397,
            response_hash="a",
            ok=True,
            ttft_ms=505,
            tpot_ms=4,
            deployment="cluster-pd",
        )
        y = {
            **x,
            "ttft_ms": 120,
            "output_tokens": 1024,
            "response_hash": "b",
            "deployment": "cluster-a",
        }
        p = crossover.pair_requests([x], [y])
        for k in (
            "changed_digest",
            "changed_route",
            "changed_length",
            "gained_slo",
            "paired_success",
        ):
            self.assertEqual(p[k], 1)
        self.assertEqual(p["lost_slo"], 0)
        lost = crossover.pair_requests([y], [{**x, "ok": False}])
        self.assertEqual((lost["paired_success"], lost["lost_slo"]), (0, 1))
        for k in ("seq", "prompt", "limit", "position", "planned_us"):
            with self.assertRaisesRegex(ValueError, "different crossover requests"):
                crossover.pair_requests([x], [{**y, k: y[k] + 1}])

    def test_crossover_pools_wall_time_and_event_tails(self):
        tags = dict(round=4, case="generation", strategy="baseline", rate=2.71, pair="ref")
        row = dict(
            input_tokens=128,
            prompt=128,
            limit=1024,
            output_tokens=397,
            ok=True,
            ttft_ms=200,
            tpot_ms=4,
            content_events_us=[200000, 201000],
            second_event_gap_ms=1,
            latency_ms=1730,
            planned_us=0,
            offset_us=0,
            deployment="cluster-a",
        )
        windows = []
        for i in range(3):
            h = dict(seconds=20 * (i + 1), overhead=31)
            b = [dict(**row, seq=1000 * i + j) for j in range(96)]
            if i == 2:
                for r in b:
                    r["ttft_ms"] = 600
            windows.append((dict(**tags, rotation=i, position=2 - i, run=f"rep-{i}"), h, b))
        pooled = crossover.pool(windows[::-1])
        self.assertEqual((pooled["n"], pooled["seconds"], pooled["ttft_p95_ms"]), (288, 120, 600))
        self.assertEqual(pooled["goodput"], 192 / 120)
        windows[1][0]["position"] = 2
        with self.assertRaisesRegex(ValueError, "rotation balance"):
            crossover.pool(windows)
        windows[1][0]["position"] = 1
        windows[1][2][0]["seq"] = 0
        with self.assertRaisesRegex(ValueError, "prefix balance"):
            crossover.pool(windows)

    def test_gateway_pairing_counts_route_changes_but_requires_same_plan(self):
        points = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, pair in enumerate(("ref", "fi-fused", "both")):
                path = root / "gateway" / pair / "baseline"
                path.mkdir(parents=True)
                header = dict(count=1, base=11, successful=1, profile="mixed", rate=3)
                r = fake_request(seq=11, deployment="cluster-pd" if i else "cluster-a")
                (path / "blocks.jsonl").write_text(json.dumps(header) + "\n")
                (path / "requests.jsonl").write_text(json.dumps(r) + "\n")
                points.append(
                    dict(strategy="baseline", round=4, case="mixed", rate=3, run=pair, pair=pair)
                )
            matched = serving.gateway_output_pairs(root, points, True)
            self.assertEqual(len(matched), 3)
            self.assertEqual([m["changed_route"] for m in matched], [1, 1, 0])
            self.assertTrue(all(m["length_matched_block"] for m in matched))
            (path / "requests.jsonl").write_text(json.dumps({**r, "planned_us": 2}) + "\n")
            with self.assertRaisesRegex(ValueError, "unaligned gateway replay"):
                serving.gateway_output_pairs(root, points, True)

    def test_overlap_clips_and_subtracts_nonstream_time(self):
        x = fake_request(
            seq=99, position=0, offset_us=10000, content_events_us=[40000, 60000, 180000, 192000]
        )
        rows = [x] + [
            dict(ok=False, offset_us=t) for t in (30000, 48000, 50000, 61000, 200000, 300000)
        ]
        r = list(streaming.align(rows))[0]
        self.assertEqual((r["prior_other_arrival_us"], r["after_arrival_ms"]), (61000, 9))
        self.assertTrue(r["within25"])
        self.assertEqual((r["max_gap_ms"], r["stalls_over100"]), (120, 1))
        self.assertEqual(r["coverage_us"], 36000 + 2000)
        self.assertEqual(r["stream_us"], 152000)
        self.assertIsNone(list(streaming.align([x]))[0]["after_arrival_ms"])

    def test_pause_curve_counts_ineligible_and_failed_requests(self):
        rows = [
            dict(
                arm="dp2",
                case="document",
                level=0.45,
                rate=3,
                round=i,
                limits=[500, 15, 481, 7, 900, 5],
                gaps=[100, 200, 10],
                n=4,
            )
            for i in (3, 1, 2)
        ]
        table = {r["max_pause_ms"]: r["median_pct"] for r in report.pause_curves(rows)}
        self.assertEqual([table[k] for k in (95, 100, 200, None)], [0, 25, 50, 50])
        with self.assertRaisesRegex(ValueError, "incomplete pause group"):
            report.pause_curves(rows[:-1])

    def test_early_stop_and_exact_slo(self):
        rows = [
            fake_request(ttft_ms=500, tpot_ms=15, limit=1024, finish="stop"),
            fake_request(ttft_ms=500.01, limit=32, finish="length"),
            fake_request(tpot_ms=15.01),
        ]
        d = stats.reduce_requests({"seconds": 1.5, "count": len(rows)}, rows)
        self.assertEqual((d["short_outputs"], d["natural_short"]), (2, 1))
        self.assertEqual((d["generated_tokens"], d["limit_tokens"]), (9, 1059))
        self.assertEqual((d["out_tok_s"], d["slo"]), (6, 1))
        self.assertAlmostEqual(d["goodput"], 2 / 3)
        self.assertEqual((d["goodput_strict"], d["goodput_loose"]), (0, 2))

    def test_aggregate_pairs_within_the_same_deployment(self):
        data = []
        for strategy, tp in [("baseline", [20, 40, 120]), ("token-aware", [22, 80, 90])]:
            for rnd, rate in enumerate(tp, 1):
                row = sample()
                row.update(
                    pair="ref",
                    strategy=strategy,
                    case="C16",
                    round=rnd,
                    out_tok_s=rate,
                    routed_pd=int(rnd != 3),
                    goodput=0 if rnd == 2 else 1,
                    slo=int(rnd != 2),
                )
                data.append(row)
        r = next(x for x in serving.policy_rollup(data[::-1]) if x["strategy"] == "token-aware")
        self.assertEqual((r["out_tok_s"], r["out_tok_s_improved_in"]), (80, 2))
        self.assertAlmostEqual(r["out_tok_s_delta_pct"], 10)
        self.assertIsNone(r["goodput_delta_pct"])
        self.assertAlmostEqual(r["route_pd_pct"], 200 / 3)
        self.assertAlmostEqual(r["attain_pct"], 200 / 3)

    def test_paired_outputs_check_planned_arrival_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = []
            for name in ("dp2", "int8"):
                path = root / "services/decode" / name
                path.mkdir(parents=True)
                header = dict(base=22, count=1, successful=1, rate=2, profile="chat")
                row = fake_request(
                    seq=22, output_tokens=3 if name == "dp2" else 2, response_hash=name
                )
                (path / "blocks.jsonl").write_text(json.dumps(header) + "\n")
                (path / "requests.jsonl").write_text(json.dumps(row) + "\n")
                source.append(
                    dict(run=name, arm=name, profile="chat", rate=2, level=0.85, round=1)
                )
            data = serving.output_pairs(root, source)
            self.assertEqual([r["changed_digest"] for r in data], [0, 1])
            self.assertEqual([r["length_matched_block"] for r in data], [True, False])
            self.assertEqual([r["digest_matched_block"] for r in data], [True, False])
            rev = serving.output_pairs(root, source, [("dp2", "int8")])
            self.assertEqual(
                (rev[0]["reference"], rev[0]["tokens_reference"], rev[0]["tokens_served"]),
                ("int8", 2, 3),
            )
            self.assertEqual((data[1]["changed_length"], data[1]["shorter_than_limit"]), (1, 1))
            for key in ("planned_us", "prompt"):
                (path / "requests.jsonl").write_text(
                    json.dumps({**row, key: row[key] + 1}) + "\n"
                )
                with self.assertRaisesRegex(ValueError, "nonidentical replay"):
                    serving.output_pairs(root, source)

    def test_mcnemar_and_bootstrap(self):
        self.assertEqual(
            stats.paired([1] * 5, [0] * 5), {"win": 5, "loss": 0, "mcnemar_p": 0.0625}
        )
        self.assertEqual(stats.paired([0, 1], [0, 1])["mcnemar_p"], 1)
        self.assertEqual(stats.interval([3] * 4, sum, n=30), (12, 12))
        self.assertEqual(stats.quantile([4, 2], 0.75), 3.5)

    def test_union_intersection_without_double_count(self):
        r = dict(
            activity_ns=[[10, 20, 1, "kernel"], [17, 30, 2, "kernel"], [0, 3, 1, "memcpy"]],
            read_ns=[[11, 15, 1], [12, 23, 2], [35, 40, 3]],
            span_ns=40,
        )
        self.assertEqual(profiles.union_ns(r["read_ns"]), 17)
        self.assertAlmostEqual(profiles.overlap(r)["common_us"], 0.012)
        self.assertEqual(profiles.overlap(r)["overlap_pct"], 60)

    def test_parser_keeps_sign_and_marker_priority(self):
        self.assertEqual(gsm.extract("#### -1,200.00 additional 5"), ("-1200", "marker"))
        self.assertEqual(gsm.extract("profit 5.20"), ("5.2", "last"))
        self.assertEqual(gsm.extract("blank"), (None, "none"))

    def test_failure_in_denominator_and_lag(self):
        rows = [
            fake_request(offset_us=405000),
            fake_request(tpot_ms=16),
            dict(ok=False, offset_us=30, planned_us=5),
        ]
        d = stats.reduce_requests({"seconds": 2, "count": 3}, rows)
        self.assertEqual((d["n"], d["ok"], d["failed"]), (3, 2, 1))
        self.assertEqual((d["out_tok_s"], d["goodput"], d["planned_slo"]), (3, 0.5, 0))
        self.assertAlmostEqual(d["attain_pct"], 100 / 3)

    def test_biggest_pause_and_joint_misses(self):
        # A single 101 ms pause can coexist with a mean below 15 ms per token.
        ra = fake_request(
            output_tokens=11,
            limit=11,
            content_events_us=[100000, 201000] + [201000 + k * 2000 for k in range(1, 10)],
            tpot_ms=11.9,
            second_event_gap_ms=101,
        )
        rb = fake_request(content_events_us=[100000, 200000, 201000], output_tokens=11, limit=11)
        rows = [
            ra,
            rb,
            fake_request(ttft_ms=501),
            fake_request(tpot_ms=15.1),
            fake_request(ttft_ms=501, tpot_ms=15.1),
            dict(ok=False, planned_us=None),
        ]
        v = stats.reduce_requests(dict(count=6, seconds=1), rows)
        self.assertEqual((v["slo"], v["slo_gap100"], v["failed"]), (2, 1, 1))
        self.assertEqual((v["miss_ttft_only"], v["miss_tpot_only"], v["miss_both"]), (1, 1, 1))
        self.assertEqual(stats.max_gap_ms(ra), 101)
        self.assertAlmostEqual(v["max_gap_p95_ms"], 100.8)

    def test_counters_ceiling(self):
        q = [{"input_tokens": n} for n in (1, 64, 65)]
        self.assertEqual(audit.expected_nixl("dp2", q), 0)
        self.assertEqual(audit.expected_nixl("pipeline", q), 28 * 1024**2)
        self.assertEqual(audit.expected_nixl("int8", q), 14909440)

    def test_route_check(self):
        h = dict(mono=10, seconds=1, base=1, successful=1, count=1)
        log = [
            dict(
                at=10.2,
                chosen="cluster-a",
                scores={},
                cost_ms=0.1,
                expired=0,
                prompt_estimate=128,
                output_budget=256,
                output_estimate=245,
                from_history=True,
            )
        ]

        def f(x):
            return audit.decisions(
                "token-aware", h, [fake_request(deployment=x, limit=1024, output_tokens=397)], log
            )

        self.assertTrue(f("cluster-a")["matched_prompt_hist"])
        r = f("cluster-a")
        self.assertTrue(r["matched_budget_hist"])
        self.assertEqual(
            (r["history_used"], r["outputs_over_cap"], r["budget_capped"]), (1, 1, 1)
        )
        self.assertEqual((r["estimate_token_sum"], r["produced_token_sum"]), (245, 397))
        with self.assertRaises(ValueError):
            f("cluster-pd")

    def test_block_rejects_reused_id(self):
        h = dict(base=10, count=1, successful=1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for name, doc in [("blocks", h), ("requests", {"ok": True, "seq": 10})]:
                (p / (name + ".jsonl")).write_text((json.dumps(doc) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "reused prefix"):
                list(stats.blocks(p))

    def test_treatment_differences_are_paired_by_round(self):
        m = []
        for name, values in [("r", [10, 20, 50]), ("a", [20, 20, 40])]:
            for i, v in enumerate(values):
                row = sample()
                row.update(arm=name, round=i, profile="chat", goodput=v)
                m.append(row)
        d = serving.gain(m[::-1], ("profile",), "arm", "r")[0]
        self.assertEqual(d["goodput_improved_in"], 1)
        self.assertEqual(d["goodput_delta_pct"], 0)
        with self.assertRaises(ValueError):
            serving.gain(m[1:], ("profile",), "arm", "r")


class ShippedResults(unittest.TestCase):
    @unittest.skipUnless(
        (stats.RAW / "runtime.json").exists(), "Needs the original P1 runtime.json records"
    )
    def test_deployment_and_profile_source_receipts(self):
        report.verify_runtime(stats.RAW)
        runtime = stats.read(stats.RAW / "runtime.json")
        self.assertEqual(len(runtime["common"]), 48)
        self.assertEqual(sum(x["records"] for x in runtime["profiles"]), 615)

    @unittest.skipUnless(
        (stats.ROOT / "preflight").exists(), "Needs the original P1 preflight records"
    )
    def test_interactive_series_and_slo_audit(self):
        root = stats.ROOT / "preflight"
        data = serving.tables(root, complete=False)
        db = report.series(root, data)
        self.assertEqual(len(db["joint"]), 3)
        self.assertEqual(sum(len(x["limits"]) for x in db["joint"]), 2 * 48)
        self.assertTrue(all(x["case"] == "C8" for x in db["joint"]))
        page = report.dashboard(db, {})
        self.assertNotIn("@@DATA@@", page)
        self.assertNotIn("@@FIGURES@@", page)
        data["joint-runs"][0]["slo"] -= 1
        with self.assertRaisesRegex(ValueError, "SLO audit"):
            report.series(root, data)
        with self.assertRaisesRegex(ValueError, "unsafe dashboard data"):
            report.dashboard({"bad": "</script>"}, {})

    @unittest.skipUnless(
        (stats.ROOT / "preflight").exists(), "Needs the original P1 preflight records"
    )
    def test_preflight_stream_ledger(self):
        data = serving.tables(stats.ROOT / "preflight", complete=False)
        p = data["deployments"][0]
        self.assertEqual((p["n"], p["warm"], p["tp_success"], p["d_success"]), (48, 27, 52, 23))
        self.assertTrue(p["exact_match"])
        self.assertEqual(sum(x["decisions"] for x in data["route-evidence"]), 32)
        self.assertEqual(sum(x["ok"] for x in data["gateway-targets"]), 48)
        self.assertEqual(
            {x["target"] for x in data["gateway-targets"]}, {"cluster-a", "cluster-pd"}
        )

    @unittest.skipUnless(
        (stats.RAW / "accuracy").exists(), "Needs the original P1 accuracy records"
    )
    def test_rank_and_quality_records(self):
        num = accuracy.tables()
        self.assertEqual(len(num["gsm"]), 5)
        self.assertEqual(sum(x["cases"] for x in num["numeric-kv"]), 1024)
        self.assertEqual(num["wikitext"][-1]["windows"], 32)
        self.assertEqual(num["mmlu"][-1]["n"], 456)
        self.assertTrue(all(r["validated_all"] for r in serving.gsm_account()))

    @unittest.skipUnless(
        (stats.RAW / "profileTP").exists(), "Needs the original P1 profileTP records"
    )
    def test_kernel_counts(self):
        p = profiles.tables()
        self.assertEqual(sum(x["events"] for x in p["tp-launches"]), 6912)
        self.assertEqual(len(p["counters"]), 13)
        self.assertEqual(len(p["tp-grid"]), 75)


if __name__ == "__main__":
    unittest.main()
