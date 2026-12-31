import unittest
from collections import Counter

from benchmarks.pressure.metrics import p95, pressure
from benchmarks.pressure.serve import BLOCK_BYTES, profile


class Pressure(unittest.TestCase):
    def test_threshold_and_joint_interval(self):
        samples = [
            {"at": at, "node": "b", "ranks": [{"engine": 0, "waiting": q, "kv": kv}]}
            for at, q, kv in [(0.1, 1, 0.9), (0.5, 2, 0.92), (0.9, 0, 0.95), (1.3, 3, 0.98)]
        ]
        b = pressure(dict(samples=samples, duration_s=1.6))["b0"]
        self.assertAlmostEqual(b["covered_s"], 1.5)
        self.assertAlmostEqual(b["queued_s"], 1.1)
        self.assertAlmostEqual(b["joint_s"], 0.7)
        self.assertAlmostEqual(b["max_queue_streak_s"], 0.8)
        self.assertEqual(b["high_n"], 3)
        self.assertEqual(b["joint_n"], 2)

    def test_gaps_not_counted_as_continuous_pressure(self):
        samples = [
            {"at": at, "node": "a", "ranks": [{"engine": 1, "waiting": 5, "kv": 0.98}]}
            for at in [0.1, 4.1]
        ]
        a = pressure(dict(samples=samples, duration_s=4.6))["a1"]
        self.assertAlmostEqual(a["max_joint_streak_s"], 0.8)
        self.assertAlmostEqual(a["covered_s"], 1.3)
        self.assertEqual(p95(range(1, 21)), 19)
        self.assertIsNone(p95([]))

    def test_profile(self):
        a = profile()
        self.assertEqual(BLOCK_BYTES, 9 * 1024**2)
        self.assertEqual(a["model"]["block_size"], 64)
        self.assertNotIn("path", a["model"])
        self.assertEqual(a["scheduler"]["kv_threshold"], 0.9)
        self.assertEqual(a["clusters"]["a"]["weight"], 2)

    def test_replay(self):
        from benchmarks.pressure.replay import mix, schedule, workload

        jobs = workload("model", 536, 22, mix(40, 25, 82))
        self.assertEqual(Counter(job[1] for job in jobs), {"short": 30, "long": 10})
        self.assertEqual(len({j[2]["messages"][0]["content"][:26] for j in jobs}), 40)
        offsets = schedule(40, 14, 337)
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(offsets, schedule(40, 14, 337))
        self.assertEqual(offsets[0], 0)


class Audit(unittest.TestCase):
    def _fixtures(self):
        from benchmarks.pressure.replay import mix
        from infer.gateway import STRATEGIES

        arms = []
        for position, name in enumerate(STRATEGIES):
            records = [
                dict(
                    index=i,
                    kind=kind,
                    limit=16 if kind == "short" else 128,
                    scheduled_s=i / 10,
                    sent_s=i / 10,
                    ttft_ms=100,
                    elapsed_ms=250,
                    prompt_tokens=56 if kind == "short" else 8096,
                    completion_tokens=16 if kind == "short" else 128,
                    deployment="cluster-a",
                )
                for i, kind in enumerate(mix(4, 25, 12))
            ]
            decisions = (
                []
                if name == "baseline"
                else [
                    dict(
                        chosen="cluster-a",
                        reason="load",
                        scores={"cluster-a": 1, "cluster-b": 2},
                        high={"cluster-a": 1, "cluster-b": 0},
                        cost_ms=0.4,
                        **(
                            dict(
                                prompt_estimate=r["prompt_tokens"],
                                output_budget=r["limit"],
                                estimate_ms=0.25,
                            )
                            if name == "token-aware"
                            else {}
                        ),
                    )
                    for r in records
                ]
            )
            samples = [
                dict(
                    at=t,
                    node=node,
                    error=None,
                    ranks=[dict(engine=i, waiting=1, kv=0.95) for i in range(n)],
                )
                for t in (0.2, 0.6)
                for node, n in (("a", 2), ("b", 1))
            ]
            arms.append(
                dict(
                    strategy=name,
                    repeat=1,
                    position=position + 1,
                    model="fixture",
                    rate=10,
                    sizes={"short": 56, "long": 8096},
                    nonce=position,
                    seed=12,
                    duration_s=1,
                    records=records,
                    decisions=decisions,
                    samples=samples,
                    timing=[{"route_ms": 0.8}] * 4,
                )
            )
        return arms

    def test_wrong_order_and_missing_records(self):
        from benchmarks.pressure.report import validate

        arms = self._fixtures()
        validate(arms)
        with self.assertRaises(ValueError):
            validate(arms[:-1])
        arms[1]["records"][0]["scheduled_s"] = 0.12
        with self.assertRaises(ValueError):
            validate(arms)

    def test_page_grid(self):
        from benchmarks.pressure.report import observed_page_grid

        fixture = self._fixtures()
        for run in fixture:
            for sample in run["samples"]:
                for rank in sample["ranks"]:
                    rank["kv"] = 1.0 - 8 / 543
        self.assertEqual(observed_page_grid(fixture), dict(a0=543, a1=543, b0=543))

    def test_archive_roundtrip(self):
        import json
        import tempfile
        from pathlib import Path
        from xml.etree import ElementTree

        from benchmarks.pressure.report import build

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for arm in self._fixtures():
                (root / f"r1-{arm['strategy']}.json").write_text(json.dumps(arm))
            value = build(root, "smoke", root)
            self.assertEqual(value["token-aware"]["high_decisions"], 4)
            self.assertEqual(value["baseline"]["joint_fraction"], 1)
            self.assertEqual(build(root, "smoke", verify=True), value)
            ElementTree.parse(root / "smoke/traces.svg")
            (root / "smoke/rounds.csv").write_text("edited")
            with self.assertRaises(ValueError):
                build(root, "smoke", verify=True)

    def test_cross_condition_audit(self):
        import json
        import tempfile
        from pathlib import Path

        from benchmarks.pressure.report import build
        from benchmarks.pressure.suite import audit
        from infer.mixed import mix

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for arm in self._fixtures():
                arm.update(model="Qwen/Qwen3-8B", seed=72871)
                for row, kind in zip(arm["records"], mix(4, 25, 72871), strict=True):
                    limit = 16 if kind == "short" else 128
                    row.update(
                        kind=kind,
                        digest="a" * 20,
                        prompt_tokens=arm["sizes"][kind],
                        completion_tokens=limit,
                        limit=limit,
                    )
                (root / f"r1-{arm['strategy']}.json").write_text(json.dumps(arm))
            spec = (1, 4, 10, 8096, 20)
            build(root, "one", root)
            self.assertEqual(len(audit(root, {"one": spec}).splitlines()), 4)
            with self.assertRaisesRegex(ValueError, "page grid"):
                audit(root, {"one": (1, 4, 10, 8096, 135)})
            build(root, "two", root)
            with self.assertRaisesRegex(ValueError, "cold prefix"):
                audit(root, {"one": spec, "two": spec})
