"""Check routing and measurements with deterministic clocks, without GPU or SSH."""

import json
import random
import tempfile
import tomllib
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from infer.bench import workload
from infer.compare import aggregate, order, scenarios, transitions, window_stats
from infer.config import ROOT, load
from infer.gateway import proxy_config, tunnel_command
from infer.scheduler.policy import Scheduler, pressure
from infer.scheduler.telemetry import Collector, fresh, parse_workers


def defaults():
    return tomllib.loads((ROOT / "configs/lab.toml").read_text())


def rank(running=0, waiting=0, kv=0.0):
    return dict(running=running, waiting=waiting, kv=kv)


def snapshot(*values, at=10):
    return dict(at=at, ranks=list(values))


def gauges(engine=0, namespace="di-a", model="lab", worker="w"):
    labels = f'engine="{engine}",model_name="{model}",dynamo_namespace="{namespace}",worker_id="{worker}"'
    return "\n".join(
        [
            f"vllm:num_requests_running{{{labels}}} 2.0",
            f"vllm:num_requests_waiting{{{labels}}} 1.0",
            f"vllm:kv_cache_usage_perc{{{labels}}} 0.25",
        ]
    )


@unittest.skipUnless(find_spec("prometheus_client"), "Install gateway requirements")
class ParseMetrics(unittest.TestCase):
    def test_group_by_worker_rank_and_filter(self):
        raw = "\n".join(
            [
                gauges(1),
                gauges(),
                gauges(0, worker="w2"),
                gauges(2, namespace="di-b"),
                gauges(3, model="different"),
                "vllm:num_requests_waiting_total 81",
                "vllm:prompt_tokens_total 99",
            ]
        )
        entries = parse_workers(raw, "lab", "di-a")
        self.assertEqual(
            [(r["worker"], r["engine"]) for r in entries], [("w", 0), ("w", 1), ("w2", 0)]
        )
        self.assertEqual(entries[1], dict(worker="w", engine=1, **rank(2, 1, 0.25)))

    def test_invalid_metrics_do_not_look_idle(self):
        good = gauges()
        for value in [
            "",
            good.splitlines()[0],
            good + "\n" + good,
            gauges("abc"),
            gauges(model="other"),
            good.replace(" 2.0", " 1.1"),
            good.replace(" 1.0", " -1"),
            good.replace(" 0.25", " 1.01"),
            good.replace(" 0.25", " NaN"),
            good.replace(" 0.25", " +Inf"),
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_workers(value, "lab", "di-a")


class SchedulerCases(unittest.TestCase):
    def setUp(self):
        self.opts = defaults()["scheduler"]
        self.policy = Scheduler(self.opts, {"a": 2, "b": 1}, 15, rng=random.Random(1))
        self.rows = {"a": snapshot(rank(), rank()), "b": snapshot(rank())}

    def test_per_replica_pressure_and_local_floor(self):
        self.assertEqual(pressure([rank(1), rank(1)], 1, self.opts), 1)
        self.assertEqual(pressure([rank(1), rank(1)], 4, self.opts), 2)
        self.assertEqual(pressure([rank(2, 1)], 3, self.opts), 6)
        self.assertAlmostEqual(pressure([rank(kv=0.95)], 0, self.opts), 2)
        self.assertEqual(pressure([rank(kv=0.89)], 0, self.opts), 0)

    def test_weighted_ties_and_immediate_reservations(self):
        choices = [self.policy.pick("ab", self.rows, None, None, 10)[0] for _ in range(1200)]
        self.assertTrue(740 < choices.count("a") < 860)
        picks = [self.policy.pick("ab", self.rows, None, str(i), 10)[0] for i in range(6)]
        self.assertEqual(picks.count("a"), 4)
        self.assertEqual(self.policy.live, {"a": 4, "b": 2})

    def test_pin_only_after_success_and_switch_if_overloaded(self):
        p = self.policy
        sid = ("team", "session")
        self.assertEqual(p.pick("a", self.rows, sid, "1", 10)[2], "load")
        self.assertTrue(p.finish("1", False, 10))
        self.assertFalse(p.finish("1", True, 10))
        self.assertNotIn(sid, p.sessions)
        p.pick("b", self.rows, sid, "2", 10)
        p.finish("2", True, 10)
        self.rows["b"] = snapshot(rank(1))
        self.assertEqual(p.pick("ab", self.rows, sid, "3", 11)[::2], ("b", "affinity"))
        p.finish("3", True, 11)
        self.rows["b"] = snapshot(rank(1, 2))
        self.assertEqual(p.pick("ab", self.rows, sid, "4", 11)[::2], ("a", "switch"))
        p.finish("4", True, 11)
        self.assertEqual(p.sessions[sid][1], "a")
        self.assertEqual(p.pick("b", self.rows, sid, "5", 11)[0], "b")
        self.assertEqual(p.pick("a", {"a": snapshot(rank(), at=27)}, sid, "6", 27)[2], "load")

    def test_stale_candidates_and_no_healthy_override(self):
        self.assertFalse(fresh(self.rows["a"], 9, 2))
        self.assertTrue(fresh(self.rows["a"], 12, 2))
        self.rows["a"] = snapshot(rank(), at=7)
        self.assertEqual(self.policy.pick("ab", self.rows, None, None, 10)[0], "b")
        self.assertEqual(self.policy.pick("a", self.rows, None, "id", 10), (None, {}, "fallback"))
        self.assertEqual(
            self.policy.pick("ab", self.rows, None, "id", 13), (None, {}, "fallback")
        )
        self.assertEqual(self.policy.pending, {})

    def test_retry_cleanup_and_leak_guard(self):
        p = self.policy
        p.pick("a", self.rows, "s", "same", 10)
        p.pick("b", self.rows, "s", "same", 11)
        self.assertEqual(p.live, {"a": 0, "b": 1})
        p.pick("b", {}, None, "new", 11 + self.opts["reservation_ttl"])
        self.assertEqual(sum(p.live.values()), 0)
        self.assertEqual(p.expired, 1)
        self.assertFalse(p.finish("same", True, 300))
        self.assertNotIn("s", p.sessions)


class IntegrationContracts(unittest.TestCase):
    def test_last_good_survives_a_missed_poll_but_expires(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = Collector(defaults(), ["a"], Path(tmp), record=True)
            row = snapshot(rank(2))
            c.publish("cluster-a", row, None)
            c.publish("cluster-a", None, "TimeoutError")
            with patch("infer.scheduler.telemetry.time.monotonic", side_effect=[11, 13]):
                self.assertEqual(c.current(), {"cluster-a": row})
                self.assertEqual(c.current(), {})
            self.assertEqual(json.loads(c.path.read_text()), {"cluster-a": row})
            self.assertEqual(len(c.history.read_text().splitlines()), 2)

    def test_load_aware_preserves_weights_and_unpins_native_affinity(self):
        cfg = defaults()
        base = proxy_config(cfg, ["a", "b"])
        dynamic = proxy_config(cfg, ["a", "b"], strategy="load-aware")
        self.assertEqual(base["model_list"], dynamic["model_list"])
        self.assertEqual([d["litellm_params"]["weight"] for d in dynamic["model_list"]], [2, 1])
        self.assertFalse(dynamic["router_settings"]["optional_pre_call_checks"])
        self.assertEqual(
            dynamic["litellm_settings"]["callbacks"], ["infer.scheduler.hook.handler"]
        )
        self.assertTrue(dynamic["general_settings"]["enable_health_check_routing"])
        self.assertNotIn("callbacks", base["litellm_settings"])
        with self.assertRaises(ValueError):
            proxy_config(cfg, ["a"], strategy="unknown")
        a = {**cfg["clusters"]["a"], "ssh_host": "example-host"}
        self.assertEqual(tunnel_command("a", a).count("-L"), 1)
        cmd = tunnel_command("a", a, metrics=True)
        self.assertEqual(cmd.count("-L"), 2)
        self.assertIn("127.0.0.1:18201:127.0.0.1:18201", cmd)

    def test_settings_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/lab.toml").write_bytes((ROOT / "configs/lab.toml").read_bytes())
            for override in (
                "queue_weight=0.5",
                "kv_threshold=1.0",
                "poll_seconds=0",
                "affinity_slack=nan",
                "stale_seconds=0.9",
            ):
                (root / "configs/local.toml").write_text("[scheduler]\n" + override)
                with self.subTest(override=override), self.assertRaises(ValueError):
                    load(root)

    def test_comparison_pairs_and_pooled_percentiles(self):
        self.assertEqual(order(0), ("baseline", "load-aware"))
        self.assertEqual(order(1), tuple(reversed(order(0))))
        self.assertEqual(scenarios("balanced, busy-b"), ["balanced", "busy-b"])
        for invalid in ("", "unknown", "balanced,balanced"):
            with self.assertRaises(ValueError):
                scenarios(invalid)
        runs = [
            dict(
                scenario="balanced",
                strategy="baseline",
                duration=sec,
                groups=[
                    [dict(ttft_ms=val, elapsed_ms=val + 1, deployment="cluster-a")]
                    for val in samples
                ],
            )
            for sec, samples in [(1, [1] * 19), (3, [99])]
        ]
        s = aggregate(runs, "lab", 1)["balanced"]["baseline"]
        self.assertEqual(s["ttft_ms"]["p95"], 1)
        self.assertEqual(s["successful_requests_per_s"], 5)

    def test_missing_live_evidence_stops_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "No live samples"):
                window_stats(Path(tmp), 1, 2, [])

    def test_session_switches_match_by_session_index(self):
        before = [
            [{"deployment": "a"}, {"deployment": "b"}],
            [{"deployment": "b"}],
            [{"error": "error"}],
        ]
        after = [
            [{"deployment": "a"}, {"deployment": "b"}],
            [{"deployment": "b"}],
            [{"deployment": "b"}],
        ]
        self.assertEqual(transitions(before, after), {"b -> a": 1, "b -> b": 1})
        with self.assertRaises(ValueError):
            transitions(before, after[1:])

    @patch("infer.bench.chat")
    def test_session_replay_keeps_only_measurements(self, chat):
        chat.return_value = {"text": "private", "deployment": "a", "ttft_ms": 5, "elapsed_ms": 8}
        groups, _ = workload(
            1,
            "lab",
            None,
            sessions=2,
            turns=1,
            concurrency=1,
            prefix_id=42,
            session_ids=["u1", "u2"],
            turn_offset=3,
        )
        self.assertEqual([call.args[2] for call in chat.call_args_list], ["u1", "u2"])
        self.assertIn("Turn 4.", chat.call_args.kwargs["prompt"])
        self.assertIn("000000000042 000001.", chat.call_args.kwargs["prompt"])
        self.assertNotIn("private", json.dumps(groups))
        self.assertNotIn("u2", json.dumps(groups))
