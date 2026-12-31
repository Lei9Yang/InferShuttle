"""Deterministic checks for the token estimator, accounting and three-way benchmark."""

import asyncio
import os
import random
import tempfile
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from infer.client import read_stream
from infer.config import tokenizer_path
from infer.gateway import STRATEGIES, proxy_config
from infer.mixed import aggregate, levels, mix, payload, quantiles, trial_order, validate
from infer.scheduler.policy import Scheduler
from infer.scheduler.tokens import Budget, TokenEstimator, TokenScheduler
from tests.test_scheduler import defaults, rank, snapshot

SHORT = Budget(56, 16)
LONG = Budget(1526, 128)


def make_codec(path):
    """Create a tiny offline tokenizer, not used in the GPU measurements."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    codec = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    codec.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    codec.save(str(path))
    return path


@unittest.skipUnless(find_spec("tokenizers"), "Install gateway requirements")
class EstimatorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = make_codec(Path(folder.name) / "tokenizer.json")
        self.estimator = TokenEstimator(self.path, defaults()["token_aware"], 2048)

    def test_text_counts_and_bounds(self):
        e = self.estimator
        messages = [{"role": "user", "content": "two words"}]
        self.assertEqual(e.estimate(messages, {}), Budget(4, 64))
        self.assertEqual(
            e.estimate(messages, {"max_completion_tokens": 9, "max_tokens": 300}), Budget(4, 9)
        )
        self.assertEqual(e.budget(2040, {"max_tokens": 200}), Budget(2040, 8))
        self.assertEqual(e.budget(100, {"max_tokens": 9999}), Budget(100, 256))
        self.assertIsNone(e.estimate(messages, {"tools": [{}]}))
        self.assertIsNone(e.estimate([{"role": "user", "content": [{"type": "image_url"}]}], {}))
        self.assertIsNone(e.estimate([], {}))

    def test_async_tokenization_matches_offline(self):
        async def run():
            jobs = [payload("lab", kind, 42, i) for i, kind in enumerate(mix(20, 25, 4))]
            reference = [self.estimator.estimate(b["messages"], b) for b in jobs]
            pending = [self.estimator.estimate_async(b["messages"], b) for b in jobs]
            self.assertEqual(await asyncio.gather(*pending), reference)

        asyncio.run(run())

    def test_tokenizer_override_is_local(self):
        with patch.dict(os.environ, {"DI_TOKENIZER_FILE": str(self.path)}):
            self.assertEqual(tokenizer_path(defaults()), self.path.resolve())
        with patch.dict(os.environ, {"DI_TOKENIZER_FILE": str(self.path.parent / "absent")}):
            with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                tokenizer_path(defaults())


class TokenPolicyTests(unittest.TestCase):
    def setUp(self):
        c = defaults()
        self.common = c["scheduler"], {"a": 2, "b": 1}, 100
        self.router = TokenScheduler(*self.common, c["token_aware"], 8, rng=random.Random(5))
        self.rows = {"a": snapshot(rank()), "b": snapshot(rank())}

    def test_token_work_can_overrule_lower_request_count(self):
        baseline = Scheduler(*self.common)
        for p in (self.router, baseline):
            p.pick("a", self.rows, None, "1", 10, LONG)
            for index in [2, 3]:
                p.pick("b", self.rows, None, str(index), 10, SHORT)
        self.assertEqual(baseline.pick("ab", self.rows, None, "4", 10)[0], "a")
        self.assertEqual(self.router.pick("ab", self.rows, None, "4", 10, LONG)[0], "b")

    def test_cost_is_request_sensitive_even_without_history(self):
        p = self.router
        self.assertEqual(p.cost(SHORT), 17)
        self.assertEqual(p.cost(LONG), 152)
        self.assertGreater(p.score("a", [rank()], LONG), p.score("a", [rank()], SHORT))
        self.assertAlmostEqual(p.score("a", [rank(1, 2)], LONG) - p.score("a", [rank()], LONG), 9)
        self.assertAlmostEqual(p.score("a", [rank(kv=1)], LONG) - p.score("a", [rank()], LONG), 4)

    def test_first_chunk_retires_prefill_and_release_is_idempotent(self):
        p = self.router
        p.pick("a", self.rows, "s", "1", 10, LONG)
        self.assertEqual(p.remaining["a"], 152)
        p.progress("1", 3)
        self.assertEqual(p.remaining["a"], 125)
        p.progress("1", 1000)
        self.assertEqual(p.remaining["a"], p.floor)
        p.finish("1", True, 11)
        p.progress("1", 3)
        self.assertFalse(p.finish("1", True, 11))
        self.assertEqual(sum(p.remaining.values()), 0)
        self.assertEqual(p.sessions["s"][1], "a")

    def test_rollback_retry_and_timeout_drop_work(self):
        p = self.router
        p.pick("a", self.rows, "s", "id", 10, LONG)
        p.pick("b", self.rows, "s", "id", 10, SHORT)
        self.assertEqual(p.remaining, {"a": 0, "b": 17})
        p.finish("id", False, 11)
        self.assertNotIn("s", p.sessions)
        p.pick("a", self.rows, "s", "id", 11, LONG)
        self.assertEqual(p.pick("ab", self.rows, "s", "id2", 300, LONG)[2], "fallback")
        self.assertEqual(sum(p.remaining.values()), 0)
        self.assertFalse(p.active)
        self.assertEqual(p.expired, 1)

    def test_forecast_uses_successful_measured_completions_only(self):
        p = self.router
        job = Budget(48, 128)
        for n in [5, 7, 6, 12]:
            self.assertEqual(p.history.forecast(job), job)
            p.pick("a", self.rows, None, "req", 10, job)
            p.finish("req", True, 10.2, n)
        self.assertEqual(p.history.forecast(job), Budget(48, 7, 128))
        self.assertEqual(p.history.forecast(Budget(52, 128)), Budget(52, 7, 128))
        self.assertEqual(p.history.forecast(LONG), LONG)
        self.assertEqual(p.history.forecast(SHORT), SHORT)
        for success, n in [(False, 128), (True, None), (True, -1)]:
            p.pick("b", self.rows, None, "other", 10.3, job)
            p.progress("other", 100)
            p.finish("other", success, 11, n)
        self.assertEqual(p.history.forecast(job), Budget(48, 7, 128))
        self.assertEqual(len(p.history.samples[job.bucket]), 4)

    def test_history_is_bounded_and_forecast_has_original_cap(self):
        p = self.router
        for _ in range(60):
            p.history.observe(SHORT, 1000)
        self.assertEqual(len(p.history.samples[SHORT.bucket]), 32)
        self.assertEqual(p.history.forecast(SHORT), Budget(56, 16, 16))
        for _ in range(32):
            p.history.observe(SHORT, 5)
        forecast = p.history.forecast(SHORT)
        self.assertEqual(forecast.cap, 16)
        self.assertEqual(forecast.output, 5)
        p.pick("a", self.rows, None, "estimate", 10, forecast)
        p.finish("estimate", True, 11, 7)
        self.assertEqual(p.history.samples[SHORT.bucket][-1], 7)

    def test_no_overbooking_with_a_free_alternative(self):
        p = self.router
        self.rows["a"] = snapshot(rank(), rank())
        for i, kind in enumerate(mix(24, 25, 3)):
            p.pick("ab", self.rows, None, str(i), 10, LONG if kind == "long" else SHORT)
        self.assertEqual(p.live, {"a": 16, "b": 8})
        self.assertIn(p.pick("ab", self.rows, None, "25", 10, LONG)[0], ["a", "b"])
        self.assertEqual(set(p.full), set("ab"))

    def test_remote_slots_override_affinity_and_stale_never_wins(self):
        p = self.router
        p.pick("a", self.rows, "s", "0", 10, SHORT)
        p.finish("0", True, 10)
        self.rows["a"] = snapshot(rank(8))
        self.rows["b"] = snapshot(rank(7))
        self.assertEqual(p.pick("ab", self.rows, "s", "1", 10, SHORT)[::2], ("b", "switch"))
        self.rows["b"] = snapshot(rank(), at=4)
        self.assertEqual(p.pick("ab", self.rows, None, "2", 10, SHORT)[0], "a")

    def test_unsupported_request_uses_load_aware_scoring(self):
        p = self.router
        self.rows["a"] = snapshot(rank(1, 1))
        route, scores, _ = p.pick("ab", self.rows, None, "q", 10, None)
        self.assertEqual(route, "b")
        self.assertEqual(scores, {"a": 5, "b": 0})
        p.progress("q", 3)
        self.assertEqual(p.remaining[route], p.unit)
        p.finish("q", True, 10)
        self.assertEqual(p.remaining[route], 0)


class MixedTests(unittest.TestCase):
    def test_common_limit_does_not_supply_class_to_scheduler(self):
        short = payload("a", "short", 12, 1, True)
        long = payload("a", "long", 12, 2, True)
        self.assertEqual(short["max_tokens"], 128)
        self.assertEqual(short["max_tokens"], long["max_tokens"])
        self.assertEqual(short.keys(), long.keys())
        self.assertNotIn("kind", short)
        self.assertNotIn("metadata", long)
        self.assertLess(len(short["messages"][0]["content"]), len(long["messages"][0]["content"]))

    def test_all_rotations_and_seeded_mix(self):
        orders = [trial_order(i) for i in range(6)]
        self.assertEqual(len(set(map(tuple, orders))), 6)
        for pos in range(3):
            self.assertEqual(Counter(row[pos] for row in orders), {k: 2 for k in STRATEGIES})
        jobs = mix(120, 25, 30)
        self.assertEqual(jobs, mix(120, 25, 30))
        self.assertNotEqual(jobs, mix(120, 25, 31))
        self.assertEqual(Counter(jobs), {"short": 90, "long": 30})
        a, b = payload("x", "long", 10, 1), payload("x", "long", 12, 1)
        self.assertNotEqual(a["messages"], b["messages"])
        self.assertEqual(len(str(a)), len(str(b)))
        self.assertNotIn("long", str(a))
        self.assertTrue(a["stream_options"]["include_usage"])

    def test_settings_and_strategy_isolation(self):
        args = SimpleNamespace(
            concurrency="8,24",
            requests=120,
            repeats=1,
            long_percent=25,
            co_located=False,
            tunnels=False,
        )
        self.assertEqual(levels(args), [8, 24])
        for bad in ("8,8", "0", "121", "8,"):
            args.concurrency = bad
            with self.assertRaises(ValueError):
                levels(args)
        cfg = defaults()
        arms = [proxy_config(cfg, ["a", "b"], checks=False, strategy=k) for k in STRATEGIES]
        self.assertTrue(all(arm["model_list"] == arms[0]["model_list"] for arm in arms))
        self.assertNotIn("callbacks", arms[0]["litellm_settings"])
        self.assertEqual(arms[1]["litellm_settings"], arms[2]["litellm_settings"])

    def test_usage_is_not_chunk_count(self):
        result = read_stream(
            [
                b'data: {"choices":[{"delta":{"content":"1234567"}}]}',
                b'data: {"choices":[],"usage":{"prompt_tokens":56,"completion_tokens":7}}',
                b"data: [DONE]",
            ]
        )
        self.assertEqual(
            (result["prompt_tokens"], result["completion_tokens"], result["chunks"]), (56, 7, 1)
        )

    def test_pooled_results_and_invalid_trace(self):
        self.assertEqual(quantiles(list(range(1, 101))), {"p50": 50, "p95": 95, "p99": 99})
        records = [
            dict(
                index=n,
                kind=kind,
                ttft_ms=n + 1,
                elapsed_ms=n + 5,
                prompt_tokens=56 if kind == "short" else 1526,
                limit=16 if kind == "short" else 128,
                completion_tokens=16 if kind == "short" else 128,
                deployment="cluster-a",
            )
            for n, kind in enumerate(["short", "long"])
        ]
        rows = [
            dict(clients=1, strategy="token-aware", records=records, duration=duration)
            for duration in (1, 3)
        ]
        result = aggregate(rows)["1"]["token-aware"]
        self.assertEqual(result["output_tokens_s"], 72)
        self.assertEqual(result["requests_s"], 1)
        self.assertEqual(result["short"]["n"], 2)
        stats = dict(
            choices={"cluster-a": 4},
            decisions={"load": 4},
            partial_views=0,
            expired_reservations=0,
            token={"estimates": {"56/16": 2, "1526/128": 2}},
        )
        row = dict(strategy="token-aware", summary=result, records=records * 2, stats=stats)
        validate(row)
        stats["token"]["estimates"] = {}
        with self.assertRaisesRegex(RuntimeError, "prompt counts"):
            validate(row)
