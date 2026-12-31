"""Deterministic request tests, plus the public ./di entry point with DI_LIVE=1."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from benchmarks.capacity import run_window, summarize
from benchmarks.capacity.probe import prefix_id_for_seed
from benchmarks.capacity.report import DEFAULTS, request_stats

if find_spec("httpx"):
    import httpx


def event(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\r\n\r\n".encode()


HEAD = b": heartbeat\r\n\r\n" + event({"choices": [{"delta": {"role": "assistant"}}]})
FIRST = event({"choices": [{"delta": {"reasoning_content": "测试"}}]})
LAST = event({"choices": [{"delta": {"content": "sensitive-output"}}]})
FINISH = event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
USAGE = event({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 5}})
DONE = b"data: [DONE]\n\n"
MIME = {"content-type": "text/event-stream; charset=utf-8"}
OPTIONS = dict(
    base_url="https://backend.invalid/v1",
    model="demo",
    hardware="sim",
    config_id="demo",
    phase="healthy",
    pool="a",
    profile="short",
    requests=1,
    rate=1000,
    window="test",
)


@unittest.skipUnless(find_spec("httpx"), "requires gateway HTTP client")
class StreamProbe(unittest.IsolatedAsyncioTestCase):
    async def run_mock(self, handler, **options):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True, trust_env=False
        ) as client:
            return await run_window(client, **(OPTIONS | options))

    async def test_sse_and_usage_with_fragmented_unicode(self):
        class Chunks(httpx.AsyncByteStream):
            async def __aiter__(self):
                middle = FIRST.index("测".encode()) + 1
                yield HEAD + FIRST[:middle]
                yield FIRST[middle:]
                await asyncio.sleep(0.005)
                yield LAST + FINISH + USAGE + DONE

        def handler(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            payload = json.loads(request.content)
            self.assertTrue(payload["stream_options"]["include_usage"])
            self.assertEqual(payload["max_tokens"], 10)
            return httpx.Response(200, stream=Chunks(), headers=MIME)

        rows = await self.run_mock(handler, max_tokens=10)
        row = rows[0]
        self.assertEqual(row["outcome"], "ok")
        self.assertEqual(row["completion_tokens"], 5)
        self.assertEqual(row["prompt_tokens"], 11)
        self.assertGreater(row["tpot_ms"], 0.5)
        report = summarize(rows, min_requests=1, ttft_ms=30_000, tpot_ms=30_000)
        self.assertEqual(report["windows"][0]["met"], 1)
        self.assertNotIn("sensitive-output", json.dumps(rows))
        self.assertNotIn("backend.invalid", json.dumps(rows))

    async def test_continuous_run_hooks_keep_trace_ids_out_of_artifacts(self):
        starts, seen = [], []

        def handler(request):
            return httpx.Response(429, headers={"x-request-id": "trace-private"})

        def headers(seq, response):
            seen.append((seq, response.headers["x-request-id"], time.monotonic()))

        rows = await self.run_mock(
            handler, requests=3, on_start=starts.append, on_response=headers, source="simulation"
        )
        self.assertEqual(len(starts), 1)
        self.assertEqual({i for i, _, _ in seen}, {0, 1, 2})
        for i, trace_id, at in seen:
            self.assertEqual(trace_id, "trace-private")
            offset_ms = (at - starts[0]) * 1000
            self.assertLessEqual(rows[i]["sent_ms"], offset_ms)
            self.assertLessEqual(offset_ms, rows[i]["end_ms"])
        self.assertNotIn("trace-private", json.dumps(rows))
        subset = request_stats(rows[1:], 0.5, DEFAULTS)
        self.assertEqual((subset["attempts"], subset["rejection_rate"]), (2, 1))
        self.assertEqual(subset["sent_rps"], 4)
        with self.assertRaises(ValueError):
            request_stats([], 0.5, DEFAULTS)

    async def test_window_isolation_keeps_order_and_prompt_width(self):
        async def capture(name, **options):
            prompts = []

            def handler(request):
                prompts.append(json.loads(request.content)["messages"][0]["content"])
                return httpx.Response(
                    200, headers=MIME, content=FIRST + LAST + FINISH + USAGE + DONE
                )

            rows = await self.run_mock(
                handler, window=name, profile="mixed", requests=8, seed=11, **options
            )
            self.assertEqual(len(prompts), len(set(prompts)))
            for prompt in prompts:
                self.assertRegex(prompt, r"^Record [1-9][0-9]{17}\.")
            return prompts, summarize(rows, min_requests=8)["windows"][0]

        with patch("benchmarks.capacity.probe.secrets.randbelow", side_effect=[1, 2]):
            before, a = await capture("healthy")
            after, b = await capture("without-a", phase="without-a")
        self.assertEqual(a["prefix_mode"], "unique")
        self.assertNotEqual(a["prefix_id"], b["prefix_id"])
        self.assertEqual(a["plan_id"], b["plan_id"])
        self.assertTrue(set(before).isdisjoint(after))
        self.assertEqual([len(p) for p in before], [len(p) for p in after])
        self.assertEqual([p[25:] for p in before], [p[25:] for p in after])
        replay_a, x = await capture("r1", prefix_mode="replay")
        replay_b, y = await capture("r2", prefix_mode="replay")
        self.assertEqual(replay_a, replay_b)
        self.assertEqual(x["prefix_id"], prefix_id_for_seed(11))
        self.assertEqual(x["prefix_id"], y["prefix_id"])
        self.assertNotEqual(x["plan_id"], a["plan_id"])
        self.assertEqual([len(p) for p in replay_a], [len(p) for p in before])

    async def test_cache_observations_are_optional_and_distinguish_zero(self):
        for details, expected in (
            ({}, None),
            ({"prompt_tokens_details": {"cached_tokens": 0}}, 0),
            ({"prompt_tokens_details": {"cached_tokens": 3}}, 3),
            ({"cached_tokens": 4}, 4),
            ({"cached_tokens": True}, None),
            ({"cached_tokens": 20}, None),
        ):
            usage = event(
                {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4, **details}}
            )
            data = FIRST + LAST + FINISH + usage + DONE
            rows = await self.run_mock(
                lambda r, data=data: httpx.Response(200, headers=MIME, content=data)
            )
            w = summarize(rows, min_requests=1)["windows"][0]
            self.assertEqual(rows[0]["cached_tokens"], expected)
            self.assertEqual(w["cached_tokens_total"], expected)
            self.assertEqual(w["cached_tokens_observed"], int(expected is not None))
            self.assertEqual(
                w["cache_hit_requests"], None if expected is None else int(expected > 0)
            )
            self.assertEqual(w["unknown"], 0)

    async def test_rejection_no_redirect_and_transport_failures(self):
        for status in (429, 503, 401, 302, 500):
            calls = []

            def handler(request, calls=calls, status=status):
                calls.append(request)
                return httpx.Response(status, headers={"location": "http://other.invalid"})

            (row,) = await self.run_mock(handler)
            self.assertEqual(len(calls), 1)
            self.assertEqual(row["outcome"], "rejected" if status in (429, 503) else "error")

        def fail(_):
            raise httpx.ConnectError("private-connection-detail")

        rows = await self.run_mock(fail)
        self.assertEqual(rows[0]["outcome"], "error")
        self.assertNotIn("private", json.dumps(rows))

    async def test_missing_done_and_malformed_frames_fail_closed(self):
        for data in (
            FIRST,
            b"data: broken\n\n" + DONE,
            FIRST + event({"error": "private"}) + DONE,
            DONE,
            USAGE + DONE,
            HEAD + FIRST + LAST + USAGE + DONE,
            FIRST + FINISH + LAST + USAGE + DONE,
            FIRST + FINISH + USAGE + DONE + LAST,
            FIRST + FINISH + USAGE + DONE + b"data: truncated",
            FIRST + FINISH + USAGE + DONE + DONE,
            FIRST + FINISH + USAGE,
            FIRST
            + FINISH
            + event({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 999}})
            + DONE,
        ):
            rows = await self.run_mock(
                lambda r, data=data: httpx.Response(200, content=data, headers=MIME)
            )
            self.assertEqual(rows[0]["outcome"], "interrupted")
        for data in (FIRST + FINISH + USAGE + DONE, FIRST + LAST + FINISH + DONE, FINISH + DONE):
            rows = await self.run_mock(
                lambda r, data=data: httpx.Response(200, content=data, headers=MIME)
            )
            w = summarize(rows, min_requests=1)["windows"][0]
            self.assertEqual((w["unknown"], w["met"]), (1, 0))

    async def test_open_loop_drops_excess_instead_of_waiting(self):
        async def slow(request):
            await asyncio.sleep(1)
            return httpx.Response(500)

        rows = await self.run_mock(
            slow, timeout_s=0.25, max_inflight=1, requests=8, profile="mixed"
        )
        self.assertEqual([r["planned_ms"] for r in rows], list(range(8)))
        self.assertEqual(rows[0]["outcome"], "timeout")
        self.assertTrue(all(r["outcome"] == "dropped" and r["sent_ms"] is None for r in rows[1:]))
        self.assertEqual(sum(r["workload"] == "long" for r in rows), 2)
        summary = summarize(rows, min_requests=8)["windows"][0]
        self.assertGreater(summary["drain_ms"], 0)
        self.assertFalse(summary["qualified"])

    async def test_invalid_settings_send_nothing(self):
        for bad in (
            {"base_url": "http://user:key@example.invalid/v1"},
            {"base_url": "https://bad.invalid:99999/v1"},
            {"base_url": "http://bad.invalid/v1?apikey=abc"},
            {"rate": 0},
            {"prefix_mode": "cold"},
            {"max_inflight": -1},
            {"max_tokens": 99999},
            {"timeout_s": float("inf")},
        ):
            with self.assertRaises(ValueError):
                await self.run_mock(lambda _: self.fail("unexpected dispatch"), **bad)


@unittest.skipUnless(
    os.getenv("DI_LIVE") == "1" and find_spec("httpx"), "local HTTP with DI_LIVE=1"
)
class CapacityCLI(unittest.TestCase):
    def test_loopback_delivery_replay_and_outage(self):
        from benchmarks.drill.backend import LocalBackend

        def check(*args, expected=0):
            proc = subprocess.run(
                ["./di", "capacity", *args],
                text=True,
                capture_output=True,
                timeout=30,
                env=dict(os.environ, DI_PYTHON=sys.executable, DI_CAP_TEST="test-only-secret"),
                cwd=Path(__file__).resolve().parents[1],
            )
            self.assertEqual(proc.returncode, expected, proc.stderr)
            self.assertNotIn("test-only-secret", proc.stdout + proc.stderr)
            return json.loads(proc.stdout) if proc.stdout else None

        with tempfile.TemporaryDirectory() as dest, LocalBackend("alpha") as fake:
            common = [
                "run",
                "--base-url",
                fake.base_url,
                "--key-env",
                "DI_CAP_TEST",
                "--model",
                "demo",
                "--pool",
                "a",
                "--hardware",
                "sim",
                "--source",
                "simulation",
                "--rates",
                "25,50",
                "--requests",
                "32",
                "--max-tokens",
                "4",
                "--tpot-ms",
                "200",
                "--max-lag-ms",
                "300",
            ]
            a, b = Path(dest) / "healthy", Path(dest) / "fault"
            check(*common, "--config-id", "one", "--out", a)
            report = json.loads((a / "report.json").read_text())
            self.assertTrue(all(w["prefix_mode"] == "unique" for w in report["windows"]))
            self.assertTrue(all(w["cached_tokens_total"] is None for w in report["windows"]))
            self.assertTrue(all(w["met"] == 32 for w in report["windows"]))
            self.assertGreater(report["capacity"][0]["verified_goodput_rps"], 0)
            self.assertTrue(fake.authorization_seen)
            samples = a / "samples.jsonl"
            for private in ("test-only-secret", fake.base_url, "alpha", "messages", "headers"):
                self.assertNotIn(private, samples.read_text())
            replay = Path(dest) / "replay.json"
            check("report", samples, "--out", replay, "--tpot-ms", "200", "--max-lag-ms", "300")
            self.assertEqual(json.loads(replay.read_text()), report)
            self.assertEqual(check("compare", a / "report.json", replay)["status"], "pass")
            fake.update(interrupt=True)
            check(*common, "--config-id", "two", "--out", b)
            fault = json.loads((b / "report.json").read_text())
            combined = report["windows"] + fault["windows"]
            self.assertEqual(len({w["prefix_id"] for w in combined}), 4)
            self.assertEqual(
                [w["plan_id"] for w in report["windows"]],
                [w["plan_id"] for w in fault["windows"]],
            )
            self.assertTrue(all(w["counts"]["interrupted"] == 32 for w in fault["windows"]))
            self.assertEqual(
                check("compare", a / "report.json", b / "report.json", expected=1)["status"],
                "regression",
            )
            check("compare", b / "report.json", a / "report.json", expected=2)
            self.assertEqual(fake.requests, 128)
