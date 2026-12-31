"""Dynamo decides all placements. No GPU, worker or sticky session headers in these tests."""

import csv
import hashlib
import io
import json
import secrets
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agent_kv.cluster import Ticket
from agent_kv.cluster.directory import Directory
from agent_kv.cluster.worker import ClusterReceiver
from benchmarks.cluster_kv import natural, natural_report
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA
from tests.test_cluster_replay import Harness


class NaturalPlacement(unittest.TestCase):
    def test_every_wire_request_omits_placement_and_affinity(self):
        key = secrets.token_bytes(32)
        directory = Directory(2, None, key)
        handle = directory.open("t", "test", mode="reserve")["handle"]
        t = Ticket(**directory.begin(handle, "", expect_tool=True))
        # Even unexpected headers on the original SDK ticket must not propagate.
        t.options["extra_body"]["extra_headers"]["x-dynamo-dp-rank"] = "1"
        t.options["extra_headers"]["x-dynamo-worker-instance-id"] = "123"
        with patch.object(natural, "issue_sse", side_effect=lambda *a, **kw: ({}, None)) as post:
            for gateway in (None, dict(port=8080, model="m", token="test", deployment="deploy")):
                endpoint = SimpleNamespace(node={"port": 8000}, model="model", proxy=gateway)
                for ticket in (t, None):
                    out = natural.issue(endpoint, ticket, "t", [], 12, 0)
                    options = post.call_args.args[3]
                    body = options["extra_body"]
                    self.assertEqual(options["extra_headers"], {})
                    self.assertNotIn("extra_headers", body)
                    self.assertEqual(set(body["nvext"]), {"cache_salt"})
                    self.assertEqual("vllm_xargs" in body, ticket is not None)
                    self.assertEqual(out["routing_headers"], [])
                    if ticket:
                        turn = ClusterReceiver(key).extract(
                            dict(sampling_options=body, nvext=body["nvext"])
                        )
                        self.assertEqual(turn.request_id, ticket.request)

    def test_supplemental_reads_can_be_declined_per_session(self):
        def fake(rank, action, **kw):
            if action == "receipt":
                if rank != 0:
                    return {"found": False}
                return dict(
                    rank=rank,
                    found=True,
                    usable=1,
                    boot="b",
                    writing=0,
                    lease="di.reserve." + kw["request"],
                    remaining_s=60,
                )
            self.assertEqual(action, "offer")
            return dict(rank=rank, boot="b", hashes=[13], remaining_s=60)

        directory = Directory(2, fake, secrets.token_bytes(32))
        with self.assertRaises(ValueError):
            directory.open("t", "invalid", allow_fetch="false")
        for enabled in (True, False):
            item = directory.open("t", str(enabled), allow_fetch=enabled, mode="reserve")
            handle = item["handle"]
            first = directory.begin(handle, "", expect_tool=True)["request"]
            self.assertTrue(directory.finish(handle, first, ["a"])["acquired"])
            second = directory.begin(handle, first, ["a"])["request"]
            offered = directory.offer("offer", sid=item["sid"], request=second)
            self.assertEqual(bool(offered), enabled)

    def test_every_mode_order_per_six_repeats(self):
        trials = list(natural.schedule(list(natural.GAPS), 6))
        for case in natural.GAPS:
            actual = {tuple(m for c, r, m in trials if c == case and r == n) for n in range(1, 7)}
            self.assertEqual(actual, set(natural.MODES))


class Observations(unittest.TestCase):
    def fixture(self, cases=("quiet", "serial3", "waves6", "busy")):
        # Synthetic unpinned records, never used in the published measurements.
        h = Harness()
        endpoint = SimpleNamespace(node={"port": 8000}, model="m", proxy=None, metrics=h.metrics)
        episodes = []
        before = h.metrics()
        for case, n, arm in natural.schedule(cases, 1):
            task = natural.Task.make(756310 + n, "A")

            def wire(
                port,
                model,
                request_id,
                options,
                messages,
                limit,
                started,
                *,
                task=task,
                case=case,
                arm=arm,
                **kw,
            ):
                body = options["extra_body"]
                turn = h.rx.extract(dict(sampling_options=body, nvext=body["nvext"]))
                rid = hashlib.sha256(request_id.encode()).hexdigest()[:16]
                ref = request_id[:16]
                ret = messages[-1]["role"] == "tool"
                rank = int(ret and case != "quiet" and arm != "reserve")
                prompt = (
                    512
                    if ret
                    else 384
                    if limit == 64
                    else (223 if "x" * 200 not in messages[1]["content"] else 255)
                )
                load = int(rank and arm == "agent")
                gpu = 64 if ret and not rank else 0
                meta = dict(
                    rank=rank,
                    ref=ref,
                    loaded=load,
                    promoted=load,
                    fetch=load,
                    lease_fetch=load,
                    skipped=0,
                )
                if turn:
                    if turn.retain:
                        h.held[rank].add(turn.retain)
                    h.receipts[rank, request_id] = dict(
                        **meta,
                        boot=str(rank),
                        lease=turn.retain,
                        found=True,
                        resident=int(not ret),
                        usable=int(not ret),
                        remaining_s=55,
                        writing=0,
                    )
                    h.events.append(
                        dict(
                            event="bridge",
                            request=rid,
                            index=turn.index,
                            session_forwarded=False,
                            actions=[] if ret else ["cpu.retain"],
                        )
                    )
                h.events.extend(
                    [
                        dict(event="route", managed=bool(turn), **meta),
                        dict(
                            event="prefill",
                            ref=ref,
                            prompt=prompt,
                            gpu=gpu,
                            cpu=64 * load,
                            computed=prompt - gpu - 64 * load,
                        ),
                    ]
                )
                if load:
                    h.transfers[0]["source_write"] += 1
                    h.transfers[1]["remote_deliver"] += 1
                http_start = time.monotonic()
                time.sleep(0.001)
                return dict(
                    request=rid,
                    output=12,
                    call=None if ret else task.call,
                    text=task.answer if ret else "",
                    prompt=prompt,
                    ttft_ms=0.1,
                    elapsed_ms=(time.monotonic() - http_start) * 1000,
                    return_ttft_ms=(http_start - started) * 1000 + 0.1,
                    messages_hash=hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
                ), None

            with patch.object(natural, "issue_sse", side_effect=wire):
                episodes.append(natural.play(endpoint, h, ["", "x" * 320], case, n, arm, 0))
        return dict(
            config=dict(
                cases=cases,
                rounds=1,
                settle=0,
                model=MODEL,
                block=64,
                block_bytes=BLOCK_BYTES,
                tokenizer_sha256=TOKENIZER_SHA,
                policy="kvcr",
                engines=[dict(rank=0), dict(rank=1)],
                lease_fetch=True,
            ),
            episodes=episodes,
            events=h.events,
            totals=dict(before=before, after=h.metrics(), final=natural.stable(h)),
        )

    def test_unpinned_mixed_placements_are_all_included(self):
        report = natural_report.evaluate(self.fixture())
        totals = json.loads(report["totals.json"])
        self.assertEqual(totals["episodes"], 12)
        self.assertEqual(totals["verified_supplement"], 3)
        self.assertEqual(totals["switched"], 6)
        for r in csv.DictReader(io.StringIO(report["episodes.csv"])):
            segments = sum(
                float(r[k])
                for k in ("open_ms", "first_begin_ms", "first_commit_ms", "begin_ms", "commit_ms")
            )
            self.assertAlmostEqual(
                float(r["control_ms"]), 0 if r["arm"] == "native" else segments, places=4
            )
            self.assertLess(float(r["control_ms"]), float(r["task_ms"]))
        self.assertEqual(len(report["pairs.csv"].splitlines()), 13)
        quiet = json.loads(natural_report.evaluate(self.fixture(["quiet"]))["totals.json"])
        self.assertEqual(quiet["switched"], 0)

    def test_heavy_background_never_pins_and_all_paths_count(self):
        report = natural_report.evaluate(self.fixture(["waves56"]))
        totals = json.loads(report["totals.json"])
        self.assertEqual(totals["requests"], 3 * (2 + 56))
        self.assertEqual(totals["controls"], 4)
        paths = list(csv.DictReader(io.StringIO(report["pathways.csv"])))
        self.assertEqual(sum(int(row["n"]) for row in paths), 3)
        self.assertEqual(
            {(r["placement"], r["path"]) for r in paths},
            {("same", "gpu"), ("cross", "recompute"), ("cross", "peer_lease")},
        )

    def test_late_tool_completion_is_outside_return_ttft(self):
        data = self.fixture(["lagged"])
        report = natural_report.evaluate(data)
        rows = list(csv.DictReader(io.StringIO(report["episodes.csv"])))
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertGreater(float(r["return_delay_ms"]), 150)
            self.assertGreater(float(r["task_ms"]) - float(r["ms"]), 240)
            # Short fixture responses have ended before the tool completes. Do not
            # infer overlap from the scenario name.
            self.assertEqual(int(r["overlapping"]), 0)

    def test_path_requires_proof_and_separates_local_cache(self):
        row = dict(
            verified_pages=0,
            prompt=768,
            cpu=704,
            gpu=0,
            computed=64,
            lease_fetch=11,
            promoted=11,
        )
        self.assertEqual(natural_report.path(row), "secondary_unattributed")
        row["promoted"] = row["lease_fetch"] = 0
        self.assertEqual(natural_report.path(row), "primary")
        row.update(cpu=640, gpu=64)
        self.assertEqual(natural_report.path(row), "gpu_and_primary")

    def test_capacity_never_inferred_from_automatic_budget(self):
        cfg = dict(block=64, gpu_blocks=136)
        rows = [
            dict(rank=i, kv_tokens=8704, max_sequence_length=8384, max_length_concurrency=1.04)
            for i in range(2)
        ]
        natural_report.check_capacity(rows, cfg)
        rows[1].update(kv_tokens=17408, max_length_concurrency=2.08)
        with self.assertRaises(ValueError):
            natural_report.check_capacity(rows, cfg)
        cfg["gpu_blocks"] = 0
        natural_report.check_capacity(rows, cfg)
        rows[0]["max_length_concurrency"] = 4
        with self.assertRaises(ValueError):
            natural_report.check_capacity(rows, cfg)

    def test_balanced_transfer_with_partial_result_is_not_strict_success(self):
        data = self.fixture(["serial3"])
        after = data["episodes"][-1]["after"]
        for rank in after:
            rank["errors"] = 1
        data["totals"]["after"] = after
        data["transport"] = dict(
            workers=1,
            episodes_at_start=5,
            episodes_at_end=5,
            by_rank=[
                dict(
                    source_write=r["source_write"],
                    remote_deliver=r["remote_deliver"],
                    partial=1,
                    failed=0,
                )
                for r in after
            ],
        )
        report = natural_report.evaluate(data)
        totals = json.loads(report["totals.json"])
        self.assertEqual(totals["aligned_supplement"], 1)
        self.assertEqual(totals["verified_supplement"], 0)
        self.assertFalse(totals["transport_reconciled"])
        self.assertEqual(totals["outcome_counts_by_rank"][0]["failed"], 0)
        self.assertIn("peer_lease_flagged", report["pathways.csv"])
        data["transport"]["by_rank"][0]["failed"] = 2
        with self.assertRaises(ValueError):
            natural_report.evaluate(data)

    def test_error_categories_are_observed_not_inferred(self):
        from benchmarks.cluster_kv.measure import counters

        sample = "\n".join(
            [
                'vllm:kvcr_duration_seconds_count{engine="0",worker_id="11",result="partial"} 3',
                'vllm:kvcr_duration_seconds_count{engine="1",worker_id="11",result="failed"} 1',
                'vllm:kvcr_duration_seconds_count{engine="1",worker_id="12",result="failed"} 9',
            ]
        )
        a = counters("", 17, breakdown=True)
        b = counters(sample, 17, breakdown=True)
        self.assertIsNone(natural_report.split_outcomes(counters("", 17), counters(sample, 17)))
        self.assertEqual(
            natural_report.split_outcomes(a, b),
            [dict(partial=3, failed=0), dict(partial=0, failed=1)],
        )
        b[0]["errors"] = 0
        with self.assertRaises(ValueError):
            natural_report.split_outcomes(a, b)

    def test_no_double_counting_of_control_or_concurrent_work(self):
        data = self.fixture(["waves6", "busy"])
        report = natural_report.evaluate(data)
        pairs = list(csv.DictReader(io.StringIO(report["pairs.csv"])))
        stages = list(csv.DictReader(io.StringIO(report["stages.csv"])))
        for p in pairs:
            part = [
                r for r in stages if all(p[k] == r[k] for k in ("case", "baseline", "treatment"))
            ]
            self.assertEqual(len(part), 10)
            self.assertEqual(sum(int(e["outside_control"]) for e in part), 4)
            actual = sum(float(r["saved_ms"]) for r in part)
            self.assertAlmostEqual(actual, float(p["task_saved_ms"]), places=4)
            predicted = (
                float(p["mean_saved_ms"])
                - float(p["outside_control_cost_ms"])
                - float(p["other_cost_ms"])
            )
            self.assertAlmostEqual(predicted, float(p["task_saved_ms"]), places=4)
        sample = data["episodes"][-1]
        self.assertEqual(sample["case"], "busy")
        batches = sample["blocks"][1:-1]
        self.assertEqual(len(batches), 2)
        self.assertAlmostEqual(
            natural_report.timing_parts(sample)["completed_batches"],
            sum(max(r["end_ms"] for r in b) - min(r["start_ms"] for r in b) for b in batches),
        )

    def test_full_task_can_get_slower_despite_an_earlier_token(self):
        sample = [
            dict(repeat=n, arm=arm, ms=ms, task_ms=task_ms, switched=False, computed=88)
            for n in range(1, 13)
            for arm, ms, task_ms in [("native", 100, 1200), ("agent", 80, 1250)]
        ]
        p = natural_report.compare("quiet", "native", "agent", sample)
        self.assertEqual((p["faster"], p["task_faster"]), (12, 0))
        self.assertEqual((p["low_ms"], p["high_ms"]), (20, 20))
        self.assertEqual((p["task_low_ms"], p["task_high_ms"]), (-50, -50))
        self.assertEqual(natural_report.interval(range(11)), (None, None))

    def test_bad_timing_or_uncounted_work_cannot_pass(self):
        for fault in ("gap", "overlap", "begin", "output"):
            data = self.fixture(["serial3"])
            ep = data["episodes"][-1]
            r = ep["blocks"][-1][0]
            if fault == "gap":
                data["config"]["settle"] = 60
            if fault == "overlap":
                ep["blocks"][1][0]["start_ms"] = 0
            if fault == "begin":
                r["begin_ms"] = r["return_ttft_ms"]
            if fault == "output":
                r["output"] = 99
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                natural_report.evaluate(data)

    def test_invalid_header_route_or_histories_cannot_pass(self):
        for fault in ("header", "receipt", "history", "hint", "session"):
            data = self.fixture(["quiet"])
            start = data["episodes"][-1]["blocks"][0][0]
            if fault == "header":
                start["routing_headers"] = ["x-dynamo-dp-rank"]
            if fault == "receipt":
                start["receipt"]["rank"] = 1
            if fault == "history":
                start["messages_hash"] = "different"
            if fault == "hint":
                next(e for e in data["events"] if e["event"] == "route")["lease_fetch"] = 1
            if fault == "session":
                next(e for e in data["events"] if e["event"] == "bridge")["session_forwarded"] = (
                    True
                )
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                natural_report.evaluate(data)
