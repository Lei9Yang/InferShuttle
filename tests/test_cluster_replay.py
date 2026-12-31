"""Small synthetic contracts for the benchmark and offline audit. Never published as trials."""

import hashlib
import json
import os
import re
import unittest
from unittest.mock import patch

from agent_kv.cluster import ClusterKV
from agent_kv.cluster.directory import Directory
from agent_kv.cluster.worker import ClusterReceiver
from benchmarks.cluster_kv.experiment import schedule
from benchmarks.cluster_kv.measure import counters, diff, reconciled, stable
from benchmarks.cluster_kv.report import evaluate
from benchmarks.cluster_kv.trial import CASES, episode
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL, TOKENIZER_SHA


class Harness(ClusterKV):
    def __init__(self, fail=False):
        self.failure = fail
        self.held = [set(), set()]
        self.receipts = {}
        self.events = []
        self.transfers = counters("", 17)
        key = os.urandom(32)
        self.dir = Directory(2, self.rank, key)
        self.rx = ClusterReceiver(key)

    def rank(self, i, action, **kw):
        if action == "receipt":
            return self.receipts.get((i, kw["request"]), {"found": False})
        if action == "release":
            self.held[i].discard(kw["lease"])
            return {"released": True}
        if action == "health":
            return dict(
                rank=i,
                reachable=True,
                leases=len(self.held[i]),
                writing=0,
                releases=0,
                renewals=0,
                slots=211,
            )
        alive = kw["lease"] in self.held[i]
        return dict(
            alive=alive,
            renewed=alive and action == "renew",
            resident=int(alive),
            usable=int(alive),
        )

    def call(self, action, **kw):
        self.dir.flush()
        return getattr(self.dir, action)(**kw)

    def metrics(self):
        return [item.copy() for item in self.transfers]

    def sleep(self, delay):
        if delay >= 1:
            for holds in self.held:
                holds.clear()

    def send(self, ticket, rank, messages, limit, returned):
        rank = rank or 0
        body, _ = ticket.direct()
        turn = self.rx.extract(dict(sampling_options=body, nvext=body["nvext"]))
        if turn.retain:
            self.held[rank].add(turn.retain)
        ready = 2 if turn.retain else 0
        ref = ticket.request[:16]
        ident = hashlib.sha256(ticket.request.encode()).hexdigest()[:16]
        load = int(ticket.index == 2)
        self.transfers[rank]["remote_deliver"] += load
        self.transfers[1 - rank]["source_write"] += load
        self.receipts[rank, ticket.request] = dict(
            rank=rank,
            boot=str(rank),
            lease=turn.retain,
            found=True,
            resident=ready,
            usable=ready,
            remaining_s=30.0,
            writing=0,
            ref=ref,
            loaded=load,
            promoted=load,
            fetch=load,
            skipped=0,
        )
        self.events.extend(
            [
                dict(
                    event="bridge",
                    request=ident,
                    session_forwarded=True,
                    index=ticket.index,
                    actions=[item["action_type"] for item in turn.actions()],
                ),
                dict(
                    event="prefill",
                    prompt=192,
                    ref=ref,
                    gpu=0,
                    cpu=load * 64,
                    computed=192 - load * 64,
                ),
            ]
        )
        content = messages[1]["content"]
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
        else:
            result = {"next_job": re.search(r"job_\d+", content)[0]}
        text = ""
        call = None
        if "verdict" in result:
            text = re.search(r"T\d+", content)[0] + " " + result["verdict"]
        elif not self.failure:
            call = dict(name="lookup_test", arguments={"job": result["next_job"]})
        return dict(
            request=ident,
            prompt=192,
            output=12,
            ttft_ms=1,
            return_ttft_ms=2,
            elapsed_ms=3,
            messages_hash=hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
            text=text,
            call=call,
        )


class Replay(unittest.TestCase):
    def fixture(self, cases=CASES, fail=False):
        h = Harness(fail)
        before = h.metrics()
        with patch("benchmarks.cluster_kv.trial.time.sleep", side_effect=h.sleep):
            episodes = [episode(h, h, [""] * 3, c, r, m, 0) for c, r, m in schedule(cases, 2)]
        return dict(
            config=dict(
                cases=cases,
                rounds=2,
                noise=3,
                block=64,
                block_bytes=BLOCK_BYTES,
                model=MODEL,
                tokenizer_sha256=TOKENIZER_SHA,
                engines=h.health()["ranks"],
            ),
            episodes=episodes,
            events=h.events,
            totals=dict(before=before, after=h.metrics(), final=stable(h)),
        )

    def test_matrix_including_rollback_renewal_and_expiry(self):
        out = evaluate(self.fixture())
        totals = json.loads(out["summary.json"])
        self.assertEqual(totals["ok"], len(CASES) * 2 * 3)
        self.assertEqual(totals["requests"], totals["measured_bridge_ids"])
        self.assertGreater(totals["handoffs"], 0)
        self.assertEqual(totals["verified_switches"], 18)
        self.assertEqual(len(out["summary.csv"].splitlines()), len(CASES) * 3 + 1)

    def test_trace_viewer_uses_measured_rows_and_excludes_tool_payloads(self):
        from benchmarks.cluster_kv.explore import compact

        data = self.fixture()
        data["config"].update(proxy=True, pool_slots=256)
        for engine in data["config"]["engines"]:
            engine.update(quota=126)
        traces = compact(data)
        self.assertEqual(len(traces["sessions"]), len(CASES) * 6)
        for session in traces["sessions"]:
            self.assertTrue(session["run"] > 0)
            self.assertEqual(session["closed"], [0, 0])
            for row in session["rows"]:
                self.assertFalse(
                    set(row) & {"call", "text", "lease", "request", "handle", "boot", "expected"}
                )
                self.assertEqual(row["gpu"] + row["cpu"] + row["computed"], row["prompt"])

    def test_invalid_tools_are_counted_and_never_dispatched(self):
        data = self.fixture(["switch"], True)
        result = evaluate(data)
        self.assertEqual(json.loads(result["summary.json"])["ok"], 0)
        self.assertTrue(all(not e["executed"] for e in data["episodes"]))

    def test_tampered_token_counts_and_rank_receipts(self):
        for category in ("computed", "ref", "lease", "no_delivery", "history"):
            data = self.fixture(["switch"])
            if category == "computed":
                data["events"][1]["computed"] += 1
            elif category == "ref":
                data["events"][1]["ref"] = "unrelated"
            elif category == "no_delivery":
                data["totals"]["after"][0]["remote_deliver"] = 0
            elif category == "history":
                data["episodes"][1]["rows"][-1]["messages_hash"] = "changed"
            else:
                data["episodes"][0]["final"]["leases"][1] = 1
            with self.subTest(category=category), self.assertRaises(ValueError):
                evaluate(data)

    def test_concurrent_crossing_and_isolated_cancellation(self):
        import threading

        from benchmarks.cluster_kv import duplex

        h = Harness()
        send = h.send
        crossing = threading.Barrier(2)

        def together(ticket, *args):
            if ticket.index == 2:
                crossing.wait(4)
            return send(ticket, *args)

        with patch.object(h, "send", side_effect=together):
            episodes = [duplex.play(h, h, ["", ""], i, lambda: None, settle=0) for i in (1, 2)]
        data = dict(
            config=dict(
                rounds=2,
                model=MODEL,
                tokenizer_sha256=TOKENIZER_SHA,
                block=64,
                block_bytes=BLOCK_BYTES,
                profile=dict(
                    gpus=[0, 1], pool_slots=0, opportunistic_query=False, lease_fetch=True
                ),
            ),
            events=h.events,
            episodes=episodes,
            totals=dict(after=h.metrics(), final=stable(h)),
        )
        self.assertEqual(len(duplex.evaluate(data).splitlines()), 3)
        first = episodes[0]
        first["after_cancel"]["leases"].reverse()
        with self.assertRaisesRegex(ValueError, "wrong lease after cancel"):
            duplex.evaluate(data)
        first["after_cancel"]["leases"].reverse()
        first["rows"][6]["end_ms"] = 0
        with self.assertRaisesRegex(ValueError, "did not overlap"):
            duplex.evaluate(data)

    def test_ab_matches_every_pinned_history_and_reports_differences(self):
        from benchmarks.cluster_kv.compare import matched, summarize

        a, b = self.fixture(), self.fixture()
        b["config"]["lease_fetch"] = True
        for ep in b["episodes"]:
            if ep["case"] == "pressure":
                ep["rows"][-1]["return_ttft_ms"] = 1.5
        pairs = matched("fixture", a, b)
        self.assertEqual(len(pairs), 6 * (1 + 1 + 3 + 3 + 1 + 1))
        groups = summarize(pairs)
        self.assertFalse(any(r["case"] == "auto" for r in groups))
        for r in groups:
            self.assertEqual(r["n"], 2)
            if r["case"] == "pressure":
                self.assertEqual((r["faster"], r["reduction_pct"]), (2, 25))
            else:
                self.assertEqual(r["saved_ms"], 0)
        b["config"]["proxy"] = True
        with self.assertRaisesRegex(ValueError, "different serving"):
            matched("fixture", a, b)
        del b["config"]["proxy"]
        b["episodes"][1]["rows"][0]["messages_hash"] = "not-matched"
        with self.assertRaisesRegex(ValueError, "different prompts"):
            matched("fixture", a, b)

    def test_audit_separates_hints_from_confirmed_traffic(self):
        data = self.fixture(["pressure"])
        ep = next(e for e in data["episodes"] if e["repeat"] == 1 and e["mode"] == "reserve")
        r = ep["rows"][-1]
        r["lease_fetch"] = 1
        with self.assertRaisesRegex(ValueError, "invalid lease fetch"):
            evaluate(data)
        data["config"]["lease_fetch"] = True
        result = json.loads(evaluate(data)["summary.json"])
        self.assertEqual((result["lease_fetches"], result["lease_fetch_pages"]), (1, 1))
        r["fetch"] = 2
        with self.assertRaisesRegex(ValueError, "invalid lease fetch"):
            evaluate(data)
        r["lease_fetch"] = 2
        with self.assertRaisesRegex(ValueError, "bad prefix"):
            evaluate(data)

    def test_counters_are_directional_and_worker_scoped(self):
        samples = [
            'vllm:kvcr_transfer_blocks_total{operation="source_write",worker_id="0011",engine="1"} 4',
            'vllm:kvcr_transfer_blocks_total{engine="0",worker_id="11",operation="remote_deliver"} 4',
            'vllm:kvcr_transfer_blocks_total{operation="source_write",worker_id="12",engine="0"} 99',
            'vllm:kvcr_transfer_blocks_total{engine="0",worker_id="11",operation="local_deliver"} 50',
        ]
        base = counters("", 17)
        values = diff(base, counters("\n".join(samples), 17))
        self.assertTrue(reconciled(values))
        self.assertEqual([r["remote_deliver"] for r in values], [4, 0])
        self.assertEqual([r["source_write"] for r in values], [0, 4])
        samples.append(
            'vllm:kvcr_duration_seconds_count{engine="0",worker_id="11",result="partial"} 1'
        )
        self.assertFalse(reconciled(diff(base, counters("\n".join(samples), 17))))
