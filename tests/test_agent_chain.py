import json
import unittest
from unittest.mock import patch

from benchmarks.agent_kv import chain
from benchmarks.agent_kv.chain_report import audit_chain, audit_task, summary
from benchmarks.agent_kv.http_audit import audit_http, verified_requests
from benchmarks.pressure.serve import MODEL


def replay_step(repeat=0, mode="reserve", wrong=None, cold=False, persistent=False):
    task, jobs, _ = chain.setup(821641 + repeat, "padding")
    history = []
    bridge = []
    wrong_once = False

    def invoke(cfg, key, token, turn, messages, limit, returned):
        nonlocal wrong_once
        history.append(messages.copy())
        tool = None
        text = ""
        if limit > 16:
            stage = turn.index - 1
            reject = stage == wrong and (not wrong_once or persistent)
            wrong_once = wrong_once or reject
            if stage < 3:
                job = "wrong" if reject else jobs[stage]
                tool = {"name": "lookup_test", "arguments": {"job": job}}
                text = "<tool_call>" + json.dumps(tool) + "</tool_call>"
            else:
                text = "T00000 PASS" if reject else task.answer
        actions = [a["action_type"] for a in turn.actions()]
        bridge.append(dict(index=turn.index, actions=actions))
        return dict(
            text=text,
            call=tool,
            elapsed_ms=1e-10,
            ttft_ms=1e-11,
            return_ttft_ms=2e-10,
            output=8,
            prompt=136,
            messages_hash=json.dumps(messages),
            deployment="cluster-b",
        ), "id"

    with patch.object(chain, "issue", invoke):
        rows = chain.episode(
            None, None, None, repeat, mode, ["padding", "other"], cold_retry=cold
        )
    for i, (r, b) in enumerate(zip(rows, bridge, strict=True)):
        r.update(
            **b,
            gpu=0,
            cpu=0,
            computed=136,
            leases=int(mode != "plain" and r["stage"] != 3 and i < len(rows) - 1),
        )
    return rows, history


def gpu_fixture():
    receipts = []
    events = []
    for i in (-1, 0):
        rows, _ = replay_step(i, "plain")
        for r in rows:
            ref = str(len(receipts))
            r["request"] = ref
            events.append(
                dict(
                    event="bridge",
                    request=ref,
                    session_forwarded=True,
                    actions=r.pop("actions"),
                    index=r.pop("index"),
                )
            )
            events.append(
                dict(
                    event="prefill",
                    ref=ref,
                    prompt=r["prompt"],
                    cpu=r.pop("cpu"),
                    gpu=r.pop("gpu"),
                    computed=r.pop("computed"),
                )
            )
            del r["leases"]
            receipts.append(r)
    return dict(
        config=dict(
            backend="gpu",
            model=MODEL,
            gpu_blocks=136,
            cpu_bytes=0,
            chain=True,
            reserve_fraction=0.6,
            repeats=1,
        ),
        receipts=receipts,
        events=events,
    )


class Chain(unittest.TestCase):
    def test_message_history_and_renewal(self):
        task, jobs, initial = chain.setup(821641, "padding")
        for mode in ("plain", "lease", "reserve"):
            rows, hist = replay_step(mode=mode)
            self.assertEqual(len(rows), 10)
            self.assertEqual(initial, hist[0])
            self.assertEqual(len(set(jobs)), 3)
            for i in range(3):
                assistant, reply = hist[(i + 1) * 3][-2:]
                call = assistant["tool_calls"][0]
                self.assertEqual(call["id"], reply["tool_call_id"])
                self.assertEqual(json.loads(call["function"]["arguments"]), {"job": jobs[i]})
                expected = {"next_job": jobs[i + 1]} if i < 2 else {"verdict": task.verdict}
                self.assertEqual(json.loads(reply["content"]), expected)
            row = audit_task(rows, "native", 9437184)
            self.assertEqual(row["task_ok"], 1)
            self.assertEqual(row["valid_calls"], 3)
            self.assertEqual(summary([row], [row])["episode_change_pct"], 0)

    def test_bad_invocation_stops_and_releases(self):
        for stage in range(3):
            rows, _ = replay_step(wrong=stage)
            self.assertEqual(rows[-1]["phase"], "cleanup")
            self.assertEqual(rows[-1]["actions"], ["cpu.release"])
            r = audit_task(rows, "int8", 4792320)
            self.assertEqual((r["valid_calls"], r["task_ok"]), (stage, 0))
            self.assertIsNone(summary([r], [r])["episode_ms_p95"])
            rows[-2]["ok"] = True
            with self.assertRaisesRegex(ValueError, "invalid tool"):
                audit_task(rows, "int8", 4792320)

    def test_missing_control_or_invalid_index(self):
        for field, value in [("index", 5), ("actions", []), ("leases", 0)]:
            rows, _ = replay_step()
            rows[3][field] = value
            with self.assertRaisesRegex(ValueError, "chain"):
                audit_task(rows, "native", 9437184)

    def test_join_and_filter_warmup(self):
        run = gpu_fixture()
        (trial,) = audit_chain(run)
        self.assertEqual(trial["repeat"], 1)
        self.assertEqual(trial["task_ok"], 1)
        with self.assertRaisesRegex(ValueError, "chain_report"):
            audit_http(run)
        run["events"][0]["session_forwarded"] = False
        with self.assertRaisesRegex(ValueError, "not forwarded"):
            verified_requests(run)
        run = gpu_fixture()
        run["events"][1].update(cpu=64, computed=72)
        with self.assertRaisesRegex(ValueError, "DMA"):
            verified_requests(run)
        run = gpu_fixture()
        del run["events"][-1]
        with self.assertRaisesRegex(ValueError, "missing HTTP"):
            audit_chain(run)

    def test_cold_retry_preserves_messages_and_limits_tools(self):
        for mode in ("plain", "lease", "reserve"):
            for stage in (1, 2, 3):
                rows, hist = replay_step(mode=mode, wrong=stage, cold=True)
                res = audit_task(rows, "int8", 4792320, cold_retry=True)
                self.assertEqual(
                    (res["attempted"], res["task_ok"], res["valid_calls"]), (11, 1, 3)
                )
                self.assertEqual(hist[stage * 3], hist[stage * 3 + 1])
                rows[stage * 3 + 1].update(cpu=64, computed=72)
                with self.assertRaisesRegex(ValueError, "reused KV"):
                    audit_task(rows, "int8", 4792320, cold_retry=True)

    def test_retry_is_bounded_and_does_not_know_verdict(self):
        for stage in (1, 2, 3):
            rows, _ = replay_step(wrong=stage, cold=True, persistent=True)
            result = audit_task(rows, "int8", 4792320, cold_retry=True)
            self.assertEqual(result["task_ok"], 0)
            self.assertEqual(sum(bool(r.get("cold_retry")) for r in rows), 1)
        for verdict in ("PASS", "FAIL"):
            self.assertIsNone(chain.violation(dict(text="T10000 " + verdict), 3, "T10000", None))
        self.assertIsNotNone(chain.violation(dict(text="T99999 PASS"), 3, "T10000", None))

    def test_recovery_comparison_counts_the_failed_response(self):
        from benchmarks.agent_kv import recovery_report

        def sample(wrong, cold, backend):
            rows, _ = replay_step(wrong=wrong, cold=cold)
            return dict(
                config=dict(backend=backend, cold_retry=cold),
                receipts=rows,
                entries={("reserve", 1): audit_task(rows, backend, 4792320, cold_retry=cold)},
            )

        base = sample(1, False, "int8")
        exact = sample(None, False, "native")
        recovery = sample(1, True, "int8")
        from pathlib import Path

        with (
            patch.object(recovery_report, "restore", side_effect=[base, exact, recovery]),
            patch.object(recovery_report, "indexed", lambda run: run["entries"]),
        ):
            rows = recovery_report.trials(Path("unused"))
        self.assertEqual((rows[0]["calls"], rows[0]["valid_calls"]), (4, 3))
        out = recovery_report.summary(rows, "reserve")
        self.assertEqual((out["before_ok"], out["task_ok"], out["rescued"]), (0, 1, 1))
        self.assertEqual(out["rejected_as_before"], 1)
        self.assertIsNone(out["matched_change_pct"])
