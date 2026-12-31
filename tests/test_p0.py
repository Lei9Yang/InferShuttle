"""Public contracts for the P0 runner and evaluator. Does not start a GPU process."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import fetch, report, service, summary, tp, workload
from infer.config import load


class MetricsTests(unittest.TestCase):
    def test_percentiles_and_rank_max_first(self):
        self.assertEqual(summary.percentiles([3, 1, 2]), [2, 2.9, 2.98])
        rows = []
        for t in range(2):
            for rank in range(4):
                rows.append(
                    dict(
                        rank=rank,
                        trial=t,
                        calls=64,
                        exact=True,
                        gpu_us=12 if rank == t else 1,
                        wall_us=13,
                    )
                )
        self.assertEqual(summary.verify_rank_trials(rows, 2)["gpu"], [12, 12])
        for bad in (rows[:-1], rows + [rows[-1]], [{**rows[0], "exact": False}, *rows[1:]]):
            with self.assertRaises(ValueError):
                summary.verify_rank_trials(bad, 2)

    def test_weighted_throughput_and_joint_slo(self):
        def sample(duration, ttft, tpot):
            b = dict(
                arm="native",
                clients=1,
                prompt=1024,
                limit=64,
                output_tps=64 / duration,
                seconds=duration,
            )
            r = dict(
                ok=True,
                output_tokens=64,
                ttft_ms=ttft,
                tpot_ms=tpot,
                latency_ms=ttft + 63 * tpot,
                response_hash="unique",
                second_event_gap_ms=tpot,
                content_events_us=[1000 * ttft, 1000 * (ttft + tpot)],
            )
            return b, [r]

        items = [sample(1, 100, 10), sample(2, 110, 7), sample(3, 90, 11)]
        x = summary.summarize_blocks(items)
        self.assertEqual(x["output_tps"], 32)
        self.assertEqual(x["rps"], 0.5)
        self.assertEqual(x["goodput_rps"], 1 / 6)
        self.assertEqual(x["events_ne_tokens"], 3)
        rates = list(summary.goodput_curve(items))
        self.assertEqual(len(rates), 20)
        self.assertEqual(
            next(
                z["pass_count"]
                for z in rates
                if z["ttft_limit_ms"] == 100 and z["tpot_limit_ms"] == 10
            ),
            1,
        )

    def test_stream_ignores_non_content_and_uses_actual_token_count(self):
        def data(payload):
            return ("data: " + json.dumps(payload) + "\n").encode()

        stream = [
            data({"choices": [{"delta": {"role": "assistant"}}]}),
            data({"choices": [{"delta": {"content": "one "}}]}),
            data({"choices": [{"delta": {"content": "two three"}}]}),
            data({"choices": [{"delta": {}, "finish_reason": "length"}]}),
            data({"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 3}}),
            b"data: [DONE]\n",
        ]
        with patch.object(
            workload.time,
            "perf_counter_ns",
            side_effect=[n * 1000000 for n in [1, 4, 10, 12, 15, 16]],
        ):
            result = workload.parse_events(stream, 0)
        self.assertEqual(result["content_events_us"], [4000, 10000])
        self.assertEqual(result["tpot_ms"], 3)
        self.assertEqual(result["second_event_gap_ms"], 6)
        self.assertEqual(result["ttft_ms"], 4)
        with self.assertRaisesRegex(RuntimeError, "missing_done"):
            workload.parse_events(stream[:-1], 0)
        with self.assertRaisesRegex(RuntimeError, "missing_usage"):
            workload.parse_events(stream[:-2] + stream[-1:], 0)
        with self.assertRaisesRegex(RuntimeError, "stream_error"):
            workload.parse_events([data({"error": {"message": "bad"}})], 0)

    def test_report_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            page = root / "index.html"
            page.write_text("hello")
            (root / "SHA256SUMS").write_text(summary.hash_manifest(root, [page]))
            report.check_manifest(root)
            page.write_text("changed")
            with self.assertRaises(ValueError):
                report.check_manifest(root)

    def test_rejects_fallback_and_missing_capture(self):
        info = {
            "dispatch": [{"rank": rank, "dispatch": {"pynccl_comm": 4}} for rank in range(4)],
            "graph_capture": True,
        }
        with self.assertRaises(ValueError):
            summary.check_tp(info, "graph-flashinfer")
        with self.assertRaises(ValueError):
            summary.check_tp(info, "eager-nccl")
        info["dispatch"][2]["dispatch"]["fi_pcie_ipc_ar_comm"] = 5
        with self.assertRaises(ValueError):
            summary.check_tp(info, "graph-flashinfer")


class PlanTests(unittest.TestCase):
    def test_scoped_results_and_continuation(self):
        cfg = {"run": "pd2", "overrides": {"native-1": "pd"}}
        fetched = fetch.selected(
            "prefill", cfg, ["native-1", "pipeline-1", "graph-push-1"], False
        )
        self.assertEqual(
            fetched["pd/native-1/evidence.json"], "pd/prefill/native-1/evidence.json"
        )
        self.assertIn("pd2/pipeline-1/metrics.json", fetched)
        self.assertEqual(len(fetched), 6)
        with self.assertRaises(ValueError):
            fetch.selected("decode", {"run": "../bad"}, ["int8-1"], True)
        with self.assertRaises(ValueError):
            fetch.selected("tp", {}, ["nonexistent-1"], False)

    def test_order_and_pairing(self):
        modes = summary.PD
        s = list(tp.matrix(modes, [1, 2, 3]))
        self.assertEqual(len(s), 18)
        self.assertEqual([name for r, name in s if r == 2], list(reversed(modes)))
        for rep in [1, 2, 3]:
            self.assertEqual({m for r, m in s if r == rep}, set(modes))
            self.assertEqual(len(set(workload.block_order(rep, [1, 4, 8], [128, 1024]))), 6)

    def test_fixed_capacity_and_dp2(self):
        cfg = load()
        for arm in summary.PD:
            for role in ("decode", "prefill"):
                args = argparse.Namespace(
                    arm=arm,
                    gpus="0",
                    role=role,
                    device="bond0",
                    namespace="test",
                    timeout=600,
                    host="192.0.2.11",
                    etcd="http://127.0.0.1:2379",
                )
                plans = service.plan(cfg, args, Path("/tmp/not-started"))
                self.assertEqual("frontend" in plans, role == "decode")
                cmd, env = plans[role]
                self.assertEqual(cmd.count("--kv-cache-memory-bytes"), 1)
                self.assertEqual(cmd[cmd.index("--kv-cache-memory-bytes") + 1], str(2**31))
                self.assertIn("--enforce-eager", cmd)
                self.assertEqual(env["DYN_NAMESPACE"], "test")
                self.assertEqual("--kv-transfer-config" in cmd, arm != "dp2")
                self.assertEqual("--disaggregation-mode" in cmd, arm != "dp2")
                if arm.startswith("int8"):
                    kv = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                    self.assertEqual(
                        kv["kv_connector_extra_config"]["di_chunk_blocks"],
                        1 if arm == "int8" else 65536,
                    )

    def test_tp_execution_modes(self):
        cfg = load()
        for arm in tp.ARMS:
            args = argparse.Namespace(arm=arm, role="tp", gpus="0,1,2,3")
            cmd, env = service.plan(cfg, args, Path("/tmp/not-started"))["worker"]
            self.assertEqual("--enforce-eager" in cmd, arm.startswith("eager"))
            self.assertEqual("--compilation-config" in cmd, arm.startswith("graph"))
            self.assertEqual(
                env.get("NCCL_P2P_LEVEL"), None if arm.endswith("default") else "PHB"
            )
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "4")


if __name__ == "__main__":
    unittest.main()
