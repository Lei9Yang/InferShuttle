"""Contract tests run without CUDA, SSH, model weights or LiteLLM."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infer.bench import bench, percentiles
from infer.client import read_stream
from infer.config import LOOPBACK, ROOT, load, parse_gpus, target_names
from infer.engine import check_startup_memory, cluster_plan, ensure_idle, kv_config
from infer.gateway import local_key, proxy_config, tunnel_command
from infer.kvcheck import counters, verify_transfer


class ConfigCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "configs").mkdir()
        shutil.copy(ROOT / "configs/lab.toml", self.root / "configs")
        clean_env = patch.dict(os.environ, {"DI_MODEL_PATH": ""})
        clean_env.start()
        self.addCleanup(clean_env.stop)
        self.cfg = load(self.root)

    def test_override_is_per_cluster(self):
        path = self.root / "configs/local.toml"
        path.write_text('[clusters.a]\nweight=11\nssh_host="node-a"\n')
        overlay = load(self.root)
        self.assertEqual(overlay["clusters"]["a"]["weight"], 11)
        self.assertEqual(overlay["clusters"]["b"], self.cfg["clusters"]["b"])
        self.assertEqual(overlay["clusters"]["a"]["port"], self.cfg["clusters"]["a"]["port"])
        os.environ["DI_MODEL_PATH"] = "../model"
        self.assertEqual(
            Path(load(self.root)["model"]["path"]), self.root.parent.resolve() / "model"
        )

    def test_overlapping_ports(self):
        (self.root / "configs/local.toml").write_text("[clusters.a]\nport=14000\n")
        with self.assertRaisesRegex(ValueError, "ports"):
            load(self.root)

    def test_gpus_and_cluster_names(self):
        self.assertEqual(parse_gpus("2,0"), [2, 0])
        for invalid in ["", "-1", "all", "1,1", "0,1,2,3,4", "1,"]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                parse_gpus(invalid)
        self.assertEqual(target_names(self.cfg, "a, b"), ["a", "b"])
        for invalid in ["", "a,a", "c", "a,,b"]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                target_names(self.cfg, invalid)

    def test_guard_blocks_busy_gpu(self):
        table = {0: {"used_mib": 0, "gpu_util_pct": 0}}
        ensure_idle([0], table)
        with self.assertRaises(ValueError):
            ensure_idle([1], table)
        for memory, util in [(0, 80), (5000, 0)]:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                ensure_idle([0], {0: {"used_mib": memory, "gpu_util_pct": util}})

    def test_cluster_plan(self):
        self.cfg["model"]["path"] = "/tmp/local-model"
        (front, fenv), (worker, wenv) = cluster_plan(self.cfg, "a", [2], False, self.root)
        self.assertIn("dynamo.frontend", front)
        self.assertEqual(front[front.index("--router-mode") + 1], "kv")
        self.assertEqual(fenv["DYN_FILE_KV"], wenv["DYN_FILE_KV"])
        self.assertEqual(wenv["DYN_DISCOVERY_BACKEND"], "file")
        self.assertEqual(wenv["DYN_SYSTEM_HOST"], LOOPBACK)
        self.assertEqual(wenv["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(wenv["HF_HUB_OFFLINE"], "1")
        self.assertEqual(worker[worker.index("--model") + 1], "/tmp/local-model")
        self.assertEqual(worker[worker.index("--attention-backend") + 1], "TRITON_ATTN")
        self.assertEqual(
            worker[worker.index("--served-model-name") + 1], self.cfg["model"]["name"]
        )
        self.assertNotIn("--kv-transfer-config", worker)
        self.assertNotIn("DYN_ROUTER_WORKER_SELECTION_POLICY", fenv)

    def test_gpu_becomes_busy_during_import(self):
        table = {0: {"total_mib": 73415, "used_mib": 13500}}
        check_startup_memory([0], 0.18, table)
        table[0]["used_mib"] = 61000
        with self.assertRaisesRegex(RuntimeError, "Stopping this launch"):
            check_startup_memory([0], 0.18, table)

    def test_kvcr_only_on_multiple_ranks(self):
        with self.assertRaises(ValueError):
            kv_config(self.cfg["clusters"]["a"], 1)
        (_, fe), (worker, _) = cluster_plan(self.cfg, "a", [1, 3], True, self.root)
        self.assertEqual(fe["DYN_ROUTER_WORKER_SELECTION_POLICY"], "kvcr")
        self.assertEqual(worker[worker.index("--data-parallel-size") + 1], "2")
        kv = json.loads(worker[worker.index("--kv-transfer-config") + 1])
        tier = kv["kv_connector_extra_config"]["secondary_tiers"][0]
        self.assertEqual(tier["type"], "kvcr")
        self.assertEqual(tier["control_ports"], [18401, 18402])
        self.assertEqual(tier["control_host"], LOOPBACK)

    def test_gateway_uses_one_alias_and_private_credential(self):
        cfg = proxy_config(self.cfg, ["a", "b"])
        self.assertEqual(len(cfg["model_list"]), 2)
        aliases = {d["model_name"] for d in cfg["model_list"]}
        self.assertEqual(aliases, {self.cfg["model"]["alias"]})
        self.assertEqual(cfg["router_settings"]["optional_pre_call_checks"], ["session_affinity"])
        with self.assertRaises(ValueError):
            local_key(root=self.root)
        key = local_key(create=True, root=self.root)
        self.assertEqual(local_key(root=self.root), key)
        self.assertNotIn(key, json.dumps(cfg))
        f = self.root / ".run/gateway.key"
        self.assertEqual(f.stat().st_mode & 0o777, 0o600)
        f.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private"):
            local_key(root=self.root)

    def test_ssh_is_loopback_only(self):
        a = self.cfg["clusters"]["a"]
        for invalid in ["", "-D", "a -o option"]:
            with self.assertRaises(ValueError):
                tunnel_command("a", {**a, "ssh_host": invalid})
        cmd = tunnel_command("a", {**a, "ssh_host": "node-a"})
        self.assertIn("ExitOnForwardFailure=yes", cmd)
        self.assertEqual(cmd[-2:], ["127.0.0.1:18001:127.0.0.1:18101", "node-a"])


class Responses(unittest.TestCase):
    @patch("infer.bench.chat")
    def test_bench_reports_failures_and_observed_routes(self, chat):
        a = {"deployment": "a", "ttft_ms": 11, "elapsed_ms": 25}
        b = {"deployment": "b", "ttft_ms": 15, "elapsed_ms": 30}
        chat.side_effect = [a, b, a, TimeoutError()]
        report = bench(1, "test", None, sessions=2, turns=2, concurrency=1)
        self.assertEqual(report["success"], 3)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["ttft_ms"], {"p50": 11, "p95": 15})
        self.assertEqual(report["comparable_sessions"], 1)
        self.assertEqual(report["sessions_with_route_change"], 1)
        self.assertIsNone(percentiles([]))
        with self.assertRaises(ValueError):
            bench(1, "test", None, sessions=0, turns=0, concurrency=0)

    def test_realistic_stream(self):
        stream = [
            b": keepalive\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"y"}}]}\n',
            b'data: {"choices":[],"usage":{}}\n',
            b"data: [DONE]\n",
        ]
        got = read_stream(stream)
        self.assertEqual(got["text"], "xy")
        self.assertGreater(got["first"], 0)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            read_stream(stream[:-1])
        with self.assertRaisesRegex(RuntimeError, "no assistant"):
            read_stream(stream[-1:])
        with self.assertRaisesRegex(RuntimeError, "Streaming error"):
            read_stream([b'data: {"error":"unavailable"}'])

    def test_metric_labels(self):
        lines = """
vllm:kvcr_transfer_blocks_total{operation="source_write",engine="0"} 8.0
vllm:kvcr_transfer_blocks_total{engine="1",operation="remote_deliver"} 8e0
vllm:kvcr_transfer_blocks_total{engine="0",operation="remote_deliver"} 42
vllm:kvcr_transfer_blocks_total{engine="1",operation="source_write"} 42
vllm:kvcr_duration_seconds_count{operation="remote_deliver",result="partial"} 1
vllm:kvcr_duration_seconds_count{operation="remote_deliver",result="ok"} 99
"""
        self.assertEqual(counters(lines), {"source_write": 8, "remote_deliver": 8, "errors": 1})

    @patch("infer.kvcheck.time.sleep")
    @patch("infer.kvcheck.request")
    def test_output_match_alone_is_not_proof(self, request, _sleep):
        def reply(rank):
            return {
                "nvext": {"worker_id": {"decode_worker_id": 123, "decode_dp_rank": rank}},
                "choices": [{"text": "same"}],
            }

        request.side_effect = [reply(0), "", reply(0), reply(1), ""]
        with self.assertRaisesRegex(RuntimeError, "not verified"):
            verify_transfer(load(), "a")
