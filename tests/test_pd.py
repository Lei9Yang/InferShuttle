import argparse
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from infer import pd
from infer.config import load
from infer.gateway import proxy_config


class PDTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load()
        self.cli = argparse.ArgumentParser()
        pd.register(self.cli.add_subparsers())

    def plan(self, *argv):
        ns = self.cli.parse_args(["pd", *argv])
        return pd.plan(self.cfg, ns, Path("/tmp/test-pd"))

    def test_roles_and_logical_route(self):
        jobs = self.plan("--gpus", "2,0", "--conditional", "--tcp")
        self.assertEqual(set(jobs), {"frontend", "prefill", "decode"})
        self.assertIn("--router-conditional-disagg", jobs["frontend"][0])
        for k, gpu, role in [("prefill", "2", "kv_producer"), ("decode", "0", "kv_consumer")]:
            cmd, env = jobs[k]
            self.assertEqual(env["DYN_NAMESPACE"], "di-pd")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], gpu)
            self.assertEqual(env["DYN_DISCOVERY_BACKEND"], "file")
            self.assertEqual(cmd[cmd.index("--distributed-executor-backend") + 1], "mp")
            self.assertEqual(cmd[cmd.index("--shutdown-timeout") + 1], "20")
            self.assertEqual(env["UCX_TLS"], "tcp,cuda_copy,self")
            cfg = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            self.assertEqual(
                cfg, {"kv_connector": "NixlConnector", "kv_role": role, "kv_buffer_device": "cpu"}
            )
            self.assertEqual(cmd[cmd.index("--disaggregation-mode") + 1], k)
            self.assertIn(k + "-inproc", cmd[cmd.index("--kv-events-config") + 1])
        for param in ("DYN_SYSTEM_PORT", "VLLM_NIXL_SIDE_CHANNEL_PORT"):
            self.assertNotEqual(jobs["prefill"][1][param], jobs["decode"][1][param])
        self.assertEqual(
            jobs["decode"][1]["DYN_SYSTEM_PORT"], str(self.cfg["clusters"]["pd"]["metrics_port"])
        )
        endpoints = proxy_config(self.cfg, ["a", "pd"])["model_list"]
        self.assertEqual([x["model_info"]["id"] for x in endpoints], ["cluster-a", "cluster-pd"])

    def test_multi_node_not_two_gateways(self):
        opts = ["--gpus", "0", "--etcd", "http://10.10.1.2:2379", "--device", "bond1"]
        for k, host in [("prefill", "10.10.1.1"), ("decode", "10.10.1.2")]:
            jobs = self.plan("--role", k, "--host", host, *opts)
            self.assertEqual("frontend" in jobs, k == "decode")
            env = jobs[k][1]
            self.assertNotIn("DYN_FILE_KV", env)
            self.assertEqual(env["DYN_DISCOVERY_BACKEND"], "etcd")
            for key in [
                "DYN_TCP_RPC_HOST",
                "DYN_EVENT_PLANE_HOST",
                "VLLM_NIXL_SIDE_CHANNEL_HOST",
            ]:
                self.assertEqual(env[key], host)
            self.assertEqual(env["DYN_SYSTEM_HOST"], "127.0.0.1")
            self.assertEqual(env["UCX_NET_DEVICES"], "bond1")

    def test_invalid_topology(self):
        for argv in [
            ("--gpus", "0"),
            ("--gpus", "1,1"),
            ("--role", "decode", "--gpus", "0"),
            ("--role", "prefill", "--host", "127.0.0.1", "--gpus", "0", "--etcd", "http://x:10"),
        ]:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.plan(*argv)

    def test_counter_read(self):
        raw = (
            '# HELP foo\nvllm:nixl_bytes_transferred_bucket{le="+Inf"} 42\n'
            "vllm:nixl_bytes_transferred_count 1\n"
            'vllm:nixl_bytes_transferred_sum{engine="0"} 8192\n'
        )
        self.assertEqual(pd.transferred(raw), 8192)
        with self.assertRaises(ValueError):
            pd.transferred("vllm:nixl_bytes_transferred_sum NaN")

    @patch("infer.pd.chat", return_value={"ttft_ms": 10, "chunks": 4})
    @patch("infer.pd.request")
    def test_require_positive_delta(self, read, chat):
        metric = "vllm:nixl_bytes_transferred_sum "
        read.side_effect = [metric + "20", metric + "20", metric + "20", metric + "100"]
        with self.assertRaises(RuntimeError):
            pd.verify(self.cfg, Mock(), timeout=0)
        self.assertEqual(pd.verify(self.cfg, Mock(), timeout=0)["received_bytes"], 80)
