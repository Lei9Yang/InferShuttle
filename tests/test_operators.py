import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from infer import pd
from infer.config import load
from infer.engine import check_tp_log, cluster_plan
from infer.operators.bench import _payload
from infer.operators.cuda import AllReduce, choose_pairs
from infer.operators.pipeline import WindowedReads, group_pages
from infer.operators.staging import wire_bytes


class Launch(unittest.TestCase):
    def test_measurement_driven_pairing(self):
        # Slow diagonal crossover (xor=2), fast xor=3. The largest
        # exchange should use the faster matching in both directions.
        costs = [[0, 3, 9, 2], [3, 0, 2, 9], [9, 2, 0, 3], [2, 9, 3, 0]]
        self.assertEqual(choose_pairs(costs), (1, 3))
        costs[0][3] = 11
        self.assertEqual(choose_pairs(costs), (2, 1))
        costs[2][1] = 0
        with self.assertRaises(ValueError):
            choose_pairs(costs)

    def test_tp_check_needs_four_healthy_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "worker.log"
            marks = [f"DI_TP_ACTIVE backend=push rank={i} bytes=2048\n" for i in range(4)]
            log.write_text("".join(marks[:3]))
            with self.assertRaises(RuntimeError):
                check_tp_log(log, "push")
            done = [f"DI_TP_DONE backend=push rank={i} calls=142\n" for i in range(4)]
            log.write_text("".join(marks + done[:3]))
            with self.assertRaises(RuntimeError):
                check_tp_log(log, "push")
            log.write_text("".join(marks + done).replace("rank=3 calls=142", "rank=3 calls=141"))
            with self.assertRaises(RuntimeError):
                check_tp_log(log, "push")
            log.write_text("".join(marks + done))
            self.assertEqual(check_tp_log(log, "push")["active_ranks"], list(range(4)))
            self.assertEqual(check_tp_log(log, "push")["calls_per_rank"], 142)
            with self.assertRaises(RuntimeError):
                check_tp_log(log, "hierarchical")
            log.write_text("".join(marks + done) + "AcceleratorError: unspecified launch failure")
            with self.assertRaises(RuntimeError):
                check_tp_log(log, "push")

    def test_pd_check_requires_real_custom_data_path(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            decode = base / "decode.log"
            lines = "DI_KV_READY layers=2 blocks=6 page_bytes=512 wire_bytes=260\n"
            lines += "DI_KV_ACTIVE direction=h2d blocks=1 bytes=520\n"
            decode.write_text(lines)
            with self.assertRaises(RuntimeError):
                pd.check_kv_log(base, "int8", 1040, 1, pair=False)
            decode.write_text(lines + "DI_KV_PIPELINE chunks=2 window=2\n")
            (base / "prefill.log").write_text("DI_KV_ACTIVE direction=d2h blocks=2 bytes=1040\n")
            result = pd.check_kv_log(base, "int8", 1040, 1, pair=True)
            self.assertEqual(result, {"pages": 2, "uncompressed_bytes": 2048})
            with self.assertRaises(RuntimeError):
                pd.check_kv_log(base, "fused", 1040, 1, pair=False)
            with self.assertRaises(RuntimeError):
                pd.check_kv_log(base, "int8", 1039, 1, pair=False)

    def test_tp_and_dispatch(self):
        for name in ("push", "hierarchical", "nccl", "flashinfer"):
            (_, _), (cmd, env) = cluster_plan(
                load(), "a", [0, 1, 2, 3], False, Path("/tmp/test"), tp=4, allreduce=name
            )
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "4")
            self.assertEqual(cmd[cmd.index("--data-parallel-size") + 1], "1")
            self.assertEqual("--enforce-eager" in cmd, name != "flashinfer")
            self.assertEqual(
                env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"], str(int(name == "flashinfer"))
            )
            if name in ("push", "hierarchical"):
                self.assertIn("infer.operators.tp_worker.TPWorker", cmd)
                self.assertEqual(env["DI_TP_BACKEND"], name)
        (_, _), (cmd, _) = cluster_plan(load(), "b", [0, 1, 2, 3], False, Path("/tmp/x"), tp=2)
        self.assertEqual(cmd[cmd.index("--data-parallel-size") + 1], "2")
        for gpus, tp, impl in [
            ([0, 1], 4, "push"),
            ([0, 1], 2, "hierarchical"),
            ([0], 1, "nccl"),
        ]:
            with self.assertRaises(ValueError):
                cluster_plan(load(), "b", gpus, False, Path("/tmp/y"), tp=tp, allreduce=impl)

    def test_capacity(self):
        for size in [0, 4, 2049, 32784]:
            self.assertFalse(AllReduce.accepts(size))
        self.assertTrue(AllReduce.accepts(32768))
        self.assertNotEqual(_payload(-1, 2048, 0), _payload(-1, 2048, 1))

    def test_connector(self):
        parser = argparse.ArgumentParser()
        pd.register(parser.add_subparsers())
        for mode in ("fused", "pipeline", "int8"):
            args = parser.parse_args(["pd", "--gpus", "2,3", "--transfer", mode])
            jobs = pd.plan(load(), args, Path("/tmp/pd-test"))
            for role in ("prefill", "decode"):
                cmd, _ = jobs[role]
                item = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                self.assertEqual(item["kv_connector_module_path"], "infer.operators.connector")
                self.assertEqual(item["kv_connector_extra_config"]["di_mode"], mode)
            args.buffer = "cuda"
            with self.assertRaises(ValueError):
                pd.plan(load(), args, Path("/tmp/pd-test"))

    def test_wire_shape(self):
        self.assertEqual(wire_bytes(512, True), 260)
        self.assertEqual(wire_bytes(262144, True), 133120)
        self.assertEqual(wire_bytes(262144, False), 262144)
        for size in (0, 8, 160):
            with self.assertRaises(ValueError):
                wire_bytes(size, True)


class Ids(list):
    def __getitem__(self, index):
        if isinstance(index, list):
            return [self[k] for k in index]
        return super().__getitem__(index)


class Agent:
    def __init__(self):
        self.created = []
        self.posted = []
        self.done = set()
        self.released = []

    def make_prepped_xfer(self, op, lh, local, rh, remote, notif_msg):
        self.created.append((local, remote, notif_msg))
        return len(self.created) - 1

    def transfer(self, h):
        self.posted.append(h)

    def check_xfer_state(self, h):
        return "DONE" if h in self.done else "PROC"

    def get_xfer_telemetry(self, h):
        return NS(totalBytes=256, descCount=2, postDuration=10)

    def release_xfer_handle(self, h):
        self.released.append(h)


class Windows(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        self.stage = NS(layers=2, blocks=8, move=Mock())
        self.pipe = WindowedReads(self.agent, self.stage, 1)
        self.local = Ids([1, 3, 4, 5, 9, 11, 12, 13])
        self.remote = Ids([6, 5, 4, 3, 14, 13, 12, 11])
        self.batch = self.pipe.make_prepped_xfer(
            "READ", 0, self.local, 1, self.remote, b"finished"
        )

    def test_out_of_order_reads(self):
        a = self.agent
        p = self.pipe
        h = self.batch
        self.assertEqual(a.created[0], ([1, 9], [6, 14], b""))
        self.assertEqual(a.created[-1], ([5, 13], [3, 11], b"finished"))
        p.transfer(h)
        self.assertEqual(a.posted, [0, 1])
        a.done.add(1)
        self.assertEqual(p.check_xfer_state(h), "PROC")
        self.assertEqual(a.posted, [0, 1, 2])
        self.stage.move.assert_called_once_with([3], [3], read_host=True, asynchronous=True)
        a.done.add(2)
        self.assertEqual(p.check_xfer_state(h), "PROC")
        self.assertNotIn(3, a.posted)
        a.done.add(0)
        self.assertEqual(p.check_xfer_state(h), "PROC")
        self.assertEqual(a.posted, [0, 1, 2, 3])
        a.done.add(3)
        self.assertEqual(p.check_xfer_state(h), "DONE")
        stats = p.get_xfer_telemetry(h)
        self.assertEqual((stats.totalBytes, stats.descCount), (1024, 8))
        p.release_xfer_handle(h)
        p.finish_copy([1, 3, 4, 5], [1, 3, 4, 5])
        self.assertEqual(self.stage.move.call_count, 4)
        self.assertEqual(a.released, [0, 1, 2, 3])
        self.assertFalse(p.received)

    def test_single_read_passthrough(self):
        p = WindowedReads(self.agent, self.stage, 0)
        token = p.make_prepped_xfer("READ", 0, self.local, 1, self.remote, b"only")
        self.assertIsInstance(token, int)
        p.finish_copy([1, 3], [1, 3])
        self.stage.move.assert_called_with([1, 3], [1, 3], read_host=True)

    def test_release_failure_retains_only_busy_handle(self):
        a, p, h = self.agent, self.pipe, self.batch
        p.transfer(h)
        a.done.add(0)
        self.assertEqual(p.check_xfer_state(h), "PROC")
        a.release_xfer_handle = Mock(side_effect=[None, RuntimeError("busy"), None, None, None])
        with self.assertRaisesRegex(RuntimeError, "busy"):
            p.release_xfer_handle(h)
        self.assertEqual(h.handles, [1])
        self.assertEqual(p.check_xfer_state(h), "ERR")
        self.assertNotIn(3, a.posted)
        p.release_xfer_handle(h)
        self.assertFalse(p.received)
        self.assertEqual(a.release_xfer_handle.call_count, 5)
        a.release_xfer_handle.assert_called_with(1)

    def test_incomplete_regions_rejected(self):
        for invalid in ([2, 3], [2, 10, 10], [2, 18], []):
            with self.assertRaises(ValueError):
                group_pages(invalid, 8, 2)
