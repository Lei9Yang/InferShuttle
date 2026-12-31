"""CPU checks of launch isolation, placement and NIXL ownership transitions."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks import service
from benchmarks.ops.kv import Trace, regions
from benchmarks.ops.observation import ObservedReads
from benchmarks.ops.tp import candidates
from infer import pd
from infer.config import load
from infer.engine import cluster_plan
from infer.operators.bench import _enabled_modes
from infer.operators.pipeline import MIB, WindowedReads, choose_read, ucx_readback
from infer.operators.push import FIRST_SLOT, READY_KIB, SCRATCH_BYTES, SLOT_BYTES, dispatch
from infer.operators.staging import KVStage
from tests.test_operators import Agent, Ids


class WorkerGeometry(unittest.TestCase):
    def test_strided_layers_are_not_flat_block_descriptors(self):
        stage = SimpleNamespace(
            arena=SimpleNamespace(data_ptr=lambda: 8192),
            blocks=128,
            layers=3,
            raw=256,
            wire=128,
        )
        self.assertEqual(
            regions(stage, True),
            [(8192, 128, 0, 768, 128), (8448, 128, 0, 768, 128), (8704, 128, 0, 768, 128)],
        )

    def test_transport_timer_keeps_deferred_completions_distinct(self):
        inner = Mock()
        inner.transfer.return_value = "PROC"
        inner.check_xfer_state.side_effect = ["PROC", "DONE"]
        trace = Trace(inner)
        self.assertEqual(trace.transfer(7), "PROC")
        self.assertEqual(trace.check_xfer_state(7), "PROC")
        self.assertEqual(trace.done, [])
        self.assertEqual(trace.check_xfer_state(7), "DONE")
        self.assertLessEqual(trace.posted[0] + trace.elapsed[0], trace.done[0])


class Dispatch(unittest.TestCase):
    def test_direct_benchmark_needs_collective_capabilities(self):
        self.assertIn("push-auto", _enabled_modes([True] * 4))
        self.assertNotIn("push-auto", _enabled_modes([True, False, True, True]))
        with self.assertRaises(ValueError):
            _enabled_modes([True] * 3)

    def test_coverage_and_independent_signals(self):
        rings = {}
        for n in range(16, 32769, 16):
            auto = dispatch("push-auto", n)
            self.assertTrue(FIRST_SLOT <= auto.offset <= SCRATCH_BYTES - SLOT_BYTES)
            self.assertEqual((auto.offset - FIRST_SLOT) % SLOT_BYTES, 0)
            if auto.name == "push_ready4":
                self.assertEqual(n, auto.blocks * auto.threads * 4)
                self.assertLessEqual(auto.blocks, 96)
                self.assertEqual(n, rings.setdefault(auto.offset, n))
            else:
                self.assertEqual(auto, dispatch("push-grid", n))
                self.assertEqual(auto.blocks, rings.setdefault(auto.offset, auto.blocks))
        self.assertEqual(len(rings), len(READY_KIB) + 4)
        for n in (0, -16, 12, 32767, 32769):
            with self.assertRaises(ValueError):
                dispatch("push-auto", n)

    def test_graph_config_and_actual_benchmark(self):
        for n in READY_KIB:
            self.assertEqual(
                candidates("holdout", n * 1024)["push-auto"], dispatch("push-auto", n * 1024)
            )
        cfg = load()
        args = SimpleNamespace(arm="graph-push-auto", role="tp", gpus="0,1,2,3")
        cmd, env = service.plan(cfg, args, Path("/tmp"))["worker"]
        self.assertEqual(env["DI_TP_BACKEND"], "push-auto")
        self.assertIn("infer.operators.tp_worker.TPWorker", cmd)
        self.assertNotIn("--enforce-eager", cmd)
        graph = json.loads(cmd[cmd.index("--compilation-config") + 1])
        self.assertEqual(graph["cudagraph_capture_sizes"], list(range(1, 9)))
        self.assertEqual(graph["cudagraph_mode"], "FULL_DECODE_ONLY")
        for tp in (1, 2):
            with self.assertRaises(ValueError):
                cluster_plan(
                    cfg, "a", list(range(tp)), False, Path("/tmp"), tp=tp, allreduce="push-auto"
                )

    def test_selective_uses_remaining_wire_bytes(self):
        for mib, expected in (
            (27, (27, 1)),
            (28, (28, 1)),
            (29, (14, 2)),
            (112, (28, 2)),
            (113, (113, 1)),
            (448, (448, 1)),
        ):
            self.assertEqual(choose_read(mib, MIB, "selective"), expected)
        self.assertEqual(choose_read(16, 7 * MIB, "selective"), (4, 2))
        self.assertEqual(choose_read(64, 7 * MIB, "selective"), (64, 1))
        self.assertEqual(choose_read(128, 7 * MIB, "selective"), (128, 1))
        parser = argparse.ArgumentParser()
        pd.register(parser.add_subparsers())
        args = parser.parse_args(["pd", "--gpus", "0,1", "--transfer", "selective"])
        self.assertEqual(
            set(pd.plan(load(), args, Path("/tmp"))), {"frontend", "prefill", "decode"}
        )

    def test_check_reads_initialized_ucx_params_not_plugin_defaults(self):
        agent = Mock()
        agent.get_plugin_params.return_value = dict(split_batch_size="1024")
        for row in (
            {},
            dict(num_threads="4"),
            dict(split_batch_size="112", num_threads="4"),
            dict(split_batch_size="224", num_threads="0"),
        ):
            agent.get_backend_params.return_value = row
            with self.assertRaises(RuntimeError):
                ucx_readback(agent, 224)
        agent.get_backend_params.return_value = dict(split_batch_size="224", num_threads="4")
        self.assertEqual(ucx_readback(agent, "224"), (224, 4))
        agent.get_backend_params.assert_called_with("UCX")
        agent.get_plugin_params.assert_not_called()

    def test_ucx_pool_is_opt_in_and_independent_of_chunking(self):
        parser = argparse.ArgumentParser()
        pd.register(parser.add_subparsers())
        for backend in ("fused", "adaptive", "tail"):
            args = parser.parse_args(["pd", "--gpus", "0,1", "--transfer", backend])
            for threshold in (None, 112, 224):
                args.ucx_split_batch_size = threshold
                jobs = pd.plan(load(), args, Path("/tmp"))
                for role in ("prefill", "decode"):
                    cmd = jobs[role][0]
                    cfg = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                    extra = cfg["kv_connector_extra_config"]
                    self.assertEqual(extra["di_mode"], backend)
                    self.assertEqual(
                        extra.get("ucx_backend_params"),
                        None if not threshold else {"split_batch_size": str(threshold)},
                    )
            for invalid in (-1, 0, 2**32):
                args.ucx_split_batch_size = invalid
                with self.assertRaisesRegex(ValueError, "descriptor count"):
                    pd.plan(load(), args, Path("/tmp"))

    def test_tail_splits_only_within_the_measured_extent(self):
        for pages, width, window in (
            (1, 1, 1),
            (2, 2, 1),
            (4, 4, 1),
            (16, 4, 2),
            (17, 14, 2),
            (26, 22, 2),
            (64, 56, 2),
            (128, 112, 2),
            (129, 129, 1),
        ):
            self.assertEqual(choose_read(pages, 7 * MIB, "tail"), (width, window))
        self.assertEqual(choose_read(1, 896 * MIB, "tail"), (1, 1))
        self.assertEqual(choose_read(2, 300 * MIB, "tail"), (1, 2))

    def test_pd_shape_and_bytes(self):
        for m in ("adaptive", "adaptive-window"):
            self.assertEqual(choose_read(2, 7 * MIB, m), (2, 1))
            self.assertEqual(choose_read(4, 7 * MIB, m), (4, 1))
            self.assertEqual(choose_read(16, 7 * MIB, m), (4, 2))
            self.assertEqual(choose_read(8, 14 * MIB, m), (2, 2))
            self.assertEqual(choose_read(65, 7 * MIB, m), (8, 4 if m.endswith("window") else 2))
            self.assertEqual(choose_read(1, 512 * MIB, m), (1, 1))
            self.assertEqual(choose_read(10, 80 * MIB, m), (1, 2))
            parser = argparse.ArgumentParser()
            pd.register(parser.add_subparsers())
            args = parser.parse_args(["pd", "--gpus", "0,1", "--transfer", m])
            for role in pd.plan(load(), args, Path("/tmp")).values():
                cmd, _ = role
                if "--kv-transfer-config" in cmd:
                    data = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
                    self.assertEqual(data["kv_connector_extra_config"]["di_mode"], m)
            args.chunk_blocks = 4
            with self.assertRaises(ValueError):
                pd.plan(load(), args, Path("/tmp"))


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()
        self.stage = SimpleNamespace(layers=2, wire=7 * MIB // 2, blocks=256, move=Mock())
        self.reads = WindowedReads(self.agent, self.stage, 0, policy="adaptive-window")

    def make(self, n, offset=0):
        left = Ids([i + offset + layer * 256 for layer in range(2) for i in range(n)])
        right = Ids([255 - i + layer * 256 for layer in range(2) for i in range(n)])
        return self.reads.make_prepped_xfer("READ", 1, left, 2, right, b"release")

    def test_timeline_does_not_change_bulk_or_split(self):
        r = self.reads = ObservedReads(self.agent, self.stage, 0, policy="selective")
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            for pages in (2, 16, 64):
                h = self.make(pages)
                r.transfer(h)
                self.agent.done.update(range(len(self.agent.created)))
                for _ in range(5):
                    if r.check_xfer_state(h) == "DONE":
                        break
                r.release_xfer_handle(h)
                r.finish_copy(range(pages), range(pages))
                r.drain_unclaimed()
                self.assertFalse(r.open or r.finished or r.received)
        timings = [
            json.loads(line.removeprefix("DI_KV_TIMING "))
            for line in stream.getvalue().splitlines()
            if line.startswith("DI_KV_TIMING ")
        ]
        self.assertEqual([(x["pages"], x["reads"]) for x in timings], [(2, 1), (16, 4), (64, 1)])
        for d in timings:
            self.assertLessEqual(d["first_us"], d["last_us"])
            self.assertLessEqual(d["last_us"] + d["wait_us"], d["total_us"] + 0.01)

    def test_tail_posts_after_first_h2d_and_waits_for_both_events(self):
        r = self.reads = WindowedReads(self.agent, self.stage, 0, policy="tail")
        h = self.make(64)
        self.assertEqual([len(x[0]) for x in h.parts], [56, 8])
        self.assertEqual([x[2] for x in self.agent.created], [b"", b"release"])
        first, last = Mock(), Mock()
        timeline = []
        self.agent.transfer = lambda k: timeline.append(("read", k))

        def launch(ids, target, *, read_host, asynchronous):
            self.assertEqual(ids, target)
            self.assertTrue(read_host and asynchronous)
            timeline.append(("copy", len(ids)))
            return first if len(ids) == 56 else last

        self.stage.move.side_effect = launch
        r.transfer(h)
        self.assertEqual(r.check_xfer_state(h), "PROC")
        self.assertEqual(timeline, [("read", 0)])
        self.agent.done.add(0)
        self.assertEqual(r.check_xfer_state(h), "PROC")
        self.assertEqual(timeline, [("read", 0), ("copy", 56), ("read", 1)])
        first.synchronize.assert_not_called()
        self.agent.done.add(1)
        self.assertEqual(r.check_xfer_state(h), "DONE")
        self.assertEqual(timeline[-1], ("copy", 8))
        r.release_xfer_handle(h)
        r.finish_copy(range(64), range(64))
        first.synchronize.assert_called_once()
        last.synchronize.assert_called_once()
        self.assertFalse(r.received or r.inflight)

    def test_partial_hits_direct_or_remainder(self):
        self.assertEqual(self.make(2), 0)
        self.assertEqual(
            self.agent.created[0], ([0, 256, 1, 257], [255, 511, 254, 510], b"release")
        )
        h = self.make(15)
        self.assertEqual([len(p) for p, _ in h.parts], [4, 4, 4, 3])
        self.assertEqual([m for _, _, m in self.agent.created[1:]], [b"", b"", b"", b"release"])

    def test_dynamic_window_out_of_order_and_reset(self):
        h = self.make(64)
        r = self.reads
        r.transfer(h)
        self.assertEqual(self.agent.posted, [0, 1, 2, 3])
        competing = self.make(64, 64)
        r.transfer(competing)
        self.assertEqual(competing.window, 2)
        self.agent.done.update([3, 1, 2])
        self.assertEqual(r.check_xfer_state(h), "PROC")
        self.assertEqual(set(h.active), {0, 4, 5, 6})
        self.agent.done.update([6, 4, 5])
        r.check_xfer_state(h)
        self.assertNotIn(7, self.agent.posted)
        self.agent.done.add(0)
        r.check_xfer_state(h)
        self.assertEqual(self.agent.posted[-1], 7)
        self.agent.done.add(7)
        self.assertEqual(r.check_xfer_state(h), "DONE")
        r.release_xfer_handle(h)
        r.finish_copy(range(64), range(64))
        self.assertFalse(r.received)
        r.release_xfer_handle(competing)
        self.assertFalse(r.inflight)
        self.assertNotIn(15, self.agent.posted)

    def test_no_final_post_after_submit_or_poll_failure(self):
        for fail_at in ("post", "poll"):
            h = self.make(64)
            if fail_at == "post":
                self.agent.transfer = Mock(side_effect=RuntimeError("submission rejected"))
                with self.assertRaises(RuntimeError):
                    self.reads.transfer(h)
                self.agent.transfer = Agent.transfer.__get__(self.agent)
            else:
                self.reads.transfer(h)
                self.agent.check_xfer_state = Mock(return_value="ERR")
                self.assertEqual(self.reads.check_xfer_state(h), "ERR")
            self.assertEqual(self.reads.check_xfer_state(h), "ERR")
            self.reads.release_xfer_handle(h)
            self.assertFalse(self.reads.inflight)
            self.assertFalse(self.reads.received)
            self.assertNotIn(len(self.agent.created) - 1, self.agent.posted)
            with self.assertRaises(RuntimeError):
                self.reads.transfer(h)

    def test_staging_drains_a_launch_if_record_event_fails(self):
        stream = Mock()
        stream.record_event.side_effect = RuntimeError("event failed")
        torch = Mock()
        torch.cuda.stream.return_value = contextlib.nullcontext()
        torch.tensor.return_value.to.return_value.data_ptr.return_value = 64
        stage = SimpleNamespace(
            seq=0,
            blocks=8,
            layers=1,
            width=2048,
            quantized=False,
            streams=[stream],
            device=0,
            mapped=0,
            module=Mock(),
            rows=SimpleNamespace(data_ptr=lambda: 128),
        )
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "event failed"):
                KVStage.move(stage, [1], [1], read_host=True, asynchronous=True)
        stage.module.launch.assert_called_once()
        stream.synchronize.assert_called_once()

    def test_poll_before_transfer_never_starts_the_batch(self):
        h = self.make(16)
        with self.assertRaisesRegex(RuntimeError, "not submitted"):
            self.reads.check_xfer_state(h)
        self.assertFalse(self.agent.posted)
        self.reads.release_xfer_handle(h)
        self.assertFalse(self.reads.inflight)

    def test_exception_during_read_or_copy_prevents_a_later_notification(self):
        for failure in ("read", "copy"):
            with self.subTest(failure=failure):
                h = self.make(16)
                first, _, _, final = h.handles
                self.reads.transfer(h)
                event = Mock()
                error = RuntimeError("injected")
                self.agent.check_xfer_state = Mock(
                    side_effect=["DONE", error if failure == "read" else "DONE", "DONE"]
                )
                self.stage.move.side_effect = [event, error]
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    self.reads.check_xfer_state(h)
                self.assertEqual(self.reads.check_xfer_state(h), "ERR")
                self.reads.release_xfer_handle(h)
                event.synchronize.assert_called_once()
                self.assertIn(first, self.agent.posted)
                self.assertNotIn(final, self.agent.posted)
                self.assertFalse(self.reads.inflight or self.reads.received)
                self.assertEqual(self.agent.released, list(range(len(self.agent.created))))

    def test_expired_after_read_does_not_poison_page_reuse(self):
        h = self.make(16)
        reads = self.reads
        reads.transfer(h)
        self.agent.done.update(range(4))
        for _ in range(4):
            if reads.check_xfer_state(h) == "DONE":
                break
        self.assertTrue(h.complete)
        reads.release_xfer_handle(h)
        self.assertEqual(set(reads.received), set(range(16)))
        event = self.stage.move.return_value
        # Worker rejects a lapsed lease and skips the usual finish_copy.
        reads.drain_unclaimed()
        event.synchronize.assert_called_once()
        self.assertFalse(reads.received)
        self.stage.move.reset_mock()
        # The next request is bulk and must actually read these pages again.
        reads.finish_copy([3, 9], [3, 9])
        self.stage.move.assert_called_once_with([3, 9], [3, 9], read_host=True)

    def test_validation_keeps_events_reachable_for_cleanup(self):
        event = Mock()
        self.reads.received.update({1: event, 2: event})
        with self.assertRaises(ValueError):
            self.reads.finish_copy([1, 2], [1, 3])
        self.reads.drain_unclaimed()
        event.synchronize.assert_called_once()
        self.assertFalse(self.reads.received)


class Proof(unittest.TestCase):
    def test_fused_ucx_check_reconciles_initialized_worker_options(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            config = "DI_KV_UCX split_batch_size=224 num_threads=4\n"
            decode = "DI_KV_READY layers=28 blocks=128 page_bytes=262144 wire_bytes=262144\nDI_KV_ACTIVE direction=h2d\n"
            plan = "DI_KV_BULK chunks=1 window=1 pages=16 bytes=117440512 width=16\n"
            (d / "decode.log").write_text(config + decode + plan)

            def check():
                return pd.check_kv_log(d, "fused", 112 * MIB, 1, pair=True, threshold=224)

            for bad in (
                "",
                config * 2,
                config.replace("224", "112"),
                config.replace("threads=4", "threads=2"),
            ):
                (d / "prefill.log").write_text(bad + "DI_KV_ACTIVE direction=d2h\n")
                with self.assertRaisesRegex(RuntimeError, "UCX"):
                    check()
            (d / "prefill.log").write_text(config + "DI_KV_ACTIVE direction=d2h\n")
            self.assertEqual(
                check()["observed_ucx"]["decode"], dict(split_batch_size=224, num_threads=4)
            )
            (d / "decode.log").write_text(config + decode + plan.replace("width=16", "width=8"))
            with self.assertRaisesRegex(RuntimeError, "plan"):
                check()

    def test_adaptive_cli_requires_the_actual_chunk_and_byte_totals(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            prefix = "DI_KV_READY layers=28 blocks=128 page_bytes=262144 wire_bytes=262144\nDI_KV_ACTIVE direction=h2d\n"
            (d / "prefill.log").write_text("DI_KV_ACTIVE direction=d2h\n")
            good = "DI_KV_PIPELINE chunks=4 window=2 pages=16 bytes=117440512 width=4\n"

            def check(log):
                (d / "decode.log").write_text(prefix + log)
                return pd.check_kv_log(d, "adaptive", 112 * MIB, 1, pair=True)

            self.assertEqual(
                check(good)["read_plans"], [dict(pages=16, reads=4, width=4, window=2)]
            )
            for bad in (
                "",
                good + good,
                good.replace("width=4", "width=2"),
                good.replace("window=2", "window=4"),
                good.replace("chunks=4", "chunks=1"),
            ):
                with self.assertRaises(RuntimeError):
                    check(bad)
