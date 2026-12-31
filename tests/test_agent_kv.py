import unittest
from types import SimpleNamespace

from agent_kv import AgentKV
from agent_kv.admission import admit
from agent_kv.config import CPU_BUDGET, transfer_config
from agent_kv.layout import contiguous_runs, map_pages, storage
from benchmarks.agent_kv.trials import CASES, plans
from benchmarks.agent_kv.workload import Task, common_prefix, parse_call
from benchmarks.pressure.serve import BLOCK_BYTES


class Lifecycle(unittest.TestCase):
    def test_multiple_calls_refresh_and_finish(self):
        kv = AgentKV()
        s = kv.session("tenant", "job")
        first = s.begin(expect_tool=True)
        self.assertEqual(first.actions()[0]["action_type"], "cpu.retain")
        with self.assertRaises(RuntimeError):
            s.begin()
        s.finish(first, calls=["a", "b"])
        for bad in ([], ["b"], ["a", "b", "b"], "a"):
            with self.assertRaises(ValueError):
                s.begin(results=bad)
        second = s.begin(expect_tool=True, results=["b", "a"])
        self.assertEqual(second.retain, first.retain)
        self.assertNotEqual(second.request_id, first.request_id)
        with self.assertRaises(RuntimeError):
            s.cancel(first)
        with self.assertRaises(RuntimeError):
            s.finish(first)
        s.finish(second, calls=["c"])
        final = s.begin(results=["c"])
        self.assertIsNone(final.retain)
        self.assertEqual(final.release, (first.retain,))
        s.finish(final)
        self.assertEqual(s.state, "closed")
        self.assertFalse(kv._batch())
        with self.assertRaises(RuntimeError):
            s.begin()

    def test_cold_retry_rotates_cache_and_releases_old_lease(self):
        manager = AgentKV(protect=True)
        s = manager.session("tenant", "job")
        old = s.begin(expect_tool=True)
        new = s.retry_cold(old)
        self.assertEqual(old.index, new.index)
        self.assertEqual(old.session_id, new.session_id)
        self.assertNotEqual(old.request_id, new.request_id)
        self.assertNotEqual(old.retain, new.retain)
        self.assertNotEqual(old.cache_salt, new.cache_salt)
        self.assertEqual(new.release, (old.retain,))
        with self.assertRaises(RuntimeError):
            s.finish(old)
        with self.assertRaises(RuntimeError):
            s.retry_cold(new)
        s.finish(new, calls=["tool"])
        self.assertFalse(manager._batch())
        final = s.begin(results=["tool"])
        self.assertEqual(final.release, (new.retain,))
        self.assertEqual(final.cache_salt, new.cache_salt)
        with self.assertRaises(RuntimeError):
            s.retry_cold(final)
        s.finish(final)

    def test_cold_retry_rejects_already_dispatched_tools(self):
        manager = AgentKV()
        s = manager.session("x", "j")
        t = s.begin(expect_tool=True)
        s.finish(t, calls=["already"])
        with self.assertRaises(RuntimeError):
            s.retry_cold(t)
        last = s.begin(results=["already"])
        retry = s.retry_cold(last)
        self.assertEqual(retry.release, (t.retain,))
        s.cancel(retry)
        self.assertEqual(manager._batch(), (t.retain,))

    def test_isolation_and_restart(self):
        kv = AgentKV()
        a, b, c, d = [
            kv.session(*k).begin(expect_tool=True)
            for k in [("x", "a"), ("x", "a", "fork"), ("y", "a"), ("x", "a")]
        ]
        self.assertEqual(a.session_id, d.session_id)
        self.assertNotEqual(a.session_id, b.session_id)
        self.assertEqual(a.cache_salt, b.cache_salt)
        self.assertNotEqual(a.cache_salt, c.cache_salt)
        self.assertEqual(len({t.retain for t in (a, b, c, d)}), 4)

    def test_cancel_with_lost_carrier(self):
        kv = AgentKV()
        session = kv.session("x", "a")
        turn = session.begin(expect_tool=True)
        session.finish(turn, calls=["one"])
        session.cancel(turn)
        with self.assertRaises(RuntimeError):
            session.begin(results=["one"])
        other = kv.session("y", "b")
        carrier = other.begin()
        self.assertEqual(carrier.release, (turn.retain,))
        other.cancel(carrier)
        retry = kv.session("x", "a")
        fresh = retry.begin(expect_tool=True)
        self.assertEqual(fresh.release, (turn.retain,))
        self.assertNotEqual(fresh.retain, turn.retain)
        retry.finish(fresh)
        self.assertEqual(kv._batch(), (fresh.retain,))

    def test_release_bound_and_expiry(self):
        now = [1.0]
        kv = AgentKV(ttl_s=2, max_pending=2, clock=lambda: now[0])
        for _ in range(3):
            s = kv.session("x", "test")
            s.cancel(s.begin(expect_tool=True))
        self.assertEqual(len(kv._batch()), 2)
        self.assertEqual(kv.dropped_releases, 1)
        now[0] += 2
        self.assertEqual(kv._batch(), ())
        for ttl in (0, -1, float("inf"), float("nan"), True, 3601):
            with self.assertRaises(ValueError):
                AgentKV(ttl_s=ttl)
        with self.assertRaises(ValueError):
            kv.session("", "job")
        s = kv.session("tenant", "job")
        plain = s.begin()
        self.assertIsNone(plain.hints())
        s.finish(plain, calls=["a"])
        self.assertEqual(s.begin(results=["a"]).actions(), [])


class Layout(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(storage(BLOCK_BYTES, CPU_BUDGET, False), (211, 9437184))
        self.assertEqual(storage(BLOCK_BYTES, CPU_BUDGET, True), (417, 4792320))
        with self.assertRaises(ValueError):
            storage(BLOCK_BYTES, 1000, True)
        with self.assertRaises(ValueError):
            storage(512, 4096, True)
        self.assertEqual(list(contiguous_runs([8, 9, 2, 6, 7, 8])), [(0, 2), (2, 1), (3, 3)])
        self.assertFalse(list(contiguous_runs([])))

    def test_physical_page_map(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy comes with the engine or gateway environment")
        addresses = [(4096, 1024), (8192, 2048)]
        dev = SimpleNamespace(
            group_block_counts=(2,),
            group_data_ref_counts=(2,),
            ptrs=np.array([6144, 4096, 12288, 8192], dtype=np.uint64),
            sizes=np.full(4, 512),
        )

        def check(host, load=False):
            return map_pages(addresses, 512, 3, 5, dev, host, load)

        self.assertEqual(check([4, 1]), ([2, 0], [4, 1]))
        self.assertEqual(check([4, 4], True), ([2, 0], [4, 4]))
        for bad in ([4, 4], [1, -1], [5, 0], [0]):
            with self.assertRaises(ValueError):
                check(bad)
        dev.ptrs[-1] = 8193
        with self.assertRaises(ValueError):
            check([1, 2], True)
        dev.ptrs[:] = [4096, 4096, 8192, 8192]
        with self.assertRaises(ValueError):
            check([1, 2], True)

    def test_connector_boundary(self):
        self.assertIsNone(transfer_config("gpu"))
        extra = transfer_config()["kv_connector_extra_config"]
        self.assertNotIn("spec_module_path", extra)
        for backend in ("fused", "int8"):
            cfg = transfer_config(backend)["kv_connector_extra_config"]
            self.assertEqual(cfg["spec_module_path"], "agent_kv.spec")
            self.assertEqual(cfg["cpu_bytes_to_use"], CPU_BUDGET)
        with self.assertRaises(ValueError):
            transfer_config("off")


class Replay(unittest.TestCase):
    def test_tool_parser(self):
        import json

        task = Task.make(7123, "A")
        call = "<tool_call>\n" + json.dumps(task.call) + "\n</tool_call>"
        self.assertEqual(parse_call(call), task.call)
        for bad in [
            "",
            call + call,
            "execute " + call,
            "<tool_call>{}</tool_call> !",
            "<tool_call>{bad}</tool_call>",
        ]:
            self.assertIsNone(parse_call(bad))
        self.assertEqual(common_prefix([1, 2], [1, 3]), 1)
        self.assertEqual(common_prefix([1, 2], [1, 2, 3]), 2)

    def test_paired_schedule(self):
        cfg = SimpleNamespace(
            cases=",".join(CASES), repeats=6, backend="native", seed=10, first=1
        )
        trials = list(plans(cfg))
        cfg.backend = "gpu"
        self.assertEqual([t for t in trials if t[2] == "plain"], list(plans(cfg)))
        self.assertEqual(len(trials), 3 * len(CASES) * cfg.repeats)
        for mode in ("lease", "reserve"):
            self.assertEqual(
                {t[3] for t in trials if t[2] == mode}, {t[3] for t in trials if t[2] == "plain"}
            )
        for c in CASES:
            modes = [t[2] for t in trials if t[1] == c]
            self.assertEqual(len({tuple(modes[i : i + 3]) for i in range(0, len(modes), 3)}), 6)


class Admission(unittest.TestCase):
    def test_protected_floor_and_pending_slots(self):
        free = SimpleNamespace(ref_cnt=0)
        writing = SimpleNamespace(ref_cnt=-1)
        state = {k: free for k in range(126)}

        def offer(start, count, available):
            return admit(
                list(range(start, start + count)),
                lookup=state.get,
                leased=range(126),
                available=available,
                quota=126,
                position=int,
            )

        self.assertEqual(len(offer(126, 96, 211)), 85)
        state.update({k: writing for k in range(126, 211)})
        self.assertEqual(offer(300, 96, 126), [])
        self.assertEqual(len(offer(0, 150, 126)), 150)
        self.assertEqual(len(offer(300, 96, 211)), 85)

    def test_priority_ignores_stale_keys_and_preserves_prefix(self):
        state = {2: SimpleNamespace(ref_cnt=0), 5: SimpleNamespace(ref_cnt=1)}
        args = dict(lookup=state.get, leased=[2, 5, 6], available=3, quota=2, position=int)
        self.assertEqual(admit([8, 4, 1, 3], **args), [1, 3])
        self.assertEqual(admit([8, 2, 1, 3], **args), [2, 1, 3])
        self.assertEqual(admit([2, 5], **args), [2, 5])
        self.assertEqual(admit([], **args), [])

    def test_stable_on_zero_admission(self):
        # No hard pin or extra slot is allocated when there is no offer.
        self.assertEqual(
            admit([4], lookup={}.get, leased=[], available=0, quota=0, position=int), []
        )
        a = AgentKV(protect=True).session("x", "job").begin(expect_tool=True)
        self.assertTrue(a.retain.startswith("di.reserve."))
        self.assertEqual(a.actions()[0]["action_type"], "cpu.retain")
        with self.assertRaises(ValueError):
            transfer_config(reserve_fraction=1)


class Bridge(unittest.TestCase):
    def test_signed_roundtrip(self):
        from agent_kv.bridge import Receiver, encode

        s = AgentKV().session("acme", "ticket")
        t = s.begin(expect_tool=True)
        key = bytes(range(32))
        message = encode(t, key, now=1000)
        receive = Receiver(key, clock=lambda: 1002)
        for bad in (message + "z", None, 12, "", message[:-4], message.replace("30.0", "10.0")):
            with self.assertRaises(ValueError):
                receive.receive(bad, t.cache_salt)
        with self.assertRaisesRegex(ValueError, "namespace"):
            receive.receive(message, "wrong")
        with self.assertRaisesRegex(ValueError, "Stale"):
            Receiver(key, clock=lambda: 1121).receive(message, t.cache_salt)
        self.assertEqual(receive.receive(message, t.cache_salt), t)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            receive.receive(message, t.cache_salt)

    def test_worker_input_shapes(self):
        from agent_kv.bridge import Receiver, fields

        key = bytes(range(32))
        receiver = Receiver(key)
        self.assertIsNone(receiver.extract({}))
        t = AgentKV().session("x", "s").begin(expect_tool=True)
        params = fields(t, key)
        request = {
            "extra_args": {
                "sampling_options": {"vllm_xargs": params["vllm_xargs"]},
                "nvext": params["nvext"],
            }
        }
        self.assertEqual(receiver.extract(request), t)
        raw = {"sampling_options": {"vllm_xargs": params["vllm_xargs"]}, "nvext": params["nvext"]}
        self.assertEqual(Receiver(key).extract(raw), t)

    def test_envelope_preserves_existing_fetch(self):
        from unittest.mock import patch

        t = AgentKV().session("x", "s").begin(expect_tool=True)
        module = SimpleNamespace(KvHintAction=SimpleNamespace, KvHintsEnvelope=SimpleNamespace)
        fetch = SimpleNamespace(action_type="kv.fetch")
        prior = SimpleNamespace(protocol_version="0.1", message_id="fetch-1", actions=[fetch])
        with patch.dict("sys.modules", {"vllm.v1.kv_hints": module}):
            merged = t.hints(prior)
            self.assertEqual(merged.message_id, "fetch-1")
            self.assertEqual(prior.actions, [fetch])
            self.assertEqual([a.action_type for a in merged.actions], ["kv.fetch", "cpu.retain"])
            prior.protocol_version = "0.2"
            with self.assertRaises(ValueError):
                t.hints(prior)

    def test_launch_plan(self):
        import json
        from pathlib import Path

        from agent_kv.launch import configure
        from benchmarks.pressure.serve import profile
        from infer.engine import cluster_plan
        from infer.pd import report

        plan = cluster_plan(profile(), "b", [0], False, Path("/tmp/example"))
        key = bytes(range(32)).hex()
        with self.assertRaisesRegex(ValueError, "DI_AGENT_BRIDGE_KEY"):
            configure(plan, "native")
        live = configure(plan, "int8", key=key)
        preview = configure(plan, "int8", preview=True)
        self.assertEqual(report({"worker": live[1]}), report({"worker": preview[1]}))
        self.assertNotIn("DI_AGENT_BRIDGE_KEY", live[0][1])
        self.assertEqual(key, live[1][1]["DI_AGENT_BRIDGE_KEY"])
        self.assertNotIn(key, json.dumps(report({"worker": live[1]})))
        self.assertNotIn("--kv-transfer-config", plan[1][0])
        self.assertIn("agent_kv.dynamo_worker", live[1][0])
        self.assertIn("--kv-transfer-config", live[1][0])
        for tp, kvcr in ((1, True), (1, False), (2, False)):
            other = cluster_plan(profile(), "a", [0, 1], kvcr, Path("/tmp/example"), tp=tp)
            with self.assertRaisesRegex(ValueError, "one TP1"):
                configure(other, "native", key=key)


class AgentCommands(unittest.TestCase):
    def test_dedicated_launch_with_default_and_custom_budgets(self):
        import json
        from pathlib import Path

        from agent_kv.__main__ import arguments, plan
        from benchmarks.agent_kv.serve import config

        for backend in ("native", "fused", "int8"):
            args = arguments(
                [
                    "agent-serve",
                    "--gpu",
                    "1",
                    "--backend",
                    backend,
                    "--plan",
                    "--cpu-bytes",
                    "4000000000",
                    "--reserve-fraction",
                    "0.45",
                ]
            )
            (front, fe), (worker, we) = plan(config(), args, Path("/tmp/di-test"))
            self.assertIn("dynamo.frontend", front)
            self.assertIn("agent_kv.dynamo_worker", worker)
            self.assertNotIn("DI_AGENT_BRIDGE_KEY", fe)
            self.assertNotIn("DI_AGENT_BRIDGE_KEY", we)
            kv = json.loads(worker[worker.index("--kv-transfer-config") + 1])
            params = kv["kv_connector_extra_config"]
            self.assertEqual(params["agent_backend"], backend)
            self.assertEqual(params["cpu_bytes_to_use"], 4000000000)
            self.assertEqual(params["agent_reserve_fraction"], 0.45)
            self.assertEqual(params["spec_module_path"], "agent_kv.spec")

        args = arguments(["agent-serve", "--gpu", "0", "--plan"])
        self.assertEqual(args.backend, "native")
        args.gpu = -1
        with self.assertRaisesRegex(ValueError, "GPU index"):
            plan(config(), args, Path("/tmp/di-test"))

    def test_chain_arguments(self):
        from agent_kv.__main__ import arguments

        args = arguments(["agent-test", "--host", "example", "--out", "unused", "--chain"])
        self.assertTrue(args.chain)
        self.assertEqual(args.repeats, 1)
        self.assertEqual(args.backend, "native")
