"""Controller tests need neither Dynamo nor vLLM."""

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_kv.cluster import ClusterKV, Ticket
from agent_kv.cluster.directory import ATTEMPT_S, Directory
from agent_kv.cluster.launch import arguments, idle, plan, profile
from agent_kv.cluster.rpc import RankEndpoint, controller, rank_rpc
from agent_kv.cluster.worker import ClusterReceiver


class Replicas:
    def __init__(self):
        self.receipts = {}
        self.applied = []
        self.down = set()
        self.live = True

    def __call__(self, rank, action, **kw):
        if rank in self.down:
            raise ConnectionRefusedError
        if action == "receipt":
            return self.receipts.get((rank, kw["request"]), {"found": False})
        if action == "health":
            return dict(rank=rank, reachable=True)
        if action == "release":
            self.applied.append((rank, kw["lease"], kw["boot"]))
            return dict(released=True)
        return dict(
            alive=self.live,
            resident=3 if self.live else 0,
            usable=3 if self.live else 0,
            renewed=action == "renew" and self.live,
        )


class Handoff(unittest.TestCase):
    def setUp(self):
        self.now = 5.0
        self.dp = Replicas()
        self.key = os.urandom(32)
        self.d = Directory(2, self.dp, self.key, clock=lambda: self.now)
        self.h = self.d.open("org", "agent", mode="reserve")["handle"]

    def begin(self, cursor="", results=(), tool=True):
        return self.d.begin(self.h, cursor, results, tool)["request"]

    def serve(self, rid, rank=0, **changes):
        t = self.d.entries[self.h].pending
        row = dict(
            found=True,
            rank=rank,
            boot=f"worker-{rank}",
            lease=t.retain,
            resident=4,
            writing=0,
            remaining_s=30.0,
        )
        row.update(changes)
        row.setdefault("usable", row["resident"])
        self.dp.receipts[rank, rid] = row
        return row

    def first(self):
        rid = self.begin()
        self.serve(rid)
        r = self.d.finish(self.h, rid, ["tool"])
        self.assertTrue(r["acquired"])
        return rid, r["receipt"]["lease"]

    def test_ready_before_release_and_idempotent_replay(self):
        a, old = self.first()
        b = self.begin(a, ["tool"])
        self.assertFalse(self.d.finish(self.h, b, ["next"])["committed"])
        row = self.serve(b, 1, writing=2)
        self.assertFalse(self.d.finish(self.h, b, ["next"])["committed"])
        self.assertEqual(self.d.candidate(self.h, b)["writing"], 2)
        self.assertEqual(self.d.inspect(self.h, a)["rank"], 0)
        self.assertEqual(len(self.d.outbox), 0)
        row["writing"] = 0
        result = self.d.finish(self.h, b, ["next"])
        self.assertEqual((result["source"], result["owner"]), (0, 1))
        self.assertEqual(self.d.finish(self.h, b, ["next"]), result)
        with self.assertRaises(ValueError):
            self.d.finish(self.h, b, ["wrong"])
        self.assertNotEqual(old, row["lease"])
        self.d.flush()
        self.assertEqual(self.dp.applied, [(0, old, "worker-0")])
        c = self.begin(b, ["next"], False)
        self.serve(c, 0)
        self.assertTrue(self.d.finish(self.h, c)["closed"])
        self.d.flush()
        self.assertEqual(self.dp.applied[-1], (1, row["lease"], "worker-1"))
        self.assertEqual(self.d.health()["sessions"], 0)

    def test_slow_peer_cannot_commit_expired_grant(self):
        first = self.begin()
        self.serve(first, remaining_s=0.01)

        def delayed(rank, action, **kw):
            if rank == 1:
                self.now += 0.02
            return self.dp(rank, action, **kw)

        self.d.call = delayed
        out = self.d.finish(self.h, first, ["a"])
        self.assertFalse(out["acquired"])
        self.assertTrue(out["receipt"]["expired_in_transit"])
        self.d.cancel(self.h, first)
        with self.assertRaises(ValueError):
            self.d.finish(self.h, first, ["a"])

    def test_no_pages_keeps_source(self):
        a, old = self.first()
        b = self.begin(a, ["tool"])
        new = self.serve(b, 1, resident=0)["lease"]
        result = self.d.finish(self.h, b, ["more"])
        self.assertFalse(result["acquired"])
        self.assertEqual(result["owner"], 0)
        self.assertEqual(self.d.entries[self.h].owner.lease, old)
        self.d.flush()
        self.assertEqual(self.dp.applied, [(1, new, "worker-1")])

    def test_rejected_attempt_does_not_cancel_successor(self):
        a, old = self.first()
        b = self.begin(a, ["tool"])
        bad = self.serve(b, 1)["lease"]
        self.d.abort(self.h, b)
        self.assertEqual(self.d.entries[self.h].owner.lease, old)
        c = self.begin(a, ["tool"])
        good = self.serve(c, 1)["lease"]
        self.assertNotEqual(good, bad)
        with self.assertRaises(ValueError):
            self.d.finish(self.h, b, ["ignored"])
        self.d.finish(self.h, c, ["new"])
        self.d.flush()
        self.assertCountEqual(self.dp.applied, [(0, bad, ""), (1, bad, ""), (0, old, "worker-0")])
        self.assertEqual(self.d.entries[self.h].owner.lease, good)

    def test_ttl_and_offline_are_distinct(self):
        a, _ = self.first()
        self.assertTrue(self.d.inspect(self.h, a, True)["renewed"])
        self.dp.down.add(0)
        self.assertFalse(self.d.inspect(self.h, a, True)["reachable"])
        self.assertIsNotNone(self.d.entries[self.h].owner)
        self.dp.down.clear()
        self.dp.live = False
        self.assertFalse(self.d.inspect(self.h, a, True)["renewed"])
        self.assertIsNone(self.d.entries[self.h].owner)
        self.assertEqual(self.d.health()["sessions"], 1)
        self.begin(a, ["tool"], False)

    def test_retry_offline_rank_without_blocking_commit(self):
        a, old = self.first()
        b = self.begin(a, ["tool"])
        self.serve(b, 1)
        self.dp.down.add(0)
        self.assertEqual(self.d.finish(self.h, b, ["b"])["owner"], 1)
        self.d.flush()
        self.assertEqual(self.d.health()["revoking"], 1)
        self.dp.down.clear()
        self.d.sweep()
        self.assertEqual(self.dp.applied, [(0, old, "worker-0")])

    def test_discard_abandoned_attempt(self):
        a, old = self.first()
        b = self.begin(a, ["tool"])
        self.now += ATTEMPT_S + 1
        self.d.sweep()
        self.assertEqual(self.d.health()["pending"], 0)
        self.assertEqual(self.d.entries[self.h].owner.lease, old)
        self.assertCountEqual([i for i, _, _ in self.dp.applied], [0, 1])
        with self.assertRaises(ValueError):
            self.d.finish(self.h, b)
        self.now += 3601
        self.d.sweep()
        self.assertEqual(self.d.health()["sessions"], 0)
        self.now += 121
        self.d.sweep()
        self.assertFalse(self.d.entries)

    def test_overlap_parallel_results_cancel_and_reopen(self):
        with self.assertRaises(ValueError):
            self.d.open("org", "agent")
        self.d.open("org", "agent", "branch")
        self.d.open("other", "agent")
        rid = self.begin()
        with self.assertRaises(ValueError):
            self.begin()
        self.serve(rid)
        self.d.finish(self.h, rid, ["a", "b"])
        for invalid in (["b"], ["a", "a"], "ab", ["a", "b", "c"]):
            with self.assertRaises(ValueError):
                self.begin(rid, invalid)
        late = self.begin(rid, ["b", "a"])
        with self.assertRaises(ValueError):
            self.d.cancel(self.h, rid)
        self.d.cancel(self.h, late)
        renewed = self.d.open("org", "agent")
        self.assertNotEqual(renewed["handle"], self.h)
        with self.assertRaises(ValueError):
            self.d.finish(self.h, late)
        self.d.flush()
        self.assertEqual(len(self.dp.applied), 3)

    def test_receipt_is_checked_against_ticket_and_rank(self):
        a = self.begin()
        self.serve(a, lease="foreign")
        with self.assertRaises(ValueError):
            self.d.finish(self.h, a)
        self.serve(a, rank=0)
        self.serve(a, rank=1)
        with self.assertRaises(ValueError):
            self.d.finish(self.h, a)
        self.assertEqual(self.d.health()["pending"], 1)

    def test_cancel_while_rank_rpc_pending(self):
        a = self.begin()
        self.serve(a)

        def racing(rank, action, **kw):
            if rank == 0 and action == "receipt":
                self.d.cancel(self.h, a)
            return self.dp(rank, action, **kw)

        self.d.call = racing
        with self.assertRaisesRegex(ValueError, "Cancelled"):
            self.d.finish(self.h, a, ["next"])
        self.assertEqual(self.d.health()["sessions"], 0)

    def test_lookup_requires_active_return_fresh_source_and_no_native_hint(self):
        a, old = self.first()
        sid = self.d.entries[self.h].sid
        logs = []

        def source(rank, action, **kw):
            logs.append((rank, action, kw))
            return dict(rank=rank, boot="worker-0", hashes=[9, 11], remaining_s=5)

        self.d.call = source

        def lookup(rank, action, **kw):
            self.assertEqual(rank, -1)
            return self.d.offer(action, **kw)

        receiver = ClusterReceiver(self.key, lookup=lookup)
        self.assertEqual(self.d.offer("offer", sid=sid, request=a), {})
        ticket = Ticket(**self.d.begin(self.h, a, ["tool"]))
        body, _ = ticket.direct()
        turn = receiver.extract(dict(sampling_options=body, nvext=body["nvext"]))
        self.assertEqual(turn.offer(argparse.Namespace(actions=[object()])), {})
        for name, rid in ((sid, "wrong"), ("wrong", ticket.request)):
            self.assertEqual(self.d.offer("offer", sid=name, request=rid), {})
        self.assertEqual(logs, [])
        self.assertEqual(turn.offer(None), dict(rank=0, hashes=[9, 11]))
        self.assertEqual(logs, [(0, "offer", dict(boot="worker-0", lease=old))])
        for changes in [dict(boot="new"), dict(remaining_s=0.0), dict(rank=1), dict(hashes=[])]:
            self.d.call = lambda *a, new=changes, **kw: {**source(*a, **kw), **new}
            self.assertEqual(turn.offer(None), {})

        def delayed(*args, **kw):
            self.now += 6
            return source(*args, **kw)

        self.d.call = delayed
        self.assertEqual(turn.offer(None), {})

        def racing(*args, **kw):
            self.d.cancel(self.h, ticket.request)
            return source(*args, **kw)

        self.d.call = racing
        self.assertEqual(turn.offer(None), {})
        self.assertEqual(turn.offer(None), {})

    def test_lookup_loss_fails_open_and_unrelated_turns_never_fetch(self):
        def drop(*args, **kw):
            raise TimeoutError

        t = Ticket(**self.d.begin(self.h, "", expect_tool=True))
        body, _ = t.direct()
        calls = []
        turn = ClusterReceiver(self.key, lookup=lambda *a, **kw: calls.append(a)).extract(
            dict(sampling_options=body, nvext=body["nvext"])
        )
        self.assertEqual(turn.offer(None), {})
        self.assertFalse(calls)
        self.serve(t.request)
        self.d.finish(self.h, t.request, ["a"])
        n = Ticket(**self.d.begin(self.h, t.request, ["a"]))
        body, _ = n.direct()
        turn = ClusterReceiver(self.key, lookup=drop).extract(
            dict(sampling_options=body, nvext=body["nvext"])
        )
        self.assertEqual(turn.offer(None), {})
        self.d.call = drop
        self.assertEqual(self.d.offer("offer", sid=turn.session_id, request=n.request), {})
        self.assertTrue(self.d.entries[self.h].owner)

    def test_namespaces_and_untrusted_controls(self):
        salts = []
        receiver = ClusterReceiver(self.key)
        for org, mode in [("a", "plain"), ("b", "lease"), ("b", "reserve")]:
            handle = self.d.open(org, "work", branch=mode, mode=mode)["handle"]
            ticket = Ticket(**self.d.begin(handle, "", expect_tool=True))
            body, headers = ticket.direct()
            self.assertNotIn("extra_headers", body)
            self.assertIn("extra_headers", ticket.options["extra_body"])
            req = dict(sampling_options=body, nvext=body["nvext"])
            turn = receiver.extract(req)
            self.assertEqual(headers["X-Dynamo-Session-ID"], turn.session_id)
            self.assertEqual(turn.retain is None, mode == "plain")
            self.assertNotIn(body["vllm_xargs"]["di_agent_kv"], repr(ticket))
            salts.append(turn.cache_salt)
            with self.assertRaises(ValueError):
                receiver.extract(req)
        self.assertNotEqual(salts[0], salts[1])
        self.assertEqual(salts[1], salts[2])
        for kind in ("cpu.release", "cpu.retain", "di.cluster.turn"):
            with self.assertRaises(ValueError):
                receiver.extract({"kv_hint": {"actions": [{"action_type": kind}]}})
        self.assertIsNone(
            receiver.extract({"kv_hint": {"actions": [{"action_type": "kv.fetch"}]}})
        )

    @unittest.skipUnless(os.getenv("DI_LIVE") == "1", "loopback integration requires DI_LIVE=1")
    def test_private_controller_and_rank_rpc(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as root:
            rpc = rank_rpc(root)
            rank = RankEndpoint(root, 0, lambda action, **kw: self.dp(0, action, **kw))
            try:
                d = Directory(2, rpc, self.key)
                token = os.urandom(32).hex()
                with controller(d, 0, token) as port:
                    with self.assertRaisesRegex(RuntimeError, "401"):
                        ClusterKV(port, "bad").health()
                    api = ClusterKV(port, token)
                    self.assertEqual(
                        [i["reachable"] for i in api.health()["ranks"]], [True, False]
                    )
                    session = api.session("acme", "sdk", mode="plain")
                    t = session.begin()
                    self.dp.receipts[0, t.request] = dict(
                        found=True, rank=0, boot="worker", lease=None, resident=0
                    )
                    self.assertTrue(session.finish(t)["closed"])
                    self.assertEqual(api.health()["sessions"], 0)
            finally:
                rank.close()


class Plans(unittest.TestCase):
    def test_kvcr_unchanged_with_scoped_adapter(self):
        p = argparse.ArgumentParser()
        arguments(p)
        args = p.parse_args(["--gpus", "1,3", "--qwen8b", "--gpu-blocks", "136"])
        cfg = profile(args)
        with patch.dict(os.environ, DI_AGENT_CONTROL_TOKEN="never_forward"):
            commands = plan(cfg, args, Path("/tmp/di"), os.urandom(32))
        front, fe = commands["frontend"]
        work, we = commands["worker"]
        self.assertNotIn("DI_AGENT_CONTROL_TOKEN", we)
        self.assertTrue(0 < int(we["DYN_SYSTEM_PORT"]) <= 32767)
        self.assertNotIn("DI_AGENT_BRIDGE_KEY", fe)
        self.assertEqual(fe["DYN_ROUTER_WORKER_SELECTION_POLICY"], "kvcr")
        self.assertIn("agent_kv.cluster.worker", work)
        kv = json.loads(work[work.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]
        self.assertTrue(kv["self_describing_kv_events"])
        self.assertEqual(kv["spec_name"], "AgentTieringSpec")
        self.assertEqual(kv["secondary_tiers"][0]["type"], "kvcr")
        self.assertFalse(kv["secondary_tiers"][0]["opportunistic_query"])
        self.assertEqual(len(kv["secondary_tiers"][0]["control_ports"]), 2)
        self.assertNotIn("DI_AGENT_OFFER_DIR", we)
        args.lease_fetch = True
        enabled = plan(cfg, args, Path("/tmp/di"), os.urandom(32))
        self.assertEqual(enabled["worker"][1]["DI_AGENT_OFFER_DIR"], "/tmp/di")
        self.assertNotIn("DI_AGENT_OFFER_DIR", enabled["frontend"][1])
        with (
            patch.dict(cfg["clusters"]["a"], metrics_port=33701),
            self.assertRaisesRegex(ValueError, "32767"),
        ):
            plan(cfg, args, Path("/tmp/di"))
        with (
            patch.dict(cfg["clusters"]["a"], metrics_port=args.control_port),
            self.assertRaisesRegex(ValueError, "distinct"),
        ):
            plan(cfg, args, Path("/tmp/di"))
        args.gpus = [0]
        with self.assertRaises(ValueError):
            plan(cfg, args, Path("/tmp/di"))

    def test_remote_replay_must_preserve_the_experiment_settings(self):
        import shlex

        from agent_kv.cluster.launch import serving_profile
        from benchmarks.cluster_kv.gateway import command

        p = argparse.ArgumentParser()
        arguments(p)
        for fields in ([], ["--lease-fetch"], ["--opportunistic-query"]):
            args = p.parse_args(
                ["--gpus", "0,1", "--qwen8b", "--gpu-blocks", "136", "--pool-slots", "0", *fields]
            )
            args.host, args.remote_dir, args.ssh_config = "gpu-host", "example/project", None
            node = profile(args)["clusters"][args.name]
            cmd = command(args, node)
            remote = shlex.split(cmd[-1].split(" && exec ")[1])
            replay = p.parse_args(remote[remote.index("benchmarks.cluster_kv.gateway") + 1 :])
            self.assertEqual(
                json.loads(json.dumps(serving_profile(replay))), serving_profile(args)
            )

    def test_low_utilization_does_not_permit_active_processes(self):
        with (
            patch(
                "agent_kv.cluster.launch.gpu_table",
                return_value={0: {"used_mib": 12, "gpu_util_pct": 0}},
            ),
            patch(
                "agent_kv.cluster.launch.subprocess.check_output",
                side_effect=["0, GPU-0\n", "GPU-0, 222\n"],
            ),
            self.assertRaises(RuntimeError),
        ):
            idle([0])
