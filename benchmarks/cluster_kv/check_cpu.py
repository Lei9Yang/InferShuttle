"""CPU-only contract test. Two native CPU managers, real hint parsers and local RPC.

The secondary only parses KVCR hints. No GPU, model, peer transport, or host
tensor is allocated. Never count this test as evidence of a remote transfer.
"""

import json
import os
import secrets
import tempfile
import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace

from agent_kv.cluster import ClusterKV
from agent_kv.cluster.directory import Directory
from agent_kv.cluster.rpc import controller, rank_rpc
from agent_kv.cluster.worker import ClusterReceiver


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__:
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' and Python assertions enabled")
    from kvcr.hints.dispatcher import _HINT_TYPES
    from kvcr.hints.parser import parse_hints
    from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
    from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

    from agent_kv.cluster.tier import Observation, attach, peer_hint
    from agent_kv.cluster.worker import MARKER

    registry = {h.action_type: h for h in _HINT_TYPES}
    fetch = KvHintAction(
        action_type="kv.fetch",
        action_id="fetch",
        action_version=registry["kv.fetch"].version,
        payload={"source_control_endpoint": "tcp://127.0.0.1:9999", "block_hashes": [11, 22]},
    )
    upstream = KvHintsEnvelope(protocol_version="0.1", message_id="test", actions=[fetch])

    def envelope(src, hashes):
        tag = KvHintAction(
            action_type=MARKER,
            action_id="test-tag",
            action_version="1.0",
            payload=dict(request="test", retain="", offer=dict(rank=src, hashes=hashes)),
        )
        return KvHintsEnvelope(protocol_version="0.1", message_id="test", actions=[tag])

    obs = Observation("test", None, 0)
    ports = (1234, 5678)
    for source, blocks in [
        (0, [11]),
        (2, [11]),
        (-1, [11]),
        (True, [11]),
        (1, []),
        (1, [0, -1]),
        (1, [True]),
        (1, [2**64]),
        (1, [11, 11]),
        (1, list(range(1025))),
    ]:
        assert peer_hint(envelope(source, blocks), obs, 0, ports) is None
        assert not obs.lease_fetch
    good = envelope(1, [11, 22])
    native = KvHintsEnvelope(
        protocol_version="0.1", message_id="test", actions=[fetch, *good.actions]
    )
    assert peer_hint(native, obs, 0, ports).actions == [fetch]
    assert not obs.lease_fetch
    filled = peer_hint(good, obs, 0, ports)
    assert obs.lease_fetch == 2 and len(filled.actions) == 1
    assert filled.actions[0].payload == dict(
        source_control_endpoint="tcp://127.0.0.1:5678", block_hashes=[11, 22]
    )
    valid, rejected = parse_hints(filled, registry)
    assert not rejected and len(valid) == 1 and valid[0].block_hashes == {11, 22}
    parsed = []

    def secondary(ctx):
        if ctx.kv_hints is not None:
            valid, rejected = parse_hints(ctx.kv_hints, registry)
            assert not rejected and len(valid) == 1 and valid[0].block_hashes == {11, 22}
            parsed.append(ctx.req_id)

    with ExitStack() as stack:
        root = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
        ranks = []
        for r in range(2):
            mgr = SimpleNamespace(
                primary_tier=CPUOffloadingManager(num_chunks=10),
                secondary_tiers=[SimpleNamespace(on_new_request=secondary)],
                lock=threading.Lock(),
                _request_load_sources={},
                shutdown=lambda: None,
            )
            ranks.append(attach(mgr, r, 0.6, root))
            stack.callback(mgr.shutdown)
        key, token = secrets.token_bytes(32), secrets.token_hex(32)
        receiver = ClusterReceiver(key)
        directory = Directory(2, rank_rpc(root), key)
        port = stack.enter_context(controller(directory, 0, token))
        api = ClusterKV(port, token)
        trigger = StoreTrigger.ON_COMPUTE

        def store(ticket, r, prefix, count, *, peer=False, delay=False, skip=0):
            body, headers = ticket.direct()
            turn = receiver.extract(dict(sampling_options=body, nvext=body["nvext"]))
            assert headers["X-Dynamo-Session-ID"] == turn.session_id
            env = turn.hints(upstream if peer else None)
            ctx = ReqContext(req_id="serve-" + ticket.request, kv_hints=env)
            keys = [make_offload_key(bytes([prefix, i]) * 16, 0) for i in range(count)]
            rank = ranks[r]
            cpu = rank.primary
            for i, k in enumerate(keys):
                ctx.set_offload_key_position(k, (i + 1) * 64)
            with rank.manager.lock:
                rank.manager.secondary_tiers[0].on_new_request(ctx)
                assert ctx.kv_hints is env
                cpu.on_new_request(ctx)
                assert ctx.kv_hints is env
                result = cpu.prepare_store(keys[skip:], ctx, trigger=trigger)
                assert result is not None
                cpu.on_request_finished(ctx)

            def complete():
                with rank.manager.lock:
                    cpu.complete_store(result.keys_to_store, ctx, trigger=trigger)
                return len(result.keys_to_store)

            return complete if delay else complete()

        def check_leases(expected):
            end = time.monotonic() + 2
            while True:
                directory.flush()
                summary = api.health()
                current = [r["leases"] for r in summary["ranks"]]
                if current == expected and summary["revoking"] == 0:
                    return summary
                if time.monotonic() > end:
                    raise AssertionError((expected, summary))
                time.sleep(0.02)

        s = api.session("org", "handoff", mode="reserve")
        first = s.begin(expect_tool=True)
        assert store(first, 0, 1, 6) == 6
        a = s.finish(first, calls=["tool1"])
        assert a["owner"] == 0 and a["receipt"]["resident"] == 6
        assert s.inspect(renew=True)["renewed"]
        check_leases([1, 0])

        noise = api.session("other", "interference", mode="plain")
        other = noise.begin()
        assert store(other, 0, 2, 10) == 4
        assert noise.finish(other)["receipt"]["skipped"] == 6
        assert s.inspect()["resident"] == 6

        second = s.begin(expect_tool=True, results=["tool1"])
        finish_writes = store(second, 1, 1, 7, peer=True, delay=True)
        r = api.call("finish", handle=s.handle, request=second.request, calls=["tool2"])
        assert not r["committed"] and s.inspect()["rank"] == 0
        assert finish_writes() == 7
        b = s.finish(second, calls=["tool2"])
        assert b["owner"] == 1 and b["source"] == 0 and b["receipt"]["fetch"] == 2
        assert len(parsed) == 1 and a["receipt"]["boot"] != b["receipt"]["boot"]
        check_leases([0, 1])
        rejected = s.begin(expect_tool=True, results=["tool2"])
        store(rejected, 0, 3, 4)
        s.abort(rejected)
        check_leases([0, 1])
        assert s.inspect()["rank"] == 1

        late = s.begin(expect_tool=True, results=["tool2"])
        s.cancel(late)
        check_leases([0, 0])
        store(late, 0, 3, 4)
        check_leases([0, 0])
        assert s.inspect()["closed"]

        # Prefix hit served entirely on the GPU. The CPU layer only sees
        # the new tail in prepare_store, but the grant must cover all pages.
        reuse = api.session("org", "prefix")
        t = reuse.begin(expect_tool=True)
        store(t, 0, 11, 5)
        assert reuse.finish(t, calls=["read"])["receipt"]["usable"] == 5
        nxt = reuse.begin(expect_tool=True, results=["read"])
        assert store(nxt, 0, 11, 6, skip=5) == 1
        assert reuse.finish(nxt, calls=["again"])["receipt"]["usable"] == 6
        check_leases([1, 0])
        # New rank sees only a suffix. Releasing the source would be wrong.
        tail = reuse.begin(expect_tool=True, results=["again"])
        assert store(tail, 1, 12, 6, skip=5) == 1
        hold = reuse.finish(tail, calls=["done"])
        assert not hold["acquired"] and hold["owner"] == 0 and not hold["receipt"]["usable"]
        check_leases([1, 0])
        reuse.cancel()
        check_leases([0, 0])

        short = api.session("org", "expiry", ttl_s=0.2)
        exp = short.begin(expect_tool=True)
        store(exp, 1, 4, 4)
        assert short.finish(exp, calls=["tool3"])["acquired"]
        time.sleep(0.24)
        assert not short.inspect(renew=True)["alive"]
        short.cancel()
        summary = check_leases([0, 0])
        assert summary["sessions"] == summary["pending"] == 0
        assert all(row["writing"] == 0 for row in summary["ranks"])
        for row in summary["ranks"]:
            del row["boot"]
        print(
            json.dumps(
                dict(
                    test="native-CPU-contract",
                    parsed_fetch=len(parsed),
                    transferred=False,
                    **summary,
                ),
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
