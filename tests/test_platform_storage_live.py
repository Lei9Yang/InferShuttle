"""Two real strict-join gateways, private loopback storage and synthetic backends."""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.coordinator import server_binary
from benchmarks.drill.harness import HOST, ROOT, stop_child, wait_for
from tests.test_platform_bootstrap_live import StrictGateway
from tests.test_platform_quota_live import _MESSAGES, _RESERVED, _SERVER


@contextmanager
def _node(folder, password, port=0):
    """A fresh directory per node. An explicit RDB restart reuses only its own directory."""
    from redis import Redis

    if not port:
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
    log = folder / "startup.log"
    with tempfile.TemporaryFile(dir=folder) as source, log.open("wb") as output:
        source.write(
            (
                f"bind {HOST}\nport {port}\nprotected-mode yes\ndaemonize no\n"
                f"requirepass {password}\nmasterauth {password}\n"
                'save ""\nappendonly no\ndbfilename checkpoint.rdb\nrepl-diskless-sync-delay 0\n'
            ).encode()
        )
        source.seek(0)
        child = subprocess.Popen(
            [str(server_binary(_SERVER)), "-"],
            cwd=folder,
            env={"PATH": os.defpath},
            stdin=source,
            stdout=output,
            stderr=subprocess.DEVNULL,
        )

        def started():
            if child.poll() is not None:
                raise RuntimeError("Disposable store failed to start")
            return b"Ready to accept connections" in log.read_bytes()

        try:
            # Never probe a port before this specific child has reported a successful bind.
            wait_for(started, "private store startup")
            with Redis(
                host=HOST, port=port, password=password, decode_responses=True, socket_timeout=5
            ) as client:
                if client.info("server")["process_id"] != child.pid:
                    raise RuntimeError("Unexpected storage process")
                yield child, port, client
        finally:
            stop_child(child)


class _Gateway(StrictGateway):
    def __init__(self, east, west, key, version):
        super().__init__(east, shared=True)
        self.backends = (east, west)
        self.api_key = key
        self.east_version = version

    def _config(self, folder):
        config = (
            super()._config(folder).replace('version="v1"', f'version="{self.east_version}"', 1)
        )
        # The inherited tenant has rpm=1. An independent tenant exercises TPM.
        # The third tenant always has budget, so a storage outage cannot hide behind 429s.
        return (
            config
            + f"""
[[tenants]]
id="tokens"
key_env="DI_STORAGE_TOKENS"
models=["chat"]
tpm={_RESERVED}
[[tenants]]
id="spare"
key_env="DI_STORAGE_SPARE"
models=["chat"]
"""
        )

    def send(self, key):
        return self.request(
            "/v1/chat/completions",
            key=key,
            body={"model": "chat", "messages": _MESSAGES, "max_tokens": 3},
        )


@unittest.skipUnless(_SERVER, "Set INFERSHUTTLE_TEST_REDIS_SERVER to a private test executable")
class StorageTests(unittest.TestCase):
    def setUp(self):
        self.password = secrets.token_hex(24)
        self.owner = secrets.token_hex(16)
        self.rpm, self.tpm, self.spare = (secrets.token_urlsafe(32) for _ in range(3))
        self.east = self.enterContext(LocalBackend("east", slots=2))
        self.west = self.enterContext(LocalBackend("west", slots=2))

    def directory(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory(prefix="di-storage-")))

    @contextmanager
    def pair(self, port, version="v1"):
        # The caller supplies a port obtained from _node, never a Redis URL or a database.
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "INFER_REDIS_URL": f"redis://:{self.password}@{HOST}:{port}/0",
            "DI_STORAGE_TOKENS": self.tpm,
            "DI_STORAGE_SPARE": self.spare,
        }
        with (
            patch.dict(os.environ, env, clear=True),
            _Gateway(self.east, self.west, self.rpm, version) as first,
            _Gateway(self.east, self.west, self.rpm, version) as second,
        ):
            self.assertNotEqual(first.status()["instance_id"], second.status()["instance_id"])
            yield first, second

    def limits(self, first, second):
        for gateway, key, reason in (
            (second, self.rpm, "rpm_limit"),
            (first, self.tpm, "tpm_limit"),
        ):
            denied = gateway.send(key)
            self.assertEqual(denied.status, 429)
            self.assertEqual(denied.json()["error"]["code"], reason)

    def prepare(self, first, second, *, upgrade):
        for gateway in (first, second):
            wait_for(lambda gateway=gateway: gateway.error() == "domain_uninitialized", "join")
        initial = first.bootstrap()
        self.assertTrue(initial["created"])
        self.initial_revision = initial["revision"]
        for gateway in (first, second):
            wait_for(lambda gateway=gateway: gateway.status()["ready"], "strict registration")
        self.assertEqual(first.send(self.rpm).status, 200)
        self.assertEqual(second.send(self.tpm).status, 200)
        self.limits(first, second)
        control = ("--pool", "east", "--owner", self.owner, "--revision")
        state = first.admin("fleet-drain", *control, initial["revision"], "--wait", "5")
        if upgrade:
            state = second.admin(
                "fleet-replace", *control, state["revision"], "--version", "v2", "--slots", "1"
            )
            self.assertFalse(state["pools"]["east"]["compatible"])
            self.assertEqual(state["pools"]["east"]["version"], "v2")
            self.assertEqual(state["pools"]["east"]["slots"], 1)
        self.assertEqual(state["domain_id"], initial["domain_id"])
        self.assertNotEqual(state["revision"], self.initial_revision)
        self.assertTrue(state["pools"]["east"]["draining"])
        self.assertTrue(state["pools"]["east"]["drain_owner"] == self.owner)
        for gateway in (first, second):
            wait_for(
                lambda gateway=gateway: (
                    gateway.status()["fleet"]["revision"] == state["revision"]
                ),
                "maintenance visible at both gateways",
            )
            self.assertTrue(gateway.status()["pools"]["west"]["ready"])
            # No more client traffic until the checkpoint or replication barrier.
            wait_for(
                lambda gateway=gateway: not gateway.status()["admission"]["chat_connections"],
                "all request settlements complete",
            )
        return state

    def unavailable(self, pair):
        before = self.east.requests, self.west.requests
        for gateway in pair:
            wait_for(lambda gateway=gateway: gateway.error() == "fleet_unavailable", "store loss")
            self.assertEqual(gateway.request("/livez").status, 200)
            self.assertEqual(gateway.request("/readyz").status, 503)
            self.assertEqual(gateway.status()["pools"]["west"]["health"], "ready")
            self.assertEqual(gateway.send(self.spare).status, 503)
        self.assertEqual((self.east.requests, self.west.requests), before)

    def verify(self, first, second, expected):
        # A new gateway can match v2 although the v1 gateway that replaced it could not.
        expected["pools"]["east"]["compatible"] = True
        check = [
            "./di",
            "fleet-check",
            "--resume-pool",
            "east",
            "--revision",
            expected["revision"],
        ]
        env = {"PATH": os.environ["PATH"], "DI_PYTHON": sys.executable}
        for index, gateway in enumerate((first, second)):
            wait_for(lambda gateway=gateway: gateway.status()["ready"], "west available")
            self.assertTrue(gateway.admin("fleet-status") == expected, "Shared state changed")
            self.assertEqual(gateway.status()["pools"]["east"]["blocked"], "pool_draining")
            env[f"CHECK_{index}"] = gateway.admin_key
            check.extend(("--base-url", gateway.root_url, "--key-env", f"CHECK_{index}"))
        receipt = subprocess.run(check, cwd=ROOT, env=env, timeout=15, capture_output=True)
        self.assertEqual(receipt.returncode, 0, "Pre-resume fleet-check failed")
        self.limits(first, second)
        before = self.east.requests
        self.assertEqual(first.send(self.spare).headers["x-infershuttle-pool"], "west")
        self.assertEqual(self.east.requests, before)
        headers = {"If-Match": expected["revision"], "X-Drain-Owner": self.owner}
        for action, extra, status, reason in (
            ("resume", {"If-Match": self.initial_revision}, 412, "stale_revision"),
            ("resume", {"X-Drain-Owner": secrets.token_hex(16)}, 409, "drain_owner_mismatch"),
            ("replace", {}, 409, "version_reused"),
        ):
            denied = second.request(
                f"/admin/fleet/pools/east/{action}",
                key=second.admin_key,
                headers=headers | extra,
                body={"version": "v1"} if action == "replace" else {},
            )
            self.assertEqual(denied.status, status)
            self.assertEqual(denied.json()["error"]["code"], reason)
        resumed = second.admin(
            "fleet-resume",
            "--pool",
            "east",
            "--owner",
            self.owner,
            "--revision",
            expected["revision"],
        )
        self.assertNotEqual(resumed["revision"], expected["revision"])
        first.admin("drain", "--pool", "west")
        wait_for(lambda: first.status()["pools"]["east"]["ready"], "east resumed")
        self.assertEqual(first.send(self.spare).headers["x-infershuttle-pool"], "east")

    def test_planned_promotion_after_replication_barrier_and_primary_fence(self):
        with (
            _node(self.directory(), self.password) as (old, port, primary),
            _node(self.directory(), self.password) as (_, new_port, replica),
        ):
            replica.execute_command("REPLICAOF", HOST, port)
            wait_for(
                lambda: replica.info("replication")["master_link_status"] == "up",
                "initial replication",
                timeout=15,
            )
            with self.pair(port) as pair:
                expected = self.prepare(*pair, upgrade=True)
                marker = secrets.token_hex(16)
                # WAIT covers writes on its own connection. Fence all earlier gateway writes
                # with this test-only marker after requests have settled.
                with primary.pipeline(transaction=False) as pipe:
                    result = pipe.set("storage:barrier", marker, ex=120).wait(1, 3000).execute()
                self.assertEqual(result, [True, 1])
                offset = primary.info("replication")["master_repl_offset"]
                wait_for(
                    lambda: replica.info("replication")["slave_repl_offset"] >= offset,
                    "replica applied the barrier",
                )
                self.assertEqual(replica.get("storage:barrier"), marker)
                stop_child(old)
                self.assertIsNotNone(old.poll())
                self.unavailable(pair)
                replica.execute_command("REPLICAOF", "NO", "ONE")
                wait_for(lambda: replica.info("replication")["role"] == "master", "promotion")
                self.unavailable(pair)  # Old endpoints do not silently choose a different writer.
            self.east.slots = 1  # Match the new manifest on both replacement processes.
            with self.pair(new_port, "v2") as restored:
                self.verify(*restored, expected)

    def test_explicit_rdb_restart_rejoins_without_resetting_or_reinitializing(self):
        folder = self.directory()
        with (
            _node(folder, self.password) as (old, port, store),
            self.pair(port) as pair,
        ):
            expected = self.prepare(*pair, upgrade=False)
            ids = [g.status()["instance_id"] for g in pair]
            self.assertTrue(store.save())
            self.assertGreater((folder / "checkpoint.rdb").stat().st_size, 0)
            stop_child(old)
            self.unavailable(pair)
            with _node(folder, self.password, port):
                self.verify(*pair, expected)
                self.assertEqual([g.status()["instance_id"] for g in pair], ids)
