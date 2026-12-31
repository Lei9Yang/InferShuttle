"""Local process and loopback coverage. No SSH server, credentials or GPU required."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from infer.client import chat, models
from infer.config import LOOPBACK, ROOT
from infer.gateway import backends, local_key, proxy_config
from infer.tunnels import MAX_BACKOFF, READY_TTL, TunnelFleet, ready_deadlines, retry_delay
from tests.test_gateway_live import Stub
from tests.test_scheduler import defaults
from tests.test_token_scheduler import make_codec


def eventually(condition, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := condition():
            return value
        time.sleep(0.03)
    raise AssertionError(f"Timed out waiting for {condition!r}")


def state(folder):
    path = folder / "tunnels.json"
    return json.loads(path.read_text()) if path.exists() else {}


class TunnelTests(unittest.TestCase):
    def test_only_explicit_managed_proxies_enable_the_guard_for_baseline(self):
        cfg = defaults()
        plain = proxy_config(cfg, ["a", "b"])
        managed = proxy_config(cfg, ["a", "b"], managed=True)
        self.assertNotIn("callbacks", plain["litellm_settings"])
        self.assertEqual(
            managed["litellm_settings"]["callbacks"], ["infer.scheduler.hook.handler"]
        )
        self.assertEqual(
            managed["general_settings"].pop("health_check_staleness_threshold"), READY_TTL
        )
        for key in ("router_settings", "general_settings", "model_list"):
            self.assertEqual(plain[key], managed[key])

    def test_recording_keeps_strict_waits_and_critical_ssh_children(self):
        cfg = defaults()
        for target in ("a", "b"):
            cfg["clusters"][target]["ssh_host"] = f"fake-{target}"
        with (
            patch("infer.gateway.Services") as mock,
            patch("infer.gateway.check_ports"),
            patch("infer.gateway.wait_ready") as wait,
            patch("infer.scheduler.telemetry.Collector") as collector,
        ):
            svc = mock.return_value.__enter__.return_value
            svc.tunnels = None
            with backends(cfg, ["a", "b"], tunnels=True, metrics=True, record=True, managed=True):
                self.assertEqual([c.args[0] for c in svc.add.call_args_list], ["ssh-a", "ssh-b"])
                self.assertEqual(wait.call_count, 2)
                collector.return_value.__enter__.return_value.wait.assert_called_once_with(svc)

    def test_capped_backoff_and_stale_or_invalid_state(self):
        for failures, cap in ((1, 0.5), (2, 1), (12, MAX_BACKOFF), (100000, MAX_BACKOFF)):
            delay = retry_delay(failures)
            self.assertGreaterEqual(delay, 0.8 * cap)
            self.assertLessEqual(delay, cap)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            self.assertEqual(ready_deadlines(path), {})
            for data in ("bad", "null", '{"a":"unknown"}'):
                path.write_text(data)
                self.assertEqual(ready_deadlines(path), {})
            now = time.monotonic()
            path.write_text(
                json.dumps(
                    {
                        "a": {"state": "ready", "at": now},
                        "b": {"state": "ready", "at": now - READY_TTL},
                        "c": {"state": "ready", "at": now + 600},
                        "d": {"state": "backoff", "at": now},
                    }
                )
            )
            self.assertEqual(ready_deadlines(path), {"a": now + READY_TTL})

    def test_gateway_startup_requires_one_verified_backend(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("infer.tunnels.check_ports", side_effect=ValueError("private details")),
            patch("infer.tunnels.retry_delay", return_value=30),
            patch("infer.tunnels.subprocess.Popen") as popen,
        ):
            fleet = TunnelFleet(defaults(), {"a": ["unused"]}, Path(tmp), metrics=False)
            fleet.start()
            try:
                eventually(lambda: state(Path(tmp)).get("cluster-a"))
                with self.assertRaisesRegex(TimeoutError, "No forwarded backend"):
                    fleet.wait_ready(timeout=0.05)
                self.assertNotIn("private details", fleet.path.read_text())
                popen.assert_not_called()
            finally:
                fleet.close()

    @unittest.skipUnless(os.name == "posix", "the gateway uses POSIX sessions")
    def test_real_children_restart_independently_and_stop_during_backoff(self):
        children = []

        def spawn(*args, **kwargs):
            proc = popen(*args, **kwargs)
            children.append(proc)
            return proc

        popen = subprocess.Popen
        cfg = defaults()
        cmds = {t: [sys.executable, "-B", "-c", "import time; time.sleep(30)"] for t in "ab"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("infer.tunnels.check_ports"),
            patch("infer.tunnels.models", return_value=[cfg["model"]["name"]]),
            patch("infer.tunnels.subprocess.Popen", side_effect=spawn),
            patch("infer.tunnels.PROBE_INTERVAL", 0.05),
            patch("infer.tunnels.retry_delay", side_effect=[0.08, 0.08, 30]) as retry,
        ):
            folder = Path(tmp)
            fleet = TunnelFleet(cfg, cmds, folder, metrics=False)
            fleet.start()
            try:
                fleet.wait_ready(timeout=3)
                eventually(lambda: len(ready_deadlines(fleet.path)) == 2)
                original = state(folder)["cluster-a"]["pid"]
                for attempt in range(3):
                    old = state(folder)["cluster-b"]["pid"]
                    next(child for child in children if child.pid == old).terminate()
                    if attempt < 2:
                        eventually(
                            lambda old=old: (
                                state(folder)["cluster-b"].get("pid") not in (old, None)
                            )
                        )
                    else:
                        eventually(lambda: state(folder)["cluster-b"].get("retry_in") == 30)
                    self.assertEqual(state(folder)["cluster-a"]["pid"], original)
                    self.assertIn("cluster-a", ready_deadlines(fleet.path))
                fleet.check()
            finally:
                fleet.close()
            self.assertEqual(len(children), 4)
            self.assertEqual([call.args[0] for call in retry.call_args_list], [1, 2, 3])
            self.assertTrue(all(child.poll() is not None for child in children))
            self.assertTrue(all(not thread.is_alive() for thread in fleet.threads))
            self.assertEqual({v["state"] for v in state(folder).values()}, {"stopped"})


class ForwardedBackend(Stub):
    """Even a backend serving the wrong model will answer chat if the guard lets it."""

    def do_GET(self):
        target = self.server.tag[-1]
        if self.path == "/v1/models":
            if self.headers.get("Authorization") != f"Bearer test-{target}":
                self.send_error(401)
                return
            name = "wrong" if Path("wrong-" + target).exists() else self.server.model
            data = json.dumps({"data": [{"id": name}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif Path("no-metrics").exists():
            self.send_error(503)
        else:
            super().do_GET()

    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer test-{self.server.tag[-1]}":
            self.send_error(401)
            return
        with Path("calls").open("a") as f:
            print(self.server.tag, file=f)
        super().do_POST()


def fake_ssh():
    target = sys.argv[-1]
    assert target in ("fake-a", "fake-b")
    assert "LITELLM_MASTER_KEY" not in os.environ and "DI_API_KEY_A" not in os.environ
    target = target[-1]
    if Path("offline-" + target).exists():
        sys.exit(23)
    ports = [sys.argv[n + 1].split(":") for n, arg in enumerate(sys.argv) if arg == "-L"]
    with ExitStack() as stack:
        for local, port, remote, _ in ports:
            assert local == remote == LOOPBACK
            server = stack.enter_context(
                ThreadingHTTPServer((LOOPBACK, int(port)), ForwardedBackend)
            )
            server.tag, server.queue = "cluster-" + target, 0
            server.model = defaults()["model"]["name"]
            threading.Thread(target=server.serve_forever, daemon=True).start()
        with Path("children").open("a") as f:
            print(os.getpid(), file=f)
        threading.Event().wait(180)


class LocalLiteLLM:
    """Launch the real gateway in an isolated copy, with a fake ssh on PATH."""

    def launch(self, *args, targets="a,b"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        shutil.copy2(ROOT / "di", root / "di")
        shutil.copytree(
            ROOT / "infer", root / "infer", ignore=shutil.ignore_patterns("__pycache__")
        )
        (root / "configs").mkdir()
        shutil.copy2(ROOT / "configs/lab.toml", root / "configs/lab.toml")
        # Only test doubles and the launcher utilities are on PATH. An actual ssh
        # client cannot be invoked even if the simulated command fails to start.
        for tool in ("bash", "dirname"):
            (root / tool).symlink_to(shutil.which(tool))
        (root / "ssh").write_text('#!/bin/sh\nexec "$DI_PYTHON" -B "$MOCK_SSH" "$@"\n')
        (root / "ssh").chmod(0o700)
        with ExitStack() as stack:
            ports = []
            for _ in range(5):
                s = stack.enter_context(socket.socket())
                s.bind((LOOPBACK, 0))
                ports.append(s.getsockname()[1])
        self.port, a, b, ma, mb = ports
        (root / "configs/local.toml").write_text(
            f"[gateway]\nport={self.port}\n"
            f"[clusters.a]\nlocal_port={a}\nmetrics_port={ma}\n"
            f"[clusters.b]\nlocal_port={b}\nmetrics_port={mb}\n"
            "[scheduler]\npoll_seconds=0.1\ntimeout_seconds=0.2\nstale_seconds=0.5\n"
        )
        env = dict(
            HOME=str(root),
            PATH=str(root),
            DI_PYTHON=sys.executable,
            PYTHONPATH=os.pathsep.join((str(root), str(ROOT))),
            MOCK_SSH=str(Path(__file__).resolve()),
            DI_SSH_HOST_A="fake-a",
            DI_SSH_HOST_B="fake-b",
            DI_API_KEY_A="test-a",
            DI_API_KEY_B="test-b",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            LITELLM_TELEMETRY="False",
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
        )
        if "token-aware" in args:
            env["DI_TOKENIZER_FILE"] = str(make_codec(root / "tiny.json"))
        (root / "offline-b").touch()
        with (root / "cli.log").open("wb") as out:
            self.cli = subprocess.Popen(
                ["./di", *args, "--targets", targets],
                cwd=root,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        self.addCleanup(self.stop)
        self.folder = eventually(
            lambda: next((root / ".run").glob("*-*/tunnels.json"), None)
        ).parent
        self.alias = defaults()["model"]["alias"]

    def stop(self):
        if self.cli.poll() is None:
            self.cli.terminate()
        self.cli.wait(timeout=20)
        for pid in (self.root / "children").read_text().splitlines():
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)
        self.assertEqual({v["state"] for v in state(self.folder).values()}, {"stopped"})
        self.assertEqual(self.cli.returncode, 130, (self.root / "cli.log").read_text())

    def status(self, target, expected):
        def check():
            self.assertIsNone(self.cli.poll(), (self.root / "cli.log").read_text())
            return state(self.folder).get("cluster-" + target, {}).get("state") == expected

        eventually(check, timeout=40)

    def disconnect(self, target):
        (self.root / ("offline-" + target)).touch()
        pid = state(self.folder)["cluster-" + target]["pid"]
        self.assertIn(str(pid), (self.root / "children").read_text().splitlines())
        os.kill(pid, signal.SIGTERM)
        self.status(target, "backoff")

    def start_gateway(self, strategy, *, checks=False, trace=False, targets="a,b"):
        options = [] if checks else ["--no-health-checks"]
        if trace:
            options.append("--trace")
        self.launch("gateway", "--tunnels", "--strategy", strategy, *options, targets=targets)
        self.status("a", "ready")

        def started():
            self.assertIsNone(self.cli.poll(), (self.root / "cli.log").read_text())
            try:
                self.key = local_key(root=self.root)
                return self.alias in models(self.port, timeout=1, token=self.key)
            except (OSError, RuntimeError, ValueError):
                return False

        eventually(started, timeout=100)


@unittest.skipUnless(os.environ.get("DI_LIVE") == "1", "set DI_LIVE=1 for local CLI tests")
class LiveTunnelTests(LocalLiteLLM, unittest.TestCase):
    def test_single_target_rejects_unverified_model(self):
        self.start_gateway("baseline", targets="a")
        self.assertEqual(chat(self.port, self.alias, "test", token=self.key)["text"], "cluster-a")
        (self.root / "wrong-a").touch()
        self.status("a", "probing")
        time.sleep(0.15)
        with self.assertRaisesRegex(RuntimeError, "HTTP (429|503)"):
            chat(self.port, self.alias, "test", token=self.key)
        self.assertEqual((self.root / "calls").read_text().splitlines(), ["cluster-a"])

    def test_standalone_forwarder(self):
        self.launch("tunnels", "--no-metrics")
        self.status("a", "ready")
        self.status("b", "backoff")
        self.disconnect("a")
        (self.root / "offline-b").unlink()
        self.status("b", "ready")
        self.assertFalse((self.root / ".run/gateway.key").exists())

    def exercise_gateway(self, strategy, *, checks=False):
        self.start_gateway(strategy, checks=checks)

        def send(stream=False):
            return chat(self.port, self.alias, "same-session", token=self.key, stream=stream)[
                "text"
            ]

        self.assertEqual(send(), "cluster-a")
        self.assertEqual(send(True), "cluster-a")
        (self.root / "offline-b").unlink()
        self.status("b", "ready")
        if checks:
            time.sleep(0.15)
            for _ in range(6):
                self.assertEqual(send(), "cluster-a")
        self.disconnect("a")
        time.sleep(0.15)

        def recovered():
            try:
                return send(True)
            except RuntimeError as exc:
                # A native health verdict can predate the recovered link.
                if checks and "HTTP 429" in str(exc):
                    return False
                raise

        self.assertEqual(eventually(recovered, timeout=READY_TTL + 2), "cluster-b")
        (self.root / "no-metrics").touch()
        (self.root / "offline-a").unlink()
        (self.root / "wrong-a").touch()
        self.status("a", "probing")
        time.sleep(0.8)  # let even the last successful metrics sample expire
        for _ in range(5):
            self.assertEqual(send(), "cluster-b")
        (self.root / "wrong-b").touch()
        self.status("b", "probing")
        time.sleep(0.15)
        before = (self.root / "calls").read_text()
        with self.assertRaisesRegex(RuntimeError, "HTTP (429|503)"):
            send()
        if not checks:  # native probes also issue completions directly to deployments
            self.assertEqual((self.root / "calls").read_text(), before)
        (self.root / "wrong-a").unlink()
        self.status("a", "ready")
        time.sleep(0.15)
        self.assertEqual(send(True), "cluster-a")

    def test_baseline_affinity_and_recovery(self):
        self.exercise_gateway("baseline")

    def test_baseline_native_health_and_affinity(self):
        self.exercise_gateway("baseline", checks=True)

    def test_load_aware_recovery(self):
        self.exercise_gateway("load-aware")

    def test_token_aware_recovery(self):
        self.exercise_gateway("token-aware")


if __name__ == "__main__":
    fake_ssh()
