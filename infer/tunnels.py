"""Supervise independent foreground SSH forwards for long-running gateways only."""

import contextlib
import http.client
import json
import os
import random
import signal
import subprocess
import threading
import time

from .children import check_ports
from .client import models

PROBE_TIMEOUT = 1.0
PROBE_INTERVAL = 1.0
READY_TTL = 5.0
STABLE_SECONDS = 30.0
MAX_BACKOFF = 30.0


def retry_delay(failures):
    """Jitter separate links and cap both the exponent and sleep on long outages."""
    cap = min(MAX_BACKOFF, 0.5 * 2 ** min(failures - 1, 6))
    return random.uniform(0.8 * cap, cap)


def ready_deadlines(path):
    """Read one atomic snapshot. A stuck probe cannot keep a link ready forever."""
    try:
        state = json.loads(path.read_text())
        now = time.monotonic()
        return {
            name: row["at"] + READY_TTL
            for name, row in state.items()
            if row["state"] == "ready" and 0 <= now - row["at"] < READY_TTL
        }
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return {}


def _reap(proc):
    # Own the whole session, including any ProxyCommand subprocess.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return


class TunnelFleet:
    """One supervisor per target. Loss of one SSH session never stops its siblings."""

    def __init__(self, cfg, commands, folder, *, metrics):
        self.path = folder / "tunnels.json"
        self.cfg = cfg
        self.commands = commands
        self.metrics = metrics
        self.threads = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = {}

    def start(self):
        for target in self.commands:
            thread = threading.Thread(
                target=self._run, args=(target,), name=f"ssh-{target}", daemon=True
            )
            thread.start()
            self.threads.append(thread)
        print(f"  SSH link status: {self.path}", flush=True)

    def check(self):
        for thread in self.threads:
            if not thread.is_alive() and not self.stop.is_set():
                raise RuntimeError(f"{thread.name} supervisor stopped. See {self.path.parent}")

    def wait_ready(self, timeout=35):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            if ready_deadlines(self.path):
                return
            time.sleep(0.1)
        raise TimeoutError(f"No forwarded backend serves the configured model. See {self.path}")

    def cancel(self):
        # Synchronize with the final pre-spawn check, including a retry already due.
        with self.lock:
            self.stop.set()

    def close(self):
        self.cancel()
        for thread in self.threads:
            thread.join()

    def _publish(self, target, state, **fields):
        name = f"cluster-{target}"
        with self.lock:
            previous = self.state.get(name, {}).get("state")
            self.state[name] = {"state": state, "at": time.monotonic(), **fields}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state))
            tmp.replace(self.path)
        if previous != state:
            details = " ".join(f"{key}={value}" for key, value in fields.items())
            print(f"  {name}: {state} {details}".rstrip(), flush=True)

    def _spawn(self, target):
        node = self.cfg["clusters"][target]
        ports = [node["local_port"]]
        if self.metrics:
            ports.append(node["metrics_port"])
        check_ports(ports)
        log = self.path.with_name(f"ssh-{target}.log")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("DI_API_KEY_") and k != "LITELLM_MASTER_KEY"
        }
        with self.lock, log.open("wb") as out:
            if self.stop.is_set():
                return None
            return subprocess.Popen(
                self.commands[target],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _probe(self, target):
        port = self.cfg["clusters"][target]["local_port"]
        token = os.getenv(f"DI_API_KEY_{target.upper()}")
        try:
            return self.cfg["model"]["name"] in models(port, timeout=PROBE_TIMEOUT, token=token)
        except (
            OSError,
            RuntimeError,
            TypeError,
            KeyError,
            ValueError,
            http.client.HTTPException,
        ):
            return False

    def _watch(self, target, proc):
        """Return whether the new connection ever stayed healthy long enough."""
        since = None
        stable = False
        while not self.stop.is_set() and proc.poll() is None:
            ok = self._probe(target)
            if self.stop.is_set() or proc.poll() is not None:
                break
            self._publish(target, "ready" if ok else "probing", pid=proc.pid)
            since = (since or time.monotonic()) if ok else None
            if since is not None and time.monotonic() - since >= STABLE_SECONDS:
                stable = True
            # wait() wakes on SSH exit, even between HTTP probes.
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=PROBE_INTERVAL)
        return stable

    def _run(self, target):
        failures = 0
        try:
            while not self.stop.is_set():
                try:
                    proc = self._spawn(target)
                except (OSError, ValueError) as exc:
                    error = type(exc).__name__  # No SSH aliases, paths or backend data.
                else:
                    if proc is None:
                        return
                    try:
                        if self._watch(target, proc):
                            failures = 0
                        error = proc.returncode
                    finally:
                        _reap(proc)
                if not self.stop.is_set():
                    failures += 1
                    delay = retry_delay(failures)
                    self._publish(target, "backoff", error=error, retry_in=round(delay, 3))
                    self.stop.wait(delay)
        finally:
            self._publish(target, "stopped")
