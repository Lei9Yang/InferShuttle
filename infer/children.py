"""Scoped lifetime for foreground services, including worker subprocesses."""

import contextlib
import os
import signal
import socket
import subprocess
import sys
import time

from .config import LOOPBACK, ROOT


def check_ports(ports):
    for port in ports:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((LOOPBACK, port))
            except OSError as exc:
                raise ValueError(f"Loopback port {port} unavailable: {exc}") from exc


def _stop_requested(signum, _frame):
    raise KeyboardInterrupt


class Services:
    def __init__(self, label, *, grace_period=0):
        self.procs = []
        self.tunnels = None
        self.grace_period = grace_period
        self.run = ROOT / ".run" / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        self.run.mkdir(mode=0o700, parents=True)
        self.signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __enter__(self):
        self.old = {sig: signal.signal(sig, _stop_requested) for sig in self.signals}
        return self

    def add(self, label, cmd, env=None):
        log = self.run / (label + ".log")
        with log.open("wb") as out:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.procs.append((proc, log))
        print(f"  {label}: pid={proc.pid}  {log.relative_to(ROOT)}", flush=True)

    def check(self):
        if self.tunnels is not None:
            self.tunnels.check()
        for p, log in self.procs:
            if p.poll() is not None:
                raise RuntimeError(f"{log.stem} exited with {p.returncode}. See {log}")

    def wait(self):
        while True:
            self.check()
            time.sleep(1)

    def __exit__(self, *_):
        for sig in self.signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if self.tunnels is not None:
                self.tunnels.close()
            # Signal only process groups created by this invocation.
            # Darwin may return EPERM for a no-longer-existing process group.
            # The gateway and ssh have no detached ranks. Linux may have engine children.
            linux = sys.platform.startswith("linux")
            groups = {p.pid for p, _ in self.procs if linux or p.poll() is None}
            # Drain each Dynamo supervisor before interrupting its TP workers.
            if self.grace_period:
                for proc, _ in self.procs:
                    if proc.poll() is None:
                        with contextlib.suppress(ProcessLookupError):
                            proc.terminate()
                deadline = time.monotonic() + self.grace_period
                while time.monotonic() < deadline:
                    if all(p.poll() is not None for p, _ in self.procs):
                        break
                    time.sleep(0.1)
            for sig, seconds in ((signal.SIGTERM, 12), (signal.SIGKILL, 4)):
                for pgid in groups:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pgid, sig)
                end = time.monotonic() + seconds
                while groups and time.monotonic() < end:
                    for proc, _ in self.procs:
                        if proc.poll() is not None and not linux:
                            groups.discard(proc.pid)
                    for pgid in groups.copy() if linux else ():
                        try:
                            os.killpg(pgid, 0)
                        except ProcessLookupError:
                            groups.remove(pgid)
                    if groups:
                        time.sleep(0.2)
        finally:
            for sig, handler in self.old.items():
                signal.signal(sig, handler)
        print("Stopped project services.", flush=True)
