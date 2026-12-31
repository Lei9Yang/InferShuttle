"""Run a single benchmark on idle GPUs. Stop our process tree if another user arrives."""

import argparse
import contextlib
import os
import signal
import subprocess
import time

from agent_kv.cluster.launch import belongs_to, idle, processes
from infer.config import parse_gpus


def stop(signum, _frame):
    raise InterruptedError(f"Received signal {signum}")


def run(gpus, command, timeout):
    if not command or timeout <= 0:
        raise ValueError("A command and positive timeout are required")
    for _ in range(3):
        idle(gpus)
        time.sleep(2)
    idle(gpus)
    print("IDLE", gpus, flush=True)
    start = time.monotonic()
    # The enclosed program may own more process groups (e.g. Dynamo). Give
    # Services.__exit__ a chance to drain them before touching this group.
    p = subprocess.Popen(command, start_new_session=True)
    try:
        while p.poll() is None:
            if any(not belongs_to(pid, {p.pid}) for pid in processes(gpus)):
                raise RuntimeError("GPU contention. Stopping only this benchmark")
            if time.monotonic() - start > timeout:
                raise TimeoutError("Benchmark timeout")
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=2)
        return p.returncode
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if p.poll() is None:
            p.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=75)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(1)
        p.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, type=parse_gpus)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    raise SystemExit(run(args.gpus, args.command, args.timeout))


if __name__ == "__main__":
    main()
