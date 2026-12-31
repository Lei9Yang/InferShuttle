"""Real Mac LiteLLM -> loopback SSH -> Dynamo -> vLLM Agent KV smoke test."""

import argparse
import contextlib
import json
import os
import secrets
import shlex
import subprocess
import threading
from pathlib import Path

from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.gateway import proxy_command, tunnel_command

from .serve import config


@contextlib.contextmanager
def service(args, cfg, key):
    node = cfg["clusters"]["b"]
    node.update(ssh_host=args.host, ssh_config=args.ssh_config)
    check_ports([node["local_port"], cfg["gateway"]["port"]])
    command = tunnel_command("b", node)
    command.remove("-N")
    command.append(
        "cd "
        + shlex.quote(args.remote_dir)
        + " && exec "
        + shlex.join(
            [
                ".venv-engine/bin/python",
                "-B",
                "-u",
                "-m",
                "benchmarks.agent_kv.serve",
                "--gpu",
                str(args.gpu),
                "--backend",
                args.backend,
            ]
        )
    )
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    ready = threading.Event()
    events = []

    def pump():
        try:
            with (args.out / "service.log").open("x", buffering=1) as out:
                for line in proc.stdout:
                    if line.startswith("AGENT_EVENT "):
                        events.append(json.loads(line.removeprefix("AGENT_EVENT ")))
                    else:
                        print(line.rstrip(), flush=True)
                        out.write(line)
                    if line.strip() == "AGENT_READY":
                        ready.set()
        finally:
            ready.set()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        proc.stdin.write(key.hex() + "\n")
        proc.stdin.flush()
        if not ready.wait(960) or proc.poll() is not None or not reader.is_alive():
            raise RuntimeError("Dynamo startup failed. Check the agent-http logs")
        yield events
    finally:
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        try:
            code = proc.wait(timeout=80)
        except subprocess.TimeoutExpired:
            proc.terminate()
            code = proc.wait(timeout=12)
        reader.join(10)
        proc.stdout.close()
        with (args.out / "events.jsonl").open("x") as f:
            for e in events:
                f.write(json.dumps(e, separators=(",", ":")) + "\n")
        if code:
            raise RuntimeError(f"Worker supervisor exited with code {code}")


def main(args):
    os.umask(0o077)
    if args.cold_retry and not args.chain:
        raise ValueError("--cold-retry needs --chain")
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = config()
    if not 1 <= args.repeats <= 100:
        raise ValueError("Expect 1–100 rounds")
    (args.out / "config.json").write_text(
        json.dumps(
            dict(
                backend=args.backend,
                repeats=args.repeats,
                chain=args.chain,
                cold_retry=args.cold_retry,
                gpu_blocks=136,
                cpu_bytes=0 if args.backend == "gpu" else 2_000_000_000,
                reserve_fraction=0.60,
                model=cfg["model"]["name"],
            ),
            indent=2,
        )
        + "\n"
    )
    key = secrets.token_bytes(32)
    with service(args, cfg, key) as events, Services("agent-gateway") as svc:
        if args.chain:
            from .chain import replay
        else:
            from .http_trial import replay

        token = "sk-" + secrets.token_hex(32)
        svc.add("litellm", *proxy_command(cfg, ["b"], svc.run, token, checks=False))
        wait_ready(svc, cfg["gateway"]["port"], cfg["model"]["alias"], 135, token=token)
        rows = replay(args, cfg, token, key)
    trace = [e for e in events if e["event"] == "bridge"]
    expected = [r["request"] for r in rows]
    if [e["request"] for e in trace] != expected:
        raise RuntimeError(
            f"Only {len(trace)}/{len(expected)} Agent KV controls reached the worker"
        )
    if any(not e["session_forwarded"] for e in trace):
        raise RuntimeError("Dynamo session header missing")
    if args.cold_retry:
        print(
            "Rejected responses before retry",
            sum(r["phase"] == "rejected" for r in rows),
            flush=True,
        )
    failed = sum(r.get("ok") is False and r.get("phase") != "rejected" for r in rows)
    print("Failed agent steps", failed, flush=True)
    print("VERIFIED", len(rows), "HTTP requests with signed controls", flush=True)


def add_arguments(parser):
    parser.add_argument("--host", required=True)
    parser.add_argument(
        "--chain", action="store_true", help="Validate three dependent tool calls per session"
    )
    parser.add_argument(
        "--cold-retry",
        action="store_true",
        help="On a verifiably invalid field, retry one model response without the previous KV",
    )
    parser.add_argument("--ssh-config")
    parser.add_argument("--remote-dir", default="distributed-infer")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--backend", choices=("native", "fused", "int8", "gpu"), default="native")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    main(parser.parse_args())
