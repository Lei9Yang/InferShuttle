"""CLI entry point for ./di capacity."""

import argparse
import asyncio
import json
import os
import sys
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

from .compare import compare
from .gateways import endpoints, gateway_layout
from .probe import PREFIX_MODES, PROFILES, run_window
from .report import DEFAULTS, SOURCES, number, summarize, validate_policy


def _parser():
    parser = argparse.ArgumentParser(
        prog="di capacity", description="Measure a pool's SLO goodput."
    )
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="replay one or more bounded fixed-rate SSE windows")
    run.add_argument(
        "--base-url",
        action="append",
        required=True,
        help="API root ending in /v1. Repeat for round robin.",
    )
    run.add_argument(
        "--key-env",
        action="append",
        help="bearer key environment variable, once per URL in order",
    )
    run.add_argument(
        "--topology-id",
        help="public label for the ordered gateway set, required for multiple URLs",
    )
    for key in ("model", "pool", "hardware", "config-id"):
        run.add_argument(
            "--" + key, required=True, help="public identifier, written to the report"
        )
    run.add_argument("--phase", default="healthy")
    run.add_argument("--source", choices=SOURCES, default="unspecified")
    run.add_argument(
        "--prefix-mode",
        choices=PREFIX_MODES,
        default="unique",
        help="fresh prompt identifiers per window (default) or replay by seed",
    )
    run.add_argument("--profile", choices=PROFILES, default="mixed")
    run.add_argument("--rates", required=True, help="comma-separated offered requests per second")
    run.add_argument("--requests", type=int, default=40, help="arrivals per rate")
    run.add_argument("--max-inflight", type=int, default=32)
    run.add_argument("--timeout-s", type=float, default=30)
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--short-input", type=int, default=16, help="synthetic padding words")
    run.add_argument("--long-input", type=int, default=512, help="synthetic padding words")
    run.add_argument("--seed", type=int, default=1, help="incremented once per window")
    run.add_argument("--out", type=Path, required=True, help="new private directory")
    report = commands.add_parser("report", help="summarize complete samples from JSONL files")
    report.add_argument("samples", nargs="+", type=Path)
    report.add_argument("--out", type=Path, help="new JSON file (default stdout)")
    for sub in (run, report):
        for key, default in DEFAULTS.items():
            sub.add_argument(
                "--" + key.replace("_", "-"),
                type=int if key == "min_requests" else float,
                default=default,
                help="default %(default)s",
            )
    gate = commands.add_parser(
        "compare", help="compare reports, exit 0 pass / 1 regression / 2 invalid"
    )
    gate.add_argument("baseline", type=Path)
    gate.add_argument("candidate", type=Path)
    gate.add_argument("--tolerance", type=float, default=0.05)
    return parser


def _read_samples(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def _write(report, path=None):
    text = json.dumps(report, indent=2, allow_nan=False)
    if path is None:
        print(text)
    else:
        with path.open("x", encoding="utf-8") as output:
            print(text, file=output)


async def _run(args, policy):
    import httpx

    count = len(args.base_url)
    gateway_layout(count, args.topology_id)
    endpoints(args.base_url)
    if args.key_env and len(args.key_env) != count:
        raise ValueError("specify one --key-env per --base-url, or omit for anonymous access")
    headers = [{} for _ in range(count)]
    for i, env_name in enumerate(args.key_env or ()):
        key = os.environ.get(env_name)
        if not key or not key.isascii() or any(not c.isprintable() or c.isspace() for c in key):
            raise ValueError("expected a bearer key in the specified environment variable")
        headers[i]["Authorization"] = "Bearer " + key
    try:
        rates = [float(v) for v in args.rates.split(",")]
    except ValueError as exc:
        raise ValueError("expected a comma-separated list of rates") from exc
    for rate in rates:
        number(rate, "rate", 0.01, 10_000)
    number(len(rates), "number of windows", 1, 100)
    number(len(rates) * args.requests, "total requests", 1, 100_000)
    number(args.requests, "requests per window", count, 100_000)
    number(args.seed, "seed", 0, 2**31 - len(rates))
    number(args.max_inflight, "max_inflight", 1, 1024)
    options = {
        key: value
        for key, value in vars(args).items()
        if key not in (*policy, "out", "rates", "action", "key_env", "seed", "base_url")
    }
    prefix = uuid.uuid4().hex[:12]
    args.out.mkdir(mode=0o700, parents=True)
    limits = httpx.Limits(
        max_connections=args.max_inflight, max_keepalive_connections=args.max_inflight
    )
    samples = args.out / "samples.jsonl"
    async with AsyncExitStack() as stack:
        routes = []
        for url, auth in zip(args.base_url, headers, strict=True):
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url=url,
                    headers=auth,
                    limits=limits,
                    trust_env=False,
                    follow_redirects=False,
                )
            )
            routes.append((client, url))
        if count == 1:
            options.update(client=routes[0][0], base_url=routes[0][1])
        else:
            options["gateways"] = routes
        with samples.open("x", encoding="utf-8") as log:
            for i, rate in enumerate(rates):
                rows = await run_window(
                    **options, window=f"{prefix}-{i}", rate=rate, seed=args.seed + i
                )
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=log)
                log.flush()
    report = summarize(_read_samples([samples]), **policy)
    _write(report, args.out / "report.json")
    _write({"schema_version": report["schema_version"], "capacity": report["capacity"]})


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.action == "compare":
            result = compare(
                json.loads(args.baseline.read_text(encoding="utf-8")),
                json.loads(args.candidate.read_text(encoding="utf-8")),
                tolerance=args.tolerance,
            )
            _write(result)
            return int(result["status"] == "regression")
        policy = validate_policy(**{key: getattr(args, key) for key in DEFAULTS})
        if args.action == "run":
            asyncio.run(_run(args, policy))
        else:
            _write(summarize(_read_samples(args.samples), **policy), args.out)
        return 0
    except (ValueError, ImportError) as exc:
        print(f"capacity: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"capacity: {exc.strerror or 'I/O error'}", file=sys.stderr)
    return 2
