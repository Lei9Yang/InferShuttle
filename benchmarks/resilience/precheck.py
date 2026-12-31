"""Compare a measured withdrawal with the same live gateways. Never drain or send prompts."""

import asyncio
import json
import re
import time
from functools import partial
from pathlib import Path

import httpx

from benchmarks.capacity.gateways import gateway_fingerprint
from benchmarks.capacity.report import number
from infer.platform.check import PrivateParser, add_origins, check, credentials

from .batch import MAX_TRIALS
from .fleet_report import manifest_for, tag
from .report import phase
from .sweep import maintenance_check, sweep


def _args(argv):
    parser = PrivateParser(
        prog="./di resilience precheck", description=__doc__, allow_abbrev=False
    )
    add_origins(parser)
    parser.add_argument(
        "--batch", type=Path, required=True, help="original fleet-sweep directory"
    )
    parser.add_argument("--plan-sha256", help="pin the exact plan bytes from a trusted copy")
    parser.add_argument("--check-pool", required=True, help="pool to take out of service")
    parser.add_argument("--check-rate", type=float, required=True, help="tested total requests/s")
    parser.add_argument(
        "--max-age-s", type=int, required=True, help="maximum age from the first trial start"
    )
    parser.add_argument(
        "--require-idle", action="store_true", help="require zero queue, active and reserved work"
    )
    args = parser.parse_args(argv)
    number(args.max_age_s, "max_age_s", 1, integer=True)
    number(args.check_rate, "rate", 0.01, 10_000)
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,119}", args.check_pool):
        raise ValueError
    if args.plan_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", args.plan_sha256):
        raise ValueError
    return args


def _load(directory):
    # Read the collector layout only. Do not consume summaries or use file mtimes.
    plan, runs = directory / "plan.json", directory / "runs"
    if (
        directory.is_symlink()
        or plan.is_symlink()
        or not plan.is_file()
        or runs.is_symlink()
        or not runs.is_dir()
        or any(p.name == "partial.json" for p in directory.iterdir())
    ):
        raise ValueError
    paths = []
    for path in runs.iterdir():
        if (
            len(paths) >= MAX_TRIALS
            or not re.fullmatch(r"[0-9]{3}\.json", path.name)
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ValueError
        paths.append(path)
    if sorted(p.name for p in paths) != [f"{i + 1:03}.json" for i in range(len(paths))]:
        raise ValueError
    return sweep(sorted(paths), plan=plan)


def _verify(report, idle, index, local, fleet):
    """Executed on both sides of the fleet-check barrier, without extra GETs."""
    conditions = report["conditions"]
    key = f"g{index}"
    if gateway_fingerprint(local["instance_id"]) != conditions["gateway_fingerprints"][key]:
        yield "different_gateway"
    if tag(local["revision"]) != conditions["local_revisions"][key]:
        yield "different_local_revision"
    if fleet["domain_id"] != conditions["domain_id"]:
        yield "different_domain"
    if tag(fleet["revision"]) != report["final_revision_id"]:
        yield "different_restore_revision"
    model = conditions["model"]
    if manifest_for(fleet["pools"], model) != conditions["manifest"]:
        yield "different_manifest"
    if local["effective_strategy"][model] != conditions["strategy"]["effective_strategy"]:
        yield "different_strategy"
    admission = local["admission"]
    if admission["closed"] is not False:
        yield "admission_closed"
    if idle:
        counts = [admission[k] for k in ("chat_connections", "active", "queued", "tokens")]
        for pool, entry in fleet["pools"].items():
            here = local["pools"][pool]
            counts.extend(
                (here["in_flight"], here["in_flight_tokens"], entry["in_flight"], entry["tokens"])
            )
        if not all(type(n) is int and n == 0 for n in counts):
            yield "work_in_progress"


def _now_ms():
    return time.time_ns() // 1_000_000


def _evidence_age(report, max_age_s):
    now = _now_ms()
    start, finish = report["started_utc_ms"], report["finished_utc_ms"]
    if start is None or finish is None:
        return "missing_timestamps"
    if finish > now:
        return "future_evidence"
    if now - start > max_age_s * 1000:
        return "expired_evidence"
    return None


def _evaluate(args, keys, report):
    result = dict(
        status="unknown",
        revision=None,
        check_rate=args.check_rate,
        require_idle=args.require_idle,
        plan_sha256=report["plan_sha256"],
        live="not_checked",
    )
    if args.plan_sha256 is not None and args.plan_sha256 != report["plan_sha256"]:
        return dict(result, reason="plan_mismatch")
    decision = maintenance_check(report, args.check_rate, args.check_pool)
    if decision["status"] == "unknown":
        return dict(result, reason=decision["reason"])
    conditions = report["conditions"]
    if len(args.base_url) != conditions["gateway_count"]:
        return dict(result, reason="gateway_count_mismatch")
    if reason := _evidence_age(report, args.max_age_s):
        return dict(result, reason=reason)
    target = report["by_pool"][args.check_pool]
    window = next(level for level in report["levels"] if level["rate"] == args.check_rate)
    stages = [trial["phases"][phase(args.check_pool)] for trial in window["trials"]]
    result.update(
        check_pool=args.check_pool,
        policy=conditions["policy"],
        min_goodput_fraction=report["min_goodput_fraction"],
        started_utc_ms=report["started_utc_ms"],
        finished_utc_ms=report["finished_utc_ms"],
        highest_verified_rate=target["highest_verified_rate"],
        without_pool=dict(
            met=sum(s["met"] for s in stages),
            planned=sum(s["planned"] for s in stages),
            worst_goodput_rps=min(s["goodput_rps"] for s in stages),
        ),
    )
    if decision["status"] == "block":
        return dict(
            result, status="block", reason="capacity_failed", first_stop=target["first_stop"]
        )
    if keys is None:
        return dict(result, status="error", reason="invalid_credentials")
    witness = partial(_verify, report, args.require_idle)
    state = asyncio.run(check(args, keys, verify=witness))
    result.update(live=state["status"], gateways=state["gateways"])
    if state["status"] != "pass":
        return dict(result, reason="fleet_mismatch")
    # A slow status endpoint must not extend the lifetime of the measurements.
    if reason := _evidence_age(report, args.max_age_s):
        return dict(result, reason=reason)
    return dict(result, status="pass", revision=state["revision"])


def main(argv):
    try:
        args = _args(argv)
        keys = credentials(args)
    except (ValueError, httpx.InvalidURL):
        print(json.dumps(dict(status="error", reason="invalid_arguments", revision=None)))
        return 2
    try:
        result = _evaluate(args, keys, _load(args.batch))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        result = dict(status="unknown", reason="invalid_batch", revision=None, live="not_checked")
    except (KeyboardInterrupt, asyncio.CancelledError):
        print(json.dumps(dict(status="unknown", reason="interrupted", revision=None)))
        return 130
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 2 if result["status"] == "error" else int(result["status"] != "pass")
