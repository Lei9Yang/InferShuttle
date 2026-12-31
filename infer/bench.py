"""Small, closed-loop session workload for repeatable routing checks."""

import http.client
import math
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .client import chat


def percentiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95)}


def workload(
    port,
    model,
    token,
    *,
    sessions,
    turns,
    concurrency,
    prefix_id=None,
    session_ids=None,
    turn_offset=0,
):
    if min(sessions, turns, concurrency) < 1:
        raise ValueError("sessions, turns and concurrency must all be positive")
    workers = min(concurrency, sessions)

    def run_session(index):
        sid = session_ids[index] if session_ids is not None else uuid.uuid4().hex
        # A fixed-width number at the front isolates each arm's cache without
        # changing the prompt shape. Session affinity uses an independent ID.
        ref = sid if prefix_id is None else f"{prefix_id:012d} {index:06d}"
        prefix = f"Reference {ref}. " + "This is a repeated cache prefix. " * 12
        records = []
        for turn in range(turns):
            try:
                result = chat(
                    port,
                    model,
                    sid,
                    token=token,
                    stream=True,
                    prompt=prefix + f"Turn {turn_offset + turn + 1}. Answer only OK. /no_think",
                )
                records.append({k: v for k, v in result.items() if k != "text"})
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                records.append({"error": type(exc).__name__})
        return records

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(run_session, range(sessions)))
    seconds = time.monotonic() - start
    return groups, seconds


def summarize(groups, seconds, model, workers):
    sessions = len(groups)
    turns = len(groups[0])
    records = [r for group in groups for r in group]
    ok = [r for r in records if "error" not in r]
    routes = [[r["deployment"] for r in g if "deployment" in r] for g in groups]
    comparable = [r for r in routes if len(r) > 1]
    return {
        "model": model,
        "sessions": sessions,
        "turns": turns,
        "concurrency": workers,
        "success": len(ok),
        "failed": len(records) - len(ok),
        "error_types": dict(Counter(r["error"] for r in records if "error" in r)),
        "duration_s": round(seconds, 3),
        "successful_requests_per_s": round(len(ok) / seconds, 2),
        "ttft_ms": percentiles([r["ttft_ms"] for r in ok]),
        "latency_ms": percentiles([r["elapsed_ms"] for r in ok]),
        "requests_by_deployment": dict(Counter(r["deployment"] for r in ok if "deployment" in r)),
        "comparable_sessions": len(comparable),
        "sessions_with_route_change": sum(len(set(r)) > 1 for r in comparable)
        if comparable
        else None,
    }


def bench(port, model, token, *, sessions, turns, concurrency):
    groups, seconds = workload(
        port, model, token, sessions=sessions, turns=turns, concurrency=concurrency
    )
    return summarize(groups, seconds, model, min(sessions, concurrency))
