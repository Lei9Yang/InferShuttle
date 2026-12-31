"""Paired gateway A/B test with real background requests sent directly to a cluster."""

import http.client
import json
import os
import secrets
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import mean

from .bench import percentiles, summarize, workload
from .client import request, smoke
from .gateway import BASE_PAIR, backends, start_proxies


def scenarios(value):
    selected = [s.strip() for s in value.split(",")]
    allowed = {"balanced", "busy-a", "busy-b"}
    if not set(selected) <= allowed or len(selected) != len(set(selected)):
        raise ValueError(f"Expected distinct values from {sorted(allowed)}")
    return selected


def order(repeat):
    return BASE_PAIR if repeat % 2 == 0 else BASE_PAIR[::-1]


def transitions(before, after):
    """Pair the last turn of one phase with the first of the next by session index."""
    return dict(
        Counter(
            f"{prev[-1]['deployment']} -> {cur[0]['deployment']}"
            for prev, cur in zip(before, after, strict=True)
            if "deployment" in prev[-1] and "deployment" in cur[0]
        )
    )


@contextmanager
def background(cfg, target, count):
    """Closed-loop load, excluded from foreground counts. Always drain before changing target."""
    if target is None:
        yield []
        return
    stop = threading.Event()
    events = []
    port = cfg["clusters"][target]["local_port"]
    key = os.getenv(f"DI_API_KEY_{target.upper()}")
    body = {
        "model": cfg["model"]["name"],
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": "List the numbers 1 through 300, one per line, without skipping any. /no_think",
            }
        ],
    }

    def loop():
        while not stop.is_set():
            try:
                result = request(port, "/v1/chat/completions", body, token=key, timeout=40)
                tokens = int(result["usage"]["completion_tokens"])
                if tokens <= 0:
                    raise ValueError("No background tokens")
                events.append((time.monotonic(), tokens))
            except (
                OSError,
                RuntimeError,
                http.client.HTTPException,
                ValueError,
                KeyError,
                TypeError,
            ):
                events.append((time.monotonic(), 0))
                stop.wait(0.25)

    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = [pool.submit(loop) for _ in range(count)]
        try:
            yield events
        finally:
            stop.set()
            for job in jobs:
                job.result()


def wait_for_load(collector, services, target, timeout=18):
    """Require consecutive new observations. Do not label a load test without load."""
    began = time.monotonic()
    deadline = began + timeout
    previous = dict.fromkeys(("cluster-a", "cluster-b"), began)
    settled = 0
    while time.monotonic() < deadline:
        services.check()
        state = collector.current()
        if all(n in state and state[n]["at"] > stamp for n, stamp in previous.items()):
            ready = all(
                (r["running"] + r["waiting"] > 0) == (name == f"cluster-{target}")
                for name, point in state.items()
                for r in point["ranks"]
            )
            settled = settled + 1 if ready else 0
            if settled >= 2:
                return
            previous = {n: s["at"] for n, s in state.items()}
        time.sleep(0.1)
    raise TimeoutError(f"Could not verify background condition for {target or 'idle'}")


def read_log(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def window_stats(folder, start, end, events, trace="decisions.jsonl"):
    samples = [s for s in read_log(folder / "samples.jsonl") if start <= s["time"] < end]
    stats = {}
    for name in ("cluster-a", "cluster-b"):
        points = [s["sample"] for s in samples if s["deployment"] == name and s["sample"]]
        if not points:
            raise RuntimeError(f"No live samples for {name} in timed interval")
        ranks = [r for p in points for r in p["ranks"]]
        stats[name] = {
            "samples": len(points),
            "ranks": len(points[-1]["ranks"]),
            "mean_running_per_rank": round(mean(r["running"] for r in ranks), 3),
            "mean_waiting_per_rank": round(mean(r["waiting"] for r in ranks), 3),
            "max_waiting": max(r["waiting"] for r in ranks),
            "peak_kv_fraction": round(max(r["kv"] for r in ranks), 6),
            "scrape_ms": percentiles([p["scrape_ms"] for p in points]),
        }
    decisions = [r for r in read_log(folder / trace) if start <= r["at"] < end]
    completions = [n for t, n in events if start <= t < end]
    return {
        "workers": stats,
        "scrape_errors": sum(bool(s["error"]) for s in samples),
        "background_success": sum(n > 0 for n in completions),
        "background_failures": completions.count(0),
        "background_output_tokens": sum(completions),
        "decisions": dict(Counter(d["reason"] for d in decisions)),
        "choices": dict(Counter(d["chosen"] for d in decisions if d["chosen"])),
        "max_in_flight": max((sum(d["in_flight"].values()) for d in decisions), default=0),
        "max_by_deployment": {
            name: max((d["in_flight"].get(name, 0) for d in decisions), default=0)
            for name in stats
        },
        "partial_views": sum(len(d["scores"]) < 2 for d in decisions),
        "decision_ms": percentiles([d["cost_ms"] for d in decisions]),
        "expired_reservations": max((d["expired"] for d in decisions), default=0),
    }


def aggregate(runs, model, concurrency):
    totals = {}
    for row in runs:
        key = (row["scenario"], row["strategy"])
        totals.setdefault(key, []).append(row)
    result = {}
    for (scenario, strategy), entries in totals.items():
        groups = [g for row in entries for g in row["groups"]]
        seconds = sum(row["duration"] for row in entries)
        summary = summarize(groups, seconds, model, concurrency)
        result.setdefault(scenario, {})[strategy] = summary
    return result


def compare(cfg, args):
    if min(args.sessions, args.turns, args.concurrency, args.repeats, args.pressure_per_rank) < 1:
        raise ValueError(
            "session, turn, concurrency, repeat and pressure counts must be positive"
        )
    selected = scenarios(args.scenarios)
    if args.follow_sessions and len(selected) < 2:
        raise ValueError("--follow-sessions requires at least two scenarios")
    # One pool per strategy and repeat. Neither prompts nor session IDs enter the report.
    pools = {}
    previous = {}
    ports = dict(
        zip(BASE_PAIR, [cfg["gateway"]["port"], cfg["gateway"]["comparison_port"]], strict=True)
    )
    model = cfg["model"]["alias"]
    targets = ["a", "b"]
    concurrency = min(args.sessions, args.concurrency)
    results = []
    report = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": cfg["model"]["name"],
        "params": vars(args),
        "scheduler": cfg["scheduler"],
        "weights": {t: cfg["clusters"][t]["weight"] for t in targets},
        "runs": results,
    }
    with backends(cfg, targets, tunnels=args.tunnels, metrics=True, record=True) as (
        services,
        collector,
    ):
        # The baseline retains its original 2:1 simple-shuffle + session_affinity.
        # Disable only periodic probes, equally, to keep health traffic out of the samples.
        key = start_proxies(services, cfg, targets, ports, checks=False, trace=True)
        folder = services.run
        print(f"Results: {folder}", flush=True)
        for port in ports.values():
            smoke(port, model, key)
        if not (folder / "decisions.jsonl").is_file():
            raise RuntimeError("Load-aware plugin was not invoked")
        for phase, scenario in enumerate(selected):
            wait_for_load(collector, services, None)
            target = None if scenario == "balanced" else scenario[-1]
            count = (
                args.pressure_per_rank * len(collector.current()["cluster-" + target]["ranks"])
                if target
                else 0
            )
            print(f"{scenario}: {count} background clients", flush=True)
            with background(cfg, target, count) as events:
                for repeat in range(args.repeats):
                    for strategy in order(repeat):
                        wait_for_load(collector, services, target)
                        # Same shape and token length, independent prefixes to avoid warming the other arm.
                        pool = (strategy, repeat)
                        if pool not in pools or not args.follow_sessions:
                            pools[pool] = (
                                secrets.randbelow(10**12),
                                [uuid.uuid4().hex for _ in range(args.sessions)]
                                if args.follow_sessions
                                else None,
                            )
                        prefix, session_ids = pools[pool]
                        start = time.monotonic()
                        groups, seconds = workload(
                            ports[strategy],
                            model,
                            key,
                            sessions=args.sessions,
                            turns=args.turns,
                            concurrency=concurrency,
                            prefix_id=prefix,
                            session_ids=session_ids,
                            turn_offset=phase * args.turns if args.follow_sessions else 0,
                        )
                        end = time.monotonic()
                        services.check()
                        summary = summarize(groups, seconds, model, concurrency)
                        stats = window_stats(folder, start, end, events)
                        row = {
                            "scenario": scenario,
                            "strategy": strategy,
                            "pair": repeat + 1,
                            "prefix_id": prefix,
                            "start": start,
                            "end": end,
                            "duration": seconds,
                            "summary": summary,
                            "stats": stats,
                            "background_clients": count,
                            "groups": groups,
                        }
                        if args.follow_sessions:
                            if pool in previous:
                                row["transitions"] = transitions(previous[pool], groups)
                                print(
                                    f"  {strategy} from {selected[phase - 1]}: {row['transitions']}",
                                    flush=True,
                                )
                            previous[pool] = groups
                        results.append(row)
                        report["summary"] = aggregate(results, model, concurrency)
                        (folder / "report.json").write_text(
                            json.dumps(report, ensure_ascii=False)
                        )
                        print(
                            f"  {repeat + 1} {strategy}: {summary['success']} OK, {summary['failed']} failed; "
                            f"TTFT {summary['ttft_ms']}, req/s {summary['successful_requests_per_s']}, "
                            f"routes {summary['requests_by_deployment']}, decisions {stats['decisions']}",
                            flush=True,
                        )
                        routes = summary["requests_by_deployment"]
                        if sum(routes.values()) != summary["success"]:
                            raise RuntimeError(
                                "Expected a deployment header on every successful call"
                            )
                        if strategy == "load-aware" and (
                            sum(stats["decisions"].values()) != args.sessions * args.turns
                            or stats["decisions"].get("fallback")
                            or stats["partial_views"]
                            or stats["expired_reservations"]
                            or (not summary["failed"] and stats["choices"] != routes)
                        ):
                            raise RuntimeError(
                                "Routing decisions incomplete or inconsistent with responses"
                            )
                        if target and not stats["background_success"]:
                            raise RuntimeError(
                                "No successful background calls in comparison window"
                            )
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
        if any(
            row["summary"]["failed"] or row["stats"]["background_failures"] for row in results
        ):
            raise RuntimeError("Comparison recorded errors; inspect report.json")
