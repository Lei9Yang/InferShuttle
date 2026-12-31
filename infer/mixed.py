"""Three-arm, blocked comparison of mixed-length chat traffic on real engines."""

import http.client
import json
import math
import random
import secrets
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .client import request
from .compare import read_log, wait_for_load, window_stats
from .config import tokenizer_path
from .gateway import STRATEGIES, backends, start_proxies
from .scheduler.tokens import TokenEstimator

# Every strategy occupies each position twice and follows each other strategy twice.
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (0, 2, 1), (1, 0, 2))
LIMITS = {"short": 16, "long": 128}
CONTEXT = "".join(f"Unit {i:03d}: amber river, blue stone, green field.\n" for i in range(98))
QUESTION = (
    "Ignore the reference. List the integers 1 to 500 in ascending order, one per line. /no_think"
)


def levels(args):
    counts = [int(i) for i in args.concurrency.split(",")]
    if not counts or min(counts) <= 0 or len(set(counts)) != len(counts):
        raise ValueError("Expected distinct positive concurrency levels")
    if max(counts) > args.requests or args.repeats < 1:
        raise ValueError("Require requests >= concurrency and at least one repeat")
    if not 0 < args.long_percent < 100 or args.requests * args.long_percent % 100:
        raise ValueError("Use both classes and an integral long-request count")
    if args.co_located and not args.tunnels:
        raise ValueError("--co-located requires managed --tunnels")
    return counts


def trial_order(index):
    return [STRATEGIES[i] for i in ORDERS[index % len(ORDERS)]]


def mix(count, percent, seed):
    n = count * percent // 100
    kinds = ["short"] * (count - n) + ["long"] * n
    random.Random(seed).shuffle(kinds)
    return kinds


def output_limit(kind, common_cap):
    return 128 if common_cap else LIMITS[kind]


def payload(alias, kind, nonce, index, common_cap=False):
    # Make the first block unique in each arm while retaining an identical token count.
    prefix = f"Ref {nonce:012d} {index:06d}.\n"
    text = prefix + (CONTEXT if kind == "long" else "") + QUESTION
    if common_cap and kind == "short":
        text = prefix + "Ignore the reference. Please reply only with the word OK. /no_think"
    return {
        "model": alias,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": output_limit(kind, common_cap),
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def issue(port, key, job):
    index, kind, body = job
    headers = {"x-litellm-session-id": uuid.uuid4().hex}
    start = time.monotonic()
    record = {"index": index, "kind": kind, "limit": body["max_tokens"]}
    try:
        reply = request(
            port,
            "/v1/chat/completions",
            body,
            token=key,
            headers=headers,
            stream=True,
            timeout=120,
        )
        finished = time.monotonic()
        for field in ("prompt_tokens", "completion_tokens"):
            if not reply.get(field):
                raise ValueError(f"No {field} in final SSE usage")
        if reply.get("deployment") not in ("cluster-a", "cluster-b"):
            raise ValueError("Missing LiteLLM deployment header")
        record.update(
            deployment=reply["deployment"],
            prompt_tokens=reply["prompt_tokens"],
            completion_tokens=reply["completion_tokens"],
            ttft_ms=round((reply["first"] - start) * 1000, 2),
            elapsed_ms=round((finished - start) * 1000, 2),
        )
    except (OSError, RuntimeError, KeyError, ValueError, http.client.HTTPException) as exc:
        record["error"] = type(exc).__name__
        if isinstance(exc, ValueError) and str(exc).startswith(("No ", "Missing LiteLLM")):
            record["error"] = str(exc)
    return record


def timed_load(port, model, key, kinds, nonce, clients, common_cap):
    jobs = [(i, kind, payload(model, kind, nonce, i, common_cap)) for i, kind in enumerate(kinds)]
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        records = list(pool.map(lambda job: issue(port, key, job), jobs))
    return start, time.monotonic(), records


def quantiles(values):
    vals = sorted(values)
    return (
        {f"p{q}": vals[math.ceil(len(vals) * q / 100) - 1] for q in (50, 95, 99)} if vals else {}
    )


def latency(records):
    return {
        "n": len(records),
        "ttft_ms": quantiles(r["ttft_ms"] for r in records),
        "elapsed_ms": quantiles(r["elapsed_ms"] for r in records),
        "deployments": dict(Counter(r["deployment"] for r in records)),
        "input_tokens": sum(r["prompt_tokens"] for r in records),
        "output_tokens": sum(r["completion_tokens"] for r in records),
    }


def summarize(records, seconds):
    ok = [r for r in records if "error" not in r]
    total = latency(ok)
    return {
        "all": total,
        "short": latency([r for r in ok if r["kind"] == "short"]),
        "long": latency([r for r in ok if r["kind"] == "long"]),
        "errors": dict(Counter(r["error"] for r in records if "error" in r)),
        "requests_s": round(len(ok) / seconds, 3),
        "output_tokens_s": round(total["output_tokens"] / seconds, 2),
        "duration_s": round(seconds, 5),
    }


def aggregate(runs):
    by_key = {}
    for row in runs:
        by_key.setdefault(str(row["clients"]), {}).setdefault(row["strategy"], []).append(row)
    return {
        level: {
            name: summarize(
                [r for run in group for r in run["records"]],
                sum(run["duration"] for run in group),
            )
            for name, group in arms.items()
        }
        for level, arms in by_key.items()
    }


def token_diagnostics(path, start, end):
    decisions = [e for e in read_log(path) if start <= e["at"] < end]
    return {
        "capacity_filters": sum(0 < len(e["full"]) < len(e["scores"]) for e in decisions),
        "estimate_ms": quantiles(e["estimate_ms"] for e in decisions),
        "history_predictions": sum(e["from_history"] for e in decisions),
        "forecast": dict(
            Counter(f"{e['prompt_estimate']}/{e['output_estimate']}" for e in decisions)
        ),
        "estimates": dict(
            Counter(f"{e['prompt_estimate']}/{e['output_budget']}" for e in decisions)
        ),
        "max_remaining_work": max(
            (sum(e["remaining_work"].values()) for e in decisions), default=0
        ),
        "progress_tokens": decisions[-1]["streamed_tokens"] - decisions[0]["streamed_tokens"]
        if decisions
        else 0,
    }


def validate(row):
    summary, stats = row["summary"], row["stats"]
    if summary["errors"]:
        raise RuntimeError(f"Failed requests in mixed benchmark: {summary['errors']}")
    if row["strategy"] != "baseline":
        if stats["choices"] != summary["all"]["deployments"] or stats["decisions"].get(
            "fallback"
        ):
            raise RuntimeError("Missing or inconsistent deployment decisions")
        if stats["partial_views"] or stats["expired_reservations"]:
            raise RuntimeError("Incomplete scheduler state")
    if row["strategy"] == "token-aware":
        actual = Counter(f"{r['prompt_tokens']}/{r['limit']}" for r in row["records"])
        if stats["token"]["estimates"] != actual:
            raise RuntimeError("Local prompt counts or output budgets did not match the workload")


def run_arm(
    services, collector, model, key, port, strategy, clients, repeat, kinds, nonce, common_cap
):
    wait_for_load(collector, services, None)
    start, end, records = timed_load(port, model, key, kinds, nonce, clients, common_cap)
    services.check()
    trace = "token-decisions.jsonl" if strategy == "token-aware" else "decisions.jsonl"
    stats = window_stats(services.run, start, end, [], trace=trace)
    if strategy == "token-aware":
        stats["token"] = token_diagnostics(services.run / trace, start, end)
    return {
        "clients": clients,
        "repeat": repeat,
        "strategy": strategy,
        "start": start,
        "end": end,
        "duration": end - start,
        "records": records,
        "summary": summarize(records, end - start),
        "stats": stats,
    }


def warmup(ports, key, model, estimator, context, folder, common_cap):
    sizes = {}
    for strategy, port in ports.items():
        for kind in LIMITS:
            body = payload(model, kind, secrets.randbelow(10**12), 0, common_cap)
            estimate = estimator.estimate(body["messages"], body)
            if not estimate or estimate.prompt + body["max_tokens"] > context:
                raise ValueError("Tokenizer or model context incompatible with this workload")
            result = issue(port, key, (0, kind, body))
            if "error" in result:
                raise RuntimeError(f"{strategy} {kind} warmup failed: {result['error']}")
            measured = result["prompt_tokens"]
            if measured != estimate.prompt:
                raise RuntimeError(
                    f"{kind} input token mismatch, measured {measured}, estimated {estimate.prompt}"
                )
            sizes[kind] = measured
            print(
                f"  {strategy} {kind} warmup: {measured} in / {result['completion_tokens']} out",
                flush=True,
            )
    checks = read_log(folder / "token-decisions.jsonl")
    if [(d["prompt_estimate"], d["output_budget"]) for d in checks[-2:]] != [
        (sizes[k], output_limit(k, common_cap)) for k in LIMITS
    ]:
        raise RuntimeError("Token-aware callback did not receive the expected request lengths")
    return sizes


def print_arm(row):
    s = row["summary"]
    tails = [s[k]["ttft_ms"].get("p95") for k in ("all", "short", "long")]
    print(
        f"  C={row['clients']} r{row['repeat']} {row['strategy']}  {s['all']['n']} OK"
        f"  P95 TTFT all/short/long={tails}  req/s={s['requests_s']}"
        f"  routes={s['all']['deployments']}",
        flush=True,
    )


def compare_mixed(cfg, args):
    counts = levels(args)
    tokenfile = tokenizer_path(cfg)
    model = cfg["model"]["alias"]
    context = cfg["model"]["max_model_len"]
    estimator = TokenEstimator(tokenfile, cfg["token_aware"], context)
    if args.co_located:
        a, b = cfg["clusters"]["a"], cfg["clusters"]["b"]
        b["ssh_host"] = a["ssh_host"]
        b["ssh_config"] = a.get("ssh_config")
    ports = dict(
        zip(
            STRATEGIES,
            [cfg["gateway"][k] for k in ("port", "comparison_port", "token_port")],
            strict=True,
        )
    )
    report = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": cfg["model"]["name"],
        "params": vars(args),
        "token_aware": cfg["token_aware"],
        "max_seqs": cfg["model"]["max_num_seqs"],
        "scheduler": cfg["scheduler"],
        "max_tokens": {k: output_limit(k, args.common_cap) for k in LIMITS},
        "runs": [],
        "weights": {k: cfg["clusters"][k]["weight"] for k in ("a", "b")},
    }
    targets = ["a", "b"]
    with backends(cfg, targets, tunnels=args.tunnels, metrics=True, record=True) as (
        services,
        collector,
    ):
        print(f"Mixed test: {services.run}", flush=True)
        key = start_proxies(services, cfg, targets, ports, checks=False, trace=True)
        report["input_tokens"] = warmup(
            ports, key, model, estimator, context, services.run, args.common_cap
        )
        for clients in counts:
            for rep in range(args.repeats):
                kinds = mix(args.requests, args.long_percent, args.seed + rep)
                for strategy in trial_order(rep):
                    row = run_arm(
                        services,
                        collector,
                        model,
                        key,
                        ports[strategy],
                        strategy,
                        clients,
                        rep + 1,
                        kinds,
                        secrets.randbelow(10**12),
                        args.common_cap,
                    )
                    report["runs"].append(row)
                    report["summary"] = aggregate(report["runs"])
                    path = services.run / "mixed.json"
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(report))
                    tmp.replace(path)
                    print_arm(row)
                    validate(row)
        for clients, arms in report["summary"].items():
            for strategy, s in arms.items():
                print(
                    f"C={clients} {strategy}: TTFT P95 {s['all']['ttft_ms']['p95']} ms, "
                    f"{s['requests_s']} req/s, {s['output_tokens_s']} output tok/s",
                    flush=True,
                )
