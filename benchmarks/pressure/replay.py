"""Reproduce identical open-loop request schedules against the three existing routers."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp

from infer.children import check_ports
from infer.client import visible_text, wait_ready
from infer.compare import read_log, wait_for_load
from infer.config import LOOPBACK, tokenizer_path
from infer.gateway import STRATEGIES, backends, proxy_command
from infer.mixed import QUESTION, mix, payload, summarize, trial_order
from infer.scheduler.tokens import TokenEstimator

from .serve import check_tokenizer, profile

PORTS = ("port", "comparison_port", "token_port")


def launch(cfg, services, ports):
    key = "sk-" + secrets.token_hex(32)
    check_ports(ports.values())
    for name, port in ports.items():
        cmd, env = proxy_command(
            cfg, ["a", "b"], services.run, key, checks=False, strategy=name, port=port, trace=True
        )
        env["DI_TIMING"] = str(services.run / f"timing-{name}.jsonl")
        services.add(
            "litellm-" + name,
            [sys.executable, "-B", "-m", "benchmarks.pressure.proxy", *cmd[1:]],
            env,
        )
    for port in ports.values():
        wait_ready(services, port, cfg["model"]["alias"], 120, token=key)
    return key


def workload(model, rows, nonce, kinds):
    context = "".join(
        f"Unit {i:03d}: amber river, blue stone, green field.\n" for i in range(rows)
    )
    jobs = []
    for i, kind in enumerate(kinds):
        body = payload(model, "short", nonce, i)
        if kind == "long":
            body["max_tokens"] = 128
            body["messages"][0]["content"] = f"Ref {nonce:012d} {i:06d}.\n" + context + QUESTION
        jobs.append((i, kind, body))
    return jobs


def schedule(n, rps, seed):
    # A small fixed jitter avoids phase-locking to the gateway's poll period.
    rng = random.Random(seed)
    return [0.0] + [(i + rng.uniform(-0.35, 0.35)) / rps for i in range(1, n)]


async def send(session, url, job, start, offset):
    index, kind, body = job
    row = dict(index=index, kind=kind, limit=body["max_tokens"], scheduled_s=offset)
    await asyncio.sleep(max(0.0, start + offset - time.monotonic()))
    sent = time.monotonic()
    row["sent_s"] = sent - start
    first = None
    usage = {}
    chunks = []
    finish = None
    try:
        async with session.post(
            url, json=body, headers={"x-litellm-session-id": secrets.token_hex(16)}
        ) as resp:
            if resp.status != 200:
                row["status"] = resp.status
                raise RuntimeError("status")
            deployment = resp.headers.get("x-litellm-model-id")
            if deployment not in ("cluster-a", "cluster-b"):
                raise RuntimeError("missing deployment")
            row["deployment"] = deployment
            async for line in resp.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                if "error" in obj:
                    raise RuntimeError("stream")
                usage = obj.get("usage") or usage
                for c in obj.get("choices", []):
                    text = visible_text(c.get("delta", {}))
                    if text:
                        first = first or time.monotonic()
                        chunks.append(text)
                    finish = c.get("finish_reason") or finish
            else:
                raise RuntimeError("truncated")
            end = time.monotonic()
            if (
                first is None
                or not usage.get("prompt_tokens")
                or not usage.get("completion_tokens")
            ):
                raise RuntimeError("unmetered")
            row.update(
                ttft_ms=(first - sent) * 1000,
                elapsed_ms=(end - sent) * 1000,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                finish=finish,
                digest=hashlib.sha256("".join(chunks).encode()).hexdigest()[:20],
            )
    except (aiohttp.ClientError, TimeoutError, ValueError, RuntimeError, KeyError) as exc:
        row["error"] = str(exc) if type(exc) is RuntimeError else type(exc).__name__
    return row


async def sweep(key, port, jobs, arrivals):
    connector = aiohttp.TCPConnector(limit=0)
    url = f"http://{LOOPBACK}:{port}/v1/chat/completions"
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=aiohttp.ClientTimeout(total=165),
        headers={"Authorization": "Bearer " + key},
    ) as session:
        start = time.monotonic() + 0.1
        rows = await asyncio.gather(
            *(
                send(session, url, job, start, offset)
                for job, offset in zip(jobs, arrivals, strict=True)
            )
        )
        return start, time.monotonic(), rows


def window(path, begin, end, field="at"):
    for row in read_log(path):
        if begin <= row[field] < end:
            row[field] -= begin
            yield row


def capture(folder, name, begin, end):
    marks = list(window(folder / f"timing-{name}.jsonl", begin, end))
    measure = [s for s in marks if "route_ms" in s]
    hints = [s for s in marks if "high" in s]
    decisions = []
    if name != "baseline":
        trace = "token-decisions.jsonl" if name == "token-aware" else "decisions.jsonl"
        decisions = list(window(folder / trace, begin, end))
        if len(decisions) == len(hints):
            for decision, h in zip(decisions, hints, strict=True):
                decision["high"] = h["high"]
    samples = []
    for x in window(folder / "samples.jsonl", begin, end, "time"):
        point = x["sample"]
        row = dict(at=x["time"], node=x["deployment"][-1], error=x["error"])
        if point:
            row["scrape_ms"] = point["scrape_ms"]
            row["ranks"] = [
                {k: r[k] for k in ("engine", "waiting", "running", "kv")} for r in point["ranks"]
            ]
        samples.append(row)
    return dict(timing=measure, decisions=decisions, samples=samples)


def check(run):
    rows = run["records"]
    if errors := Counter(r.get("error") for r in rows if r.get("error")):
        raise RuntimeError(f"Request errors: {errors}")
    if any(r["prompt_tokens"] != run["sizes"][r["kind"]] for r in rows):
        raise RuntimeError("Tokenizer mismatch")
    if len(run["timing"]) != len(rows):
        raise RuntimeError(f"Expected {len(rows)} timing marks, got {len(run['timing'])}")
    if run["strategy"] != "baseline":
        ds = run["decisions"]
        if Counter(d["chosen"] for d in ds) != Counter(r["deployment"] for r in rows):
            raise RuntimeError("Incomplete routing log or mismatched target counts")
        if any("high" not in d or d["expired"] or len(d["scores"]) != 2 for d in ds):
            raise RuntimeError("Partial or stale router state")
        if run["strategy"] == "token-aware":
            if Counter((d["prompt_estimate"], d["output_budget"]) for d in ds) != Counter(
                (r["prompt_tokens"], r["limit"]) for r in rows
            ):
                raise RuntimeError("V2 length estimate not exact")
    for node, ranks in (("a", 2), ("b", 1)):
        pts = [s for s in run["samples"] if s["node"] == node]
        if not pts or any(s["error"] or len(s["ranks"]) != ranks for s in pts):
            raise RuntimeError("Incomplete worker metrics")


def brief(run):
    s = summarize(run["records"], run["duration_s"])
    pts = [r for x in run["samples"] for r in x.get("ranks", [])]
    both = sum(r["kv"] > 0.90 and r["waiting"] > 0 for r in pts)
    print(
        run["strategy"],
        s["all"]["n"],
        s["all"]["ttft_ms"].get("p95"),
        s["requests_s"],
        s["all"]["deployments"],
        "q+kv",
        both,
        len(pts),
        "maxKV",
        round(max((r["kv"] for r in pts), default=0), 3),
        "maxQ",
        max((r["waiting"] for r in pts), default=0),
        s["errors"],
        flush=True,
    )


def main(args):
    cfg = profile()
    for target in ("a", "b"):
        node = cfg["clusters"][target]
        node["ssh_host"] = getattr(args, "host_" + target)
        node["ssh_config"] = getattr(args, "config_" + target)
    model = cfg["model"]["alias"]
    tokenizer = tokenizer_path(cfg)
    check_tokenizer(tokenizer)
    estimator = TokenEstimator(tokenizer, cfg["token_aware"], cfg["model"]["max_model_len"])
    ports = {n: cfg["gateway"][k] for n, k in zip(STRATEGIES, PORTS, strict=True)}
    if args.requests % 4 or not 0 < args.requests <= 768 or args.repeats < 1 or args.rate <= 0:
        raise ValueError("Use positive rate, rounds, and 4 to 768 requests in multiples of 4")
    warm = workload(model, args.units, 123456789123, ["short", "long"])
    sizes = {kind: estimator.estimate(body["messages"], body).prompt for _, kind, body in warm}
    if sizes["long"] + 128 > cfg["model"]["max_model_len"]:
        raise ValueError("Long prompts exceed context")
    args.out.mkdir(parents=True, exist_ok=False)
    with backends(cfg, ["a", "b"], tunnels=True, metrics=True, record=True) as (
        services,
        collector,
    ):
        print("Logs:", services.run, "tokens:", sizes, flush=True)
        key = launch(cfg, services, ports)
        for port in ports.values():
            _, _, results = asyncio.run(sweep(key, port, warm, [0, 0.05]))
            print(
                "warm",
                [
                    (
                        r.get("deployment"),
                        r.get("prompt_tokens"),
                        r.get("completion_tokens"),
                        r.get("elapsed_ms"),
                        r.get("error"),
                        r.get("status"),
                    )
                    for r in results
                ],
                flush=True,
            )
            if any("error" in r or r["prompt_tokens"] != sizes[r["kind"]] for r in results):
                raise RuntimeError("Warmup failed")
        for rep in range(args.repeats):
            seed = args.seed + rep
            kinds = mix(args.requests, 25, seed)
            arrivals = schedule(args.requests, args.rate, seed + 493)
            for pos, name in enumerate(trial_order(rep)):
                nonce = secrets.randbelow(10**12)
                jobs = workload(model, args.units, nonce, kinds)
                wait_for_load(collector, services, None, timeout=45)
                begin, end, rows = asyncio.run(sweep(key, ports[name], jobs, arrivals))
                services.check()
                run = dict(
                    strategy=name,
                    repeat=rep + 1,
                    position=pos + 1,
                    model=cfg["model"]["name"],
                    seed=seed,
                    rate=args.rate,
                    sizes=sizes,
                    units=args.units,
                    nonce=nonce,
                    duration_s=end - begin,
                    records=rows,
                    **capture(services.run, name, begin, end),
                )
                path = args.out / f"r{rep + 1}-{name}.json"
                path.write_text(json.dumps(run, separators=(",", ":")) + "\n")
                brief(run)
                check(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--units", type=int, default=536)
    parser.add_argument("--requests", type=int, default=240)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=72871)
    for target in ("a", "b"):
        parser.add_argument("--host-" + target, required=True)
        parser.add_argument("--config-" + target)
    os.umask(0o077)
    main(parser.parse_args())
