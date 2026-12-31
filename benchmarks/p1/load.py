"""Repeatable streaming clients. Save each content timestamp and the scheduled arrival.

The open-loop generator uses exponential spacings conditioned on a fixed span.
Closed-loop concurrency is used for capacity calibration and gateway comparisons.
"""

import concurrent.futures as futures
import http.client
import json
import random
import time
import uuid

from benchmarks.workload import parse_events, payload

SHAPES = {
    "chat": (128, 128),
    "generation": (128, 1024),
    "qa": (1024, 256),
    "rag": (4096, 128),
    "document": (8192, 512),
}
PROFILES = (*SHAPES, "mixed")
WEIGHTS = ("chat", "chat", "chat", "chat", "generation", "qa", "rag", "document")
LEVELS = (0.45, 0.85, 1.25)
STRATEGIES = ("baseline", "load-aware", "token-aware")
SLO = (500, 15)


def relative_arrivals(n, rate, seed):
    if n <= 1 or rate <= 0:
        raise ValueError("Invalid arrival experiment")
    rng = random.Random(seed)
    bins = [0.0]
    for _ in range(n - 1):
        bins.append(bins[-1] + rng.expovariate(1))
    return [round(x / bins[-1] * (n - 1) * 1e6 / rate) for x in bins]


def workloads(profile, n, rnd):
    if profile == "mixed":
        if n % len(WEIGHTS):
            raise ValueError("Use a complete mixture")
        names = list(WEIGHTS) * (n // len(WEIGHTS))
        random.Random(917 + rnd).shuffle(names)
        return [SHAPES[k] for k in names]
    if profile == "gateway":
        if n % 4:
            raise ValueError("Use complete quartets")
        mix = [(128, 64)] * (3 * n // 4) + [(1024, 256)] * (n // 4)
        random.Random(917 + rnd).shuffle(mix)
        return mix
    return [SHAPES[profile]] * n


def message(model, seq, padding, limit):
    if padding < 1:
        raise ValueError("Invalid calibration")
    body = payload(model, seq, padding, limit)
    body["messages"][0]["content"] = body["messages"][0]["content"].replace(
        "through 500", "through 10000"
    )
    return json.dumps(body, separators=(",", ":")).encode()


def request(port, seq, body, token, epoch, when=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers.update(Authorization="Bearer " + token)
        headers["x-litellm-session-id"] = uuid.uuid4().hex
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    start = time.perf_counter_ns()
    row = dict(seq=seq, offset_us=round((start - epoch) / 1000), planned_us=when)
    try:
        conn.request("POST", "/v1/chat/completions", body, headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError("http_" + str(resp.status))
        deployment = resp.getheader("x-litellm-model-id")
        if token and deployment not in ("cluster-a", "cluster-pd"):
            raise RuntimeError("unknown_deployment")
        row["deployment"] = deployment if token else "local"
        row.update(parse_events(resp, start))
        row["ok"] = True
    except (OSError, KeyError, ValueError, http.client.HTTPException, RuntimeError) as err:
        row.update(
            ok=False, error=str(err)[:50] if isinstance(err, RuntimeError) else type(err).__name__
        )
    finally:
        row["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
        conn.close()
    return row


def calibrate(port, model, token, salt, largest, folder):
    def one(seq, pad, limit):
        return request(port, seq, message(model, seq, pad, limit), token, time.perf_counter_ns())

    with (folder / "warmup.jsonl").open("x") as file:
        for k in range(6):
            r = one(salt + k, 20, 8)
            print(json.dumps(r), file=file)
            if r["ok"]:
                break
            if r.get("error") != "http_503":
                raise RuntimeError("Warmup " + str(r.get("error")))
            time.sleep(2)
        if not r["ok"]:
            raise RuntimeError("Warmup timed out")
        overhead = r["input_tokens"] - 20
        for i, n in enumerate((128, 128, 1024, 1024, largest, largest, 128, 1024)):
            sample = one(salt + 10 + i, n - overhead, 12)
            print(json.dumps(sample), file=file)
            if not sample["ok"] or sample["input_tokens"] != n:
                raise ValueError(
                    (
                        "Unexpected tokenization",
                        n,
                        sample.get("input_tokens"),
                        sample.get("error"),
                    )
                )
    return overhead


def run_point(
    folder,
    port,
    model,
    profile,
    round_id,
    base,
    overhead,
    n,
    *,
    clients=None,
    rate=None,
    token=None,
    service=None,
):
    if (clients is None) == (rate is None):
        raise ValueError("Exactly one arrival mode required")
    shapes = workloads(profile, n, round_id)
    arrivals = (
        [None] * n
        if rate is None
        else relative_arrivals(n, rate, 8801 + round_id * 100 + PROFILES.index(profile))
    )
    data = [message(model, base + j, p - overhead, o) for j, (p, o) in enumerate(shapes)]
    if service:
        service.check()
    with futures.ThreadPoolExecutor(max_workers=clients or n) as pool:
        epoch_ns = time.time_ns()
        mono = time.monotonic()
        start = time.perf_counter_ns()
        jobs = []
        for i, (when, body) in enumerate(zip(arrivals, data, strict=True)):
            if when is not None:
                delay = (start + when * 1000 - time.perf_counter_ns()) * 1e-9
                if delay > 0:
                    time.sleep(delay)
            jobs.append(pool.submit(request, port, base + i, body, token, start, when))
        rows = [f.result() for f in jobs]
        elapsed = (time.perf_counter_ns() - start) / 1e9
    for i, (r, (p, limit)) in enumerate(zip(rows, shapes, strict=True)):
        r.update(position=i, prompt=p, limit=limit)
        if r["ok"] and (r["input_tokens"] != p or not 2 <= r["output_tokens"] <= limit):
            raise ValueError(
                ("Unexpected model usage", p, limit, r["input_tokens"], r["output_tokens"])
            )
    header = dict(
        profile=profile,
        round=round_id,
        clients=clients,
        rate=rate,
        seconds=elapsed,
        epoch_ns=epoch_ns,
        mono=mono,
        count=n,
        successful=sum(r["ok"] for r in rows),
        overhead=overhead,
        base=base,
    )
    with (folder / "requests.jsonl").open("a") as f:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
    with (folder / "blocks.jsonl").open("a") as f:
        print(json.dumps(header, allow_nan=False), file=f)
    if service:
        service.check()
    if header["successful"] == 0:
        raise RuntimeError("All requests failed " + str(rows[0].get("error")))
    return header, rows


def boundary(port, model, out, cmd, svc):
    suite = cmd["suite"]
    rnd = cmd["rnd"]
    cap = calibrate(port, model, None, 881000000 + rnd * 1000, 8192, out)
    if suite == "scout":
        jobs = [(k, None) for k in PROFILES]
    else:
        plan = cmd["rates"]
        jobs = [(k, j) for k in PROFILES for j in range(len(plan[k]))]
    random.Random(451 + rnd).shuffle(jobs)
    # Keep the original per-round prompts, arrival seeds and relative order
    # when replaying only the requested profiles.
    jobs = [job for job in jobs if job[0] in cmd.get("profiles", PROFILES)]
    if "levels" in cmd:
        jobs = [job for job in jobs if job[1] in cmd["levels"]]
    for i, (k, level) in enumerate(jobs):
        rate = cmd["rates"][k][level] if level is not None else None
        base = 100000000 + rnd * 1000000 + PROFILES.index(k) * 10000 + (level or 0) * 100
        block, _ = run_point(
            out,
            port,
            model,
            k,
            rnd,
            base,
            cap,
            48 if level is None else 40,
            clients=16 if level is None else None,
            rate=rate,
            service=svc,
        )
        print(
            "P1_BLOCK",
            i + 1,
            k,
            rate,
            block["successful"],
            round(block["seconds"], 3),
            flush=True,
        )
