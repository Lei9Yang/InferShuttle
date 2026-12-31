"""Data reduction shared by the analysis and the prospective experiment plan."""

import csv
import json
import math
import random
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

from .load import SLO

ROOT = Path(__file__).resolve().parents[2] / "docs" / "p1"
RAW = ROOT / "raw"
DEFAULT_SEED = 271261


def require(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def read(path):
    with Path(path).open() as f:
        return json.load(f)


def records(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(items, q):
    """Linear interpolation, matching NumPy's default quantile method."""
    v = sorted(items)
    if not v or not 0 <= q <= 1:
        raise ValueError("Invalid quantile")
    i = (len(v) - 1) * q
    j = int(i)
    return v[j] + (i - j) * (v[math.ceil(i)] - v[j])


def grouped(rows, *fields):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in fields)].append(r)
    return dict(out)


def paired(result, baseline):
    pairs = list(zip(result, baseline, strict=True))
    win = sum(int(bool(a) and not b) for a, b in pairs)
    loss = sum(int(bool(b) and not a) for a, b in pairs)
    discord = win + loss
    # Exact two-sided McNemar, conditional on discordant pairs.
    p = min(1, 2 * sum(math.comb(discord, j) for j in range(min(win, loss) + 1)) / 2**discord)
    return {"win": win, "loss": loss, "mcnemar_p": p}


def interval(data, fn, seed=DEFAULT_SEED, n=4000):
    """Percentile bootstrap over the given independent sampling units."""
    r = random.Random(seed)
    dist = sorted(fn(r.choices(data, k=len(data))) for _ in range(n))
    return quantile(dist, 0.025), quantile(dist, 0.975)


def blocks(folder):
    arr = records(folder / "blocks.jsonl")
    req = records(folder / "requests.jsonl")
    allkeys = set()
    start = 0
    for h in arr:
        n = h["count"]
        rows = req[start : start + n]
        require(len(rows) == n, (folder, "truncated block"))
        require(sum(x["ok"] for x in rows) == h["successful"], (folder, "wrong count"))
        require(
            [x["seq"] for x in rows] == list(range(h["base"], h["base"] + n)),
            (folder, "ordering"),
        )
        require(not allkeys.intersection(x["seq"] for x in rows), (folder, "reused prefix"))
        allkeys.update(x["seq"] for x in rows)
        yield h, rows
        start += n
    require(start == len(req), (folder, "trailing requests"))


def meets(r, slo=SLO):
    return bool(
        r["ok"] and r["ttft_ms"] <= slo[0] and r["tpot_ms"] is not None and r["tpot_ms"] <= slo[1]
    )


def max_gap_ms(r):
    """Largest observed pause between non-empty SSE events after the first."""
    return max(b - a for a, b in pairwise(r["content_events_us"])) / 1000


def reduce_requests(h, rows):
    ok = [x for x in rows if x["ok"]]
    require(len(ok) > 0 and len(rows) == h["count"], "empty or inconsistent run")
    for r in ok:
        require(
            2 <= r["output_tokens"] <= r["limit"] and r["prompt"] == r["input_tokens"], "usage"
        )
        require(r["content_events_us"] == sorted(r["content_events_us"]), "event order")
        require(len(r["content_events_us"]) >= 2, "SSE coalesced entire response")
    t = h["seconds"]
    lag = [
        max(0, x["offset_us"] - x["planned_us"]) / 1000
        for x in rows
        if x["planned_us"] is not None
    ]
    good = sum(map(meets, ok))
    gaps = [max_gap_ms(x) for x in ok]
    missed = [(x["ttft_ms"] > SLO[0], x["tpot_ms"] > SLO[1]) for x in ok]
    require(missed.count((False, False)) == good, "SLO complement")
    v = dict(
        n=len(rows),
        ok=len(ok),
        failed=len(rows) - len(ok),
        short_outputs=sum(x["output_tokens"] < x["limit"] for x in ok),
        natural_short=sum(
            x["output_tokens"] < x["limit"] and x.get("finish") == "stop" for x in ok
        ),
        generated_tokens=sum(x["output_tokens"] for x in ok),
        limit_tokens=sum(x["limit"] for x in ok),
        seconds=t,
        req_s=len(ok) / t,
        out_tok_s=sum(x["output_tokens"] for x in ok) / t,
        slo=good,
        miss_ttft_only=missed.count((True, False)),
        miss_tpot_only=missed.count((False, True)),
        miss_both=missed.count((True, True)),
        slo_gap100=sum(meets(x) and g <= 100 for x, g in zip(ok, gaps, strict=True)),
        max_gap_p95_ms=quantile(gaps, 0.95),
        attain_pct=100 * good / len(rows),
        goodput=good / t,
        goodput_strict=sum(meets(x, (250, 10)) for x in ok) / t,
        goodput_loose=sum(meets(x, (1000, 25)) for x in ok) / t,
        lag_p99_ms=quantile(lag, 0.99) if lag else None,
        lag_max_ms=max(lag, default=None),
        planned_slo=sum(
            meets(x) and x["ttft_ms"] + max(0, x["offset_us"] - x["planned_us"]) / 1000 <= SLO[0]
            for x in ok
        )
        if lag
        else None,
        routed_pd=sum(x["deployment"] == "cluster-pd" for x in ok),
    )
    v["attain_gap100_pct"] = 100 * v["slo_gap100"] / len(rows)
    v["goodput_gap100"] = v["slo_gap100"] / t
    for key, attr in [
        ("ttft", "ttft_ms"),
        ("tpot", "tpot_ms"),
        ("e2e", "latency_ms"),
        ("gap", "second_event_gap_ms"),
    ]:
        points = [x[attr] for x in ok if x.get(attr) is not None]
        for pct in (50, 95, 99):
            v[f"{key}_p{pct}_ms"] = quantile(points, pct / 100) if points else None
    return v


def aggregate(rows, fields):
    result = []
    for k, g in grouped(rows, *fields).items():
        d = dict(zip(fields, k, strict=True))
        d["rounds"] = len(g)
        for metric in (
            "n",
            "ok",
            "failed",
            "short_outputs",
            "natural_short",
            "generated_tokens",
            "limit_tokens",
            "slo",
            "miss_ttft_only",
            "miss_tpot_only",
            "miss_both",
            "slo_gap100",
            "routed_pd",
        ):
            d[metric] = sum(r[metric] for r in g)
        for metric in (
            "req_s",
            "out_tok_s",
            "attain_pct",
            "goodput",
            "goodput_strict",
            "goodput_loose",
            "attain_gap100_pct",
            "goodput_gap100",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "ttft_p99_ms",
            "tpot_p50_ms",
            "tpot_p95_ms",
            "tpot_p99_ms",
            "gap_p95_ms",
            "max_gap_p95_ms",
            "e2e_p95_ms",
            "lag_p99_ms",
        ):
            vals = [r[metric] for r in g if r[metric] is not None]
            d[metric] = median(vals) if vals else None
            if metric in ("out_tok_s", "goodput", "attain_pct", "ttft_p95_ms", "tpot_p95_ms"):
                d[metric + "_min"] = min(vals) if vals else None
                d[metric + "_max"] = max(vals) if vals else None
        result.append(d)
    return result
