"""Validate complete blocks, write reproducible tables and sampled KV/queue traces."""

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from infer.gateway import STRATEGIES
from infer.mixed import mix, trial_order

from .metrics import pressure, summary


def observed_page_grid(runs):
    # vLLM 0.35 computes usage on num_gpu_blocks - 1 (the null page).
    # This is the minimum grid explaining the observations, verified against
    # the logged engine capacity for each published profile.
    grids = defaultdict(lambda: 1)
    for run in runs:
        for snap in run["samples"]:
            for rank in snap.get("ranks", []):
                u = rank["kv"]
                frac = Fraction(u).limit_denominator(8192)
                if not 0 <= u <= 1 or abs(float(frac) - u) > 1e-9:
                    raise ValueError("KV usage is not on the expected page grid")
                key = snap["node"] + str(rank["engine"])
                grids[key] = math.lcm(grids[key], frac.denominator)
    return dict(sorted(grids.items()))


def validate(runs):
    rounds = defaultdict(dict)
    nonces = set()
    profile = None
    for run in runs:
        signature = (run["model"], run["rate"], run["sizes"], len(run["records"]))
        if profile is None:
            profile = signature
        if signature != profile:
            raise ValueError("Profile changed between rounds")
        name, repeat = run["strategy"], run["repeat"]
        if name in rounds[repeat] or run["nonce"] in nonces:
            raise ValueError("Duplicate arm or shared cold-prefix salt")
        nonces.add(run["nonce"])
        rounds[repeat][name] = run
        if name != trial_order(repeat - 1)[run["position"] - 1]:
            raise ValueError("Strategy order changed")
        if set(pressure(run)) != {"a0", "a1", "b0"}:
            raise ValueError("Missing rank or wrong topology")
        rows = run["records"]
        if [r["kind"] for r in rows] != mix(len(rows), 25, run["seed"]):
            raise ValueError("Unexpected workload")
        for index, row in enumerate(rows):
            expected = {"short": 16, "long": 128}[row["kind"]]
            if row["index"] != index or row["limit"] != expected:
                raise ValueError("Request order or generation limit changed")
            if index and row["scheduled_s"] <= rows[index - 1]["scheduled_s"]:
                raise ValueError("Expected strictly increasing arrivals")
            if "error" not in row:
                if (
                    row["prompt_tokens"] != run["sizes"][row["kind"]]
                    or not 0 < row["completion_tokens"] <= row["limit"]
                    or not 0 < row["ttft_ms"] <= row["elapsed_ms"]
                ):
                    raise ValueError("Invalid SSE receipt")
        if len(run["timing"]) != len(rows):
            raise ValueError("Missing routing timings")
        if name != "baseline":
            ds = run["decisions"]
            if len(ds) != len(rows) or any("high" not in d for d in ds):
                raise ValueError("Missing dispatch trace")
            if not any("error" in row for row in rows):
                if Counter(d["chosen"] for d in ds) != Counter(r["deployment"] for r in rows):
                    raise ValueError("Different destinations")
                if name == "token-aware":
                    if Counter((d["prompt_estimate"], d["output_budget"]) for d in ds) != Counter(
                        (r["prompt_tokens"], r["limit"]) for r in rows
                    ):
                        raise ValueError("Estimator mismatch")
    if not rounds or sorted(rounds) != list(range(1, len(rounds) + 1)):
        raise ValueError("Missing round")
    for group in rounds.values():
        if set(group) != set(STRATEGIES):
            raise ValueError("Missing arm")

        def sequence(run):
            return (
                run["model"],
                run["rate"],
                run["sizes"],
                run["seed"],
                [(r["index"], r["kind"], r["limit"], r["scheduled_s"]) for r in run["records"]],
            )

        if any(sequence(r) != sequence(group["baseline"]) for r in group.values()):
            raise ValueError("Unpaired arrivals")
    return rounds


def table(rows):
    target = io.StringIO()
    out = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    return target.getvalue()


def measures(runs):
    full = summary(runs)
    result = {}
    for group in ("all", "short", "long"):
        for metric in ("ttft_ms", "elapsed_ms"):
            result[group + "_" + metric + "_p95"] = full[group][metric].get("p95")
    result["output_tokens"] = full["all"]["output_tokens"]
    result["a_requests"] = full["all"]["deployments"].get("cluster-a", 0)
    result["a_long_requests"] = full["long"]["deployments"].get("cluster-a", 0)
    result["a_output_tokens"] = sum(
        r["completion_tokens"]
        for run in runs
        for r in run["records"]
        if "error" not in r and r["deployment"] == "cluster-a"
    )
    for key, num in full.items():
        if isinstance(num, (float, int)) or num is None:
            result[key] = num
    return result


def paired(rounds):
    """Report changes within the same arrival trace before aggregating."""
    out = []
    for repeat, arms in sorted(rounds.items()):
        for left, right in (
            ("token-aware", "load-aware"),
            ("token-aware", "baseline"),
            ("load-aware", "baseline"),
        ):
            a, b = (measures([arms[name]]) for name in (left, right))
            records = list(zip(arms[left]["records"], arms[right]["records"], strict=True))
            ok = [(x, y) for x, y in records if "error" not in x and "error" not in y]
            row = dict(
                repeat=repeat,
                strategy=left,
                reference=right,
                matched=len(ok),
                changed_lengths=sum(
                    x["completion_tokens"] != y["completion_tokens"] for x, y in ok
                ),
                changed_digests=sum(x.get("digest") != y.get("digest") for x, y in ok),
            )
            for k in (
                "all_ttft_ms_p95",
                "all_elapsed_ms_p95",
                "short_ttft_ms_p95",
                "long_ttft_ms_p95",
                "short_elapsed_ms_p95",
                "long_elapsed_ms_p95",
                "requests_s",
                "output_tokens_s",
            ):
                if k in ("requests_s", "output_tokens_s"):
                    # Use unrounded rates, including drain time.
                    field = "output_tokens" if k == "output_tokens_s" else "attempted"
                    for m, r in ((a, arms[left]), (b, arms[right])):
                        count = m[field] - (m["failures"] if field == "attempted" else 0)
                        m[k] = count / r["duration_s"]
                row[k + "_pct"] = 100 * (a[k] / b[k] - 1) if a[k] is not None and b[k] else None
            out.append(row)
    return out


def timeline(runs):
    width, left, panel, span = 1080, 122, 172, 912
    title = {"baseline": "LiteLLM", "load-aware": "Load-Aware", "token-aware": "Token-Aware"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="636" viewBox="0 0 {width} 636" role="img">',
        "<title>First round, KV occupancy and queue length per replica</title>",
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        "<style>text{font:13px system-ui,sans-serif;fill:#293950}.b{font-size:15px;font-weight:650}.s{font-size:11px}</style>",
        '<text x="24" y="29" class="b">Qwen3-8B   /   Round 1</text>',
        '<text x="345" y="29">KV usage 0–100%  ·  dashed line 90%</text>',
        '<rect x="323" y="18" width="14" height="10" fill="#0b948a"/>',
        '<rect x="702" y="18" width="14" height="10" fill="#de742d"/>',
    ]
    T = max(r["duration_s"] for r in runs)
    Q = max(1, max(rank["waiting"] for r in runs for s in r["samples"] for rank in s["ranks"]))
    elements.append(f'<text x="725" y="29">Requests waiting 0–{Q}</text>')
    for j, run in enumerate(runs):
        top = 62 + j * panel
        elements.append(f'<text class="b" x="24" y="{top}">{title[run["strategy"]]}</text>')
        for i, (node, engine) in enumerate([("a", 0), ("a", 1), ("b", 0)]):
            y = top + 11 + 46 * i
            elements.append(f'<text x="70" y="{y + 23}">{node.upper()}{engine}</text>')
            end = left + span * run["duration_s"] / T
            elements.append(
                f'<rect x="{left}" y="{y}" width="{end - left:.2f}" height="36" fill="#e9eef5"/>'
            )
            last = None
            for s in run["samples"]:
                if s["node"] != node:
                    continue
                rank = next((r for r in s.get("ranks", []) if r["engine"] == engine), None)
                if not rank:
                    continue
                x = left + span * s["at"] / T
                h = 36 * rank["kv"]
                if last is not None:
                    oldx, oldh, oldq = last
                    dx = min(0.8 * span / T, x - oldx)
                    elements.append(
                        f'<rect x="{oldx:.2f}" y="{y + 36 - oldh:.2f}" width="{dx:.2f}" height="{oldh:.2f}" fill="#128e86" opacity=".88"/>'
                    )
                    if dx >= x - oldx - 0.01:
                        elements.append(
                            f'<path d="M{oldx:.2f} {y + 36 - 36 * oldq / Q:.2f} H{x:.2f} V{y + 36 - 36 * rank["waiting"] / Q:.2f}" fill="none" stroke="#d06218" stroke-width="2"/>'
                        )
                last = (x, h, rank["waiting"])
            elements.append(
                f'<path d="M{left} {y + 3.6} H{end:.2f}" stroke="#204155" stroke-dasharray="4 4"/>'
            )
    for i in range(7):
        x = left + span * i / 6
        elements.append(f'<path d="M{x} 73 V588" stroke="#7087a1" opacity=".16"/>')
        elements.append(f'<text x="{x}" y="605" text-anchor="middle">{i * T / 6:.1f}s</text>')
    return "\n".join(elements + ["</svg>", ""])


def build(root, study, source=None, verify=False):
    dest = root / study
    raw = dest / "runs.jsonl.gz"
    if source:
        runs = [json.loads(path.read_text()) for path in sorted(source.glob("r*-*.json"))]
    else:
        with gzip.open(raw, "rt") as f:
            runs = [json.loads(row) for row in f]
    rounds = validate(runs)
    runs.sort(key=lambda r: (r["repeat"], r["position"]))
    if source:
        dest.mkdir(parents=True, exist_ok=False)
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in runs)
        raw.write_bytes(gzip.compress(payload.encode(), mtime=0))
    aggregated = {
        name: summary([r for r in runs if r["strategy"] == name]) for name in STRATEGIES
    }
    by_round = []
    by_rank = []
    for r in runs:
        keys = dict(repeat=r["repeat"], position=r["position"], strategy=r["strategy"])
        by_round.append({**keys, **measures([r])})
        for rank, v in pressure(r).items():
            by_rank.append({**keys, "rank": rank, **v})
    plans = {
        "usage-grid.json": json.dumps(observed_page_grid(runs), sort_keys=True) + "\n",
        "summary.json": json.dumps(aggregated, indent=2, sort_keys=True) + "\n",
        "rounds.csv": table(by_round),
        "replicas.csv": table(by_rank),
        "paired.csv": table(paired(rounds)),
        "traces.svg": timeline([rounds[1][k] for k in STRATEGIES]),
    }
    for file, data in plans.items():
        path = dest / file
        if verify:
            if path.read_text() != data:
                raise ValueError(f"{path} differs from raw data")
        else:
            path.write_text(data)
    return aggregated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/pressure"))
    parser.add_argument("--study", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path)
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, s in build(args.root, args.study, args.source, args.verify).items():
        print(
            name,
            s["all"]["n"],
            s["all"]["ttft_ms"].get("p95"),
            s["requests_s"],
            s["joint_fraction"],
        )
