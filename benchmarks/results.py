"""Recompute the headline comparisons from compact CSVs, using only the standard library."""

import csv
import math
from pathlib import Path
from statistics import mean, median

DOCS = Path(__file__).resolve().parents[1] / "docs"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(data, *fields):
    result = {}
    for row in data:
        key = tuple(row[f] for f in fields)
        require(key not in result, f"Repeated entry: {key}")
        result[key] = row
    return result


def change(value, reference):
    return 100 * (float(value) / float(reference) - 1)


def compare(value, expected, field):
    # Rates reconstructed from CSV durations differ slightly from full-precision timings.
    require(math.isclose(value, float(expected), abs_tol=5e-5), f"{field}: {value} != {expected}")


def scheduling(docs=DOCS):
    root = docs / "pressure"
    table = index(rows(root / "comparisons.csv"), "condition", "strategy", "reference")
    arms = ("baseline", "load-aware", "token-aware")
    changes = {}
    for name, n in (("main", 6), ("context", 3), ("rate", 3), ("wide", 3), ("stress", 6)):
        trials = index(rows(root / name / "rounds.csv"), "repeat", "strategy")
        require(len(trials) == n * len(arms), f"{name}: incomplete trial matrix")
        for trial in trials.values():
            require(trial["attempted"] == "160" and trial["failures"] == "0", "trial size")
        for new, base in ((2, 0), (2, 1), (1, 0)):
            key = name, arms[new], arms[base]
            pairs = [
                (trials[str(i), arms[new]], trials[str(i), arms[base]]) for i in range(1, n + 1)
            ]
            ttft = median(change(a["all_ttft_ms_p95"], b["all_ttft_ms_p95"]) for a, b in pairs)
            # Both arms completed the same number of requests. Include drain time.
            rate = median(change(b["duration_s"], a["duration_s"]) for a, b in pairs)
            check = table[key]
            require(int(check["matched"]) == n * 160 and int(check["repeats"]) == n, key)
            compare(ttft, check["median_all_ttft_ms_p95_pct"], key)
            compare(rate, check["median_requests_s_pct"], key)
            changes[key] = ttft, rate
    require(changes.keys() == table.keys(), "unexpected comparisons")
    return changes["main", "token-aware", "baseline"]


def allreduce(docs=DOCS):
    root = docs / "ops/summary"
    trials = index(rows(root / "tp-holdout.csv"), "kib", "round")
    summary = index(rows(root / "tp-micro.csv"), "kib")
    chart = (docs / "assets/allreduce.svg").read_text(encoding="utf-8")
    gains = []
    for size in range(2, 17, 2):
        group = [trials[str(size), str(i)] for i in range(1, 6)]
        best = [
            min(float(r["flashinfer_median_us"]), float(r["fi-fixed_median_us"])) for r in group
        ]
        push = [float(r["push-auto_median_us"]) for r in group]
        gain = median(change(p, b) for p, b in zip(push, best, strict=True))
        compare(gain, summary[str(size),]["delta_vs_best_pct"], size)
        for label, series in (("FlashInfer", best), ("Push AllReduce", push)):
            label = f"{label}, {size} KiB: {median(series):.3f} µs"
            require(label in chart, f"Chart differs from CSV: {label}")
        gains.append(gain)

    data = rows(root / "long-service-rounds.csv")
    runs = [r for r in data if r["clients"] == "1"]
    service = index(runs, "round", "arm")
    require(len(service) == 12, "expected six service pairs")

    def throughput(i, arm):
        r = service[str(i), arm]
        require(r["failed"] == "0" and r["input_tokens"] == "1024", "TP4 serving conditions")
        require(int(r["tokens"]) == int(r["n"]) * 256, "TP4 output length")
        return int(r["tokens"]) / float(r["seconds"])

    gain = median(
        change(throughput(i, "push-auto"), throughput(i, "flashinfer")) for i in range(11, 17)
    )
    return -max(gains), -min(gains), gain


def transfer(docs=DOCS):
    root = docs / "ops/summary"
    data = rows(root / "pool-service-rounds.csv")
    trials = index(data, "input_tokens", "rate", "round", "arm")
    summary = index(rows(root / "pool-paired.csv"), "input_tokens", "rate", "arm", "control")

    def comparisons(size, field):
        rates = sorted({r["rate"] for r in data if r["input_tokens"] == size}, key=float)
        require(len(rates) == 3, f"missing load level: {size}")
        for rate in rates:
            changes = []
            for i in range(11, 15):
                a, b = (trials[size, rate, str(i), arm] for arm in ("fused", "stock"))
                require(all(r["failed"] == "0" and r["n"] == "40" for r in (a, b)), "PD block")
                changes.append(change(a[field], b[field]))
            value = median(changes)
            compare(value, summary[size, rate, "fused", "stock"][field + "_pct"], field)
            yield value

    ttft = list(comparisons("1024", "ttft_p95_ms"))
    high = list(comparisons("4096", "goodput"))[-1]
    return -max(ttft), -min(ttft), high


def agent_kv(docs=DOCS):
    root = docs / "cluster-kv/natural"
    runs = index(rows(root / "headroom/waves56-rounds.csv"), "repeat", "arm")
    require(len(runs) == 36, "expected 12 trials for each of three arms")
    ref = index(rows(root / "overview.csv"), "profile", "case")["headroom", "waves56"]
    require(ref["gateway"] == "False" and ref["pairs"] == "12", "Linux direct conditions")
    times = {}
    for arm in ("native", "reserve", "agent"):
        group = [runs[str(i), arm] for i in range(1, 13)]
        for r in group:
            require(int(r["source_jobs"]) + int(r["other_jobs"]) == 56, "background jobs")
            require(int(r["computed"]) + int(r["cpu"]) == int(r["prompt"]) == 7960, "KV count")
        times[arm] = mean(float(r["ms"]) for r in group)
        compare(times[arm], ref[arm + "_ms"], arm)
        if arm != "reserve":
            times[arm + "_task"] = mean(float(r["task_ms"]) for r in group)
            compare(times[arm + "_task"], ref[arm + "_task_ms"], arm)
            compare(mean(int(r["computed"]) for r in group), ref[arm + "_computed"], arm)
        if arm == "agent":
            remote = [r for r in group if r["switched"] == "1"]
            require(
                len(remote) == 6 and all(r["verified_pages"] == "123" for r in remote),
                "inconsistent remote page counts",
            )
    return times["native"], times["agent"], -change(times["agent_task"], times["native_task"])


def operators(docs=DOCS):
    low, high, tps = allreduce(docs)
    first, last, goodput = transfer(docs)
    return [
        f"TP4 规约降幅 {low:.2f}%–{high:.2f}% ｜单并发输出吞吐 {tps:+.2f}%",
        f"跨机 1K 首字 P95 降幅 {first:.2f}%–{last:.2f}% ｜4K 高负载达标吞吐 {goodput:+.2f}%",
    ]


def main():
    print("按公开汇总表复算。逐请求轨迹、原始计数器和模型权重不随仓库分发。")
    ttft, rate = scheduling()
    print(f"调度（15 组对照）主实验首字 P95 {ttft:+.2f}% ｜请求吞吐 {rate:+.2f}%")
    for line in operators():
        print(line)
    before, after, task = agent_kv()
    print(f"Agent KV 恢复首字 {before:.1f} → {after:.1f} ms ｜完整任务耗时缩短 {task:.1f}%")


if __name__ == "__main__":
    main()
