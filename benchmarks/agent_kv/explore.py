"""Build the portable Agent KV report from audited, paired observations."""

import argparse
import csv
import json
from pathlib import Path

from .audit import require, restore
from .report import build

FIELDS = (
    "first_ms",
    "episode_ms",
    "gpu",
    "cpu",
    "computed",
    "read_mib",
    "open_ms",
    "ttft_ms",
    "elapsed_ms",
    "task_ok",
)


def payload(summary, trials):
    data = {}
    for s in summary:
        group = data.setdefault(s["case"], {})
        key = "gpu" if s["backend"] == "gpu" else s["backend"] + "-" + s["mode"]
        require(key not in group, "duplicate entry")
        group[key] = {
            "stats": {
                name: round(s[name], 4)
                for name in (
                    "n",
                    "task_ok",
                    "slots",
                    "first_ms_p50",
                    "first_ms_p95",
                    "episode_ms_p50",
                    "episode_ms_p95",
                    "gpu_p50",
                    "cpu_p50",
                    "computed_p50",
                    "read_mib_p50",
                )
            },
            "trials": [],
        }
    for row in trials:
        key = "gpu" if row["backend"] == "gpu" else row["backend"] + "-" + row["mode"]
        t = data[row["case"]][key]["trials"]
        require(len(t) + 1 == int(row["repeat"]), "wrong round order")
        t.append([round(float(row[field]), 5) for field in FIELDS])
    for group in data.values():
        for arm in group.values():
            require(
                arm["stats"]["n"] == len(arm["trials"]) == len(group["gpu"]["trials"]),
                "incomplete task sample",
            )
    return dict(fields=FIELDS, cases=data)


def recovery_cases(root):
    path = root / "recovery/int8.json.gz"
    if not path.is_file():
        return []
    from .chain_report import audit_chain
    from .http_audit import verified_requests

    run = restore(path)
    tasks = {(r["repeat"], r["mode"]): r["task_ok"] for r in audit_chain(run)}
    rows, _, _ = verified_requests(run)

    def extract(r):
        call = r["call"]
        if isinstance(call, dict) and isinstance(call.get("arguments"), dict):
            return str(call["arguments"].get("job", "无有效参数"))[:64]
        return r["text"].strip()[:64] if r["stage"] == 3 else "无有效参数"

    cases = []
    for i, r in enumerate(rows):
        if r["phase"] != "rejected" or not r["repeat"]:
            continue
        retry = rows[i + 1]
        require(
            retry["cold_retry"] and r["messages_hash"] == retry["messages_hash"],
            "replay mismatch",
        )
        expected = (
            retry["expected_job"] if r["stage"] < 3 else retry["expected"].split()[0] + " …"
        )
        cases.append(
            dict(
                repeat=r["repeat"],
                mode=r["mode"],
                turn=r["stage"] + 1,
                expected=expected,
                initial=extract(r),
                retry=extract(retry),
                ok=retry["ok"],
                task=tasks[r["repeat"], r["mode"]],
                digest=r["messages_hash"][:16],
                gpu=r["gpu"],
                cpu=r["cpu"],
                computed=r["computed"],
                cold=retry["computed"],
                first=r["return_ttft_ms"],
                latest=retry["return_ttft_ms"],
                extra=retry["elapsed_ms"],
            )
        )
    return sorted(
        cases, key=lambda r: (r["repeat"], ("plain", "lease", "reserve").index(r["mode"]))
    )


def extra_experiments(root):
    """Make capacity and concurrency controls optional for partial benchmark exports."""
    subset = root / "parallel"
    multi = {}
    wide = {}
    if all((subset / f"{name}.json.gz").is_file() for name in ("gpu", "native", "int8")):
        from .parallel_report import audit
        from .parallel_report import build as build_parallel

        build_parallel(subset, verify=True)
        with (subset / "summary.csv").open() as f:
            for r in csv.DictReader(f):
                key = r["backend"] + "-" + r["mode"]
                stats = {
                    k: round(float(r[k]), 4)
                    for k in ("first_ms_p95", "batch_ms_p50", "computed_p50", "tasks", "task_ok")
                }
                multi.setdefault(r["case"], {})[key] = dict(**stats, batches=[])
        for backend in ("gpu", "native", "int8"):
            for b in audit(restore(subset / f"{backend}.json.gz")):
                key = backend + "-" + b["mode"]
                dest = multi[b["case"]][key]["batches"]
                require(b["repeat"] == len(dest) + 1, "concurrent batch order")
                dest.append(
                    [
                        [
                            r["label"],
                            round(r["return_ttft_ms"], 3),
                            r["gpu"],
                            r["cpu"],
                            r["computed"],
                            int(r["answer_ok"]),
                        ]
                        for r in b["requests"][-4:]
                    ]
                )
    subset = root / "headroom"
    if (subset / "summary.csv").is_file():
        from .headroom import build as build_capacity

        build_capacity(root, verify=True)
        with (subset / "summary.csv").open() as f:
            for r in csv.DictReader(f):
                key = "gpu" if r["backend"] == "gpu" else r["backend"] + "-" + r["mode"]
                wide[key] = {
                    k: round(float(r[k]), 4)
                    for k in (
                        "gpu_p50",
                        "cpu_p50",
                        "first_ms_p95",
                        "episode_ms_p50",
                        "write_mib_p50",
                        "n",
                    )
                }
    return {"parallel": multi, "wide": wide}


def page(summary, trials, incidents=(), extras=None):
    bundle = payload(summary, trials)
    bundle["incidents"] = incidents
    bundle.update(extras or {"parallel": {}, "wide": {}})
    data = json.dumps(bundle, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("explore.html").read_text()
    require(template.count("@@AGENT_RESULTS@@") == 1, "invalid template")
    return template.replace("@@AGENT_RESULTS@@", data)


def overview(summary):
    """A zero-based view for readers who open the repository without running JS."""
    by = {(r["backend"], r["mode"]): r for r in summary if r["case"] == "http"}
    rows = [by["gpu", "plain"], *(by["native", m] for m in ("plain", "lease", "reserve"))]
    labels = ["仅 GPU", "普通 LRU", "软租约", "有限保留"]
    colors = ["#879baa", "#698397", "#466c90", "#08776b"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 410" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen3-8B 工具往返的分阶段延迟</title>',
        '<desc id="desc">比较 GPU 前缀缓存和三种 BF16 CPU 保留方式。前缀复用明显缩短恢复首字，完整任务还包含首次推理和两条竞争请求。</desc>',
        '<rect width="1100" height="410" rx="18" fill="#f2f6f8"/>',
        '<g font-family="system-ui,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#18364a" font-size="17">',
        '<text x="35" y="46" font-size="24" font-weight="700">Qwen3-8B　·　工具等待期间插入两条长请求</text>',
        f'<text x="1065" y="44" fill="#526979" text-anchor="end">网关实测　/　每组 {rows[0]["n"]} 轮</text>',
        '<path d="M35 66H1065 M35 310H1065" stroke="#d0dde3"/>',
        '<text x="35" y="102">缓存策略</text>',
        '<text x="177" y="102">CPU 读回 token</text>',
        '<text x="392" y="102">恢复首字 P95　·　ms</text>',
        '<text x="744" y="102">完整任务 P95　·　ms</text>',
    ]
    for i, (r, label, color) in enumerate(zip(rows, labels, colors, strict=True)):
        y = 145 + 45 * i
        svg.append(f'<text x="35" y="{y}" font-weight="600">{label}</text>')
        svg.append(f'<text x="298" y="{y}" text-anchor="end">{r["cpu_p50"]:,.0f}</text>')
        for k, x in (("first_ms_p95", 392), ("episode_ms_p95", 744)):
            maxval = max(row[k] for row in rows)
            width = 226 * r[k] / maxval
            svg.append(
                f'<rect x="{x}" y="{y - 16}" width="226" height="18" rx="4" fill="#e1eaef"/>'
            )
            svg.append(
                f'<rect x="{x}" y="{y - 16}" width="{width:.3f}" height="18" rx="4" fill="{color}"/>'
            )
            svg.append(
                f'<text x="{x + 300}" y="{y}" text-anchor="end" font-weight="600">{r[k]:,.0f}</text>'
            )
    svg.append('<text x="35" y="349" fill="#08776b" font-weight="700">有限保留相对软租约</text>')
    for key, x in (("first_ms_p95", 392), ("episode_ms_p95", 744)):
        change = 100 * (rows[3][key] / rows[2][key] - 1)
        svg.append(
            f'<text x="{x}" y="350" fill="#08776b" font-weight="700" font-size="24">{change:+.1f}%</text>'
        )
    svg.append(
        '<text x="35" y="386" font-size="15" fill="#526979">每列独立从零起算。首字从工具返回开始计时，完整任务还包含首轮推理、中间竞争和生成。CPU 使用原生 BF16，预算 20 亿字节。</text>'
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


def generate(root, rounds=24, verify=False):
    build(root, rounds=rounds, verify=True)
    summary = json.loads((root / "summary.json").read_text())
    with (root / "trials.csv").open() as f:
        result = page(summary, csv.DictReader(f), recovery_cases(root), extra_experiments(root))
    for name, content in (("index.html", result), ("gateway.svg", overview(summary))):
        target = root / name
        if verify:
            require(target.read_text() == content, "stale " + str(target))
        else:
            target.write_text(content)
        print(target, len(content.encode()), "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    generate(args.root, args.rounds, args.verify)
