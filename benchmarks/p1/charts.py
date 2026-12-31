"""Publication figures. SVG primitives are shared with P0. No network dependencies."""

from statistics import median

from benchmarks.figures import (
    BLUE,
    GOLD,
    GRID,
    INK,
    MUTED,
    NAVY,
    NEG,
    PAPER,
    POS,
    TEAL,
    VIOLET,
    mix,
)
from benchmarks.figures import Figure as BaseFigure

from .stats import RAW, records


class Figure(BaseFigure):
    def __init__(self, num, heading, subtitle, h):
        super().__init__(num, heading, subtitle, h)
        self.p = [x.replace(" /    P0 ", " /    P1 ") for x in self.p]

    def title(self, x, y, name):
        self.text(x, y, name, 24, INK, 700)

    def label(self, x, y, name, w=137):
        self.rect(x, y - 25, w, 35, mix(TEAL, 0.08), 6)
        self.text(x + w / 2, y, name, 17, POS, 600, "middle")

    def card(self, x, y, w, h):
        self.rect(x, y, w, h, PAPER, 16)

    def key(self, x, y, name, color):
        self.dot(x, y - 6, 6, color)
        self.text(x + 14, y, name, 18, INK, 500)


def grid(data):
    f = Figure(
        "01   /   COLLECTIVES",
        "Push 的最佳线程块数量随消息大小变化",
        "TP4  ·  BF16  ·  CUDA Graph  ·  取每轮最慢 rank 的单次耗时，再取三次独立实验的中位数。越低越好。",
        870,
    )
    f.card(48, 180, 832, 559)
    f.card(900, 180, 492, 559)
    f.title(83, 226, "单次 AllReduce 耗时（µs）")
    f.title(935, 226, "2 KiB 的三次独立复测")
    modes = [
        ("push-1", "1 CTA", NAVY),
        ("push-4", "4 CTA", GOLD),
        ("push-8", "8 CTA", TEAL),
        ("flashinfer", "FlashInfer PCIe", VIOLET),
    ]
    for i, (_, name, col) in enumerate(modes):
        f.key(97 + i * 144, 274, name, col)

    def t(m, k):
        return median(
            r["median_us"] for r in data["tp-grid"] if r["mode"] == m and r["bytes"] == k * 1024
        )

    def y(v):
        return 654 - (v - 2.5) * 64

    for n in range(3, 9):
        f.line(140, y(n), 740, y(n))
        f.text(115, y(n) + 6, n, 18, MUTED, 400, "end")
    for i, size in enumerate([2, 4, 8, 16, 32]):
        f.text(151 + i * 144, 689, f"{size} KiB", 18, MUTED, 500, "middle")
    for m, _, col in modes:
        points = [(151 + i * 144, y(t(m, k))) for i, k in enumerate([2, 4, 8, 16, 32])]
        for a, b in zip(points[:-1], points[1:], strict=True):
            f.line(*a, *b, col, 3)
        for a, b in points:
            f.dot(a, b, 5, col, PAPER, 1)
        f.text(761, points[-1][1] + 6, f"{t(m, 32):.2f}", 18, col, 700)
    f.key(942, 274, "Push · 1 CTA", NAVY)
    f.key(1130, 274, "FlashInfer PCIe", VIOLET)
    for i in range(3):
        f.text(935, 337 + 112 * i, ("P0", "复测 1", "复测 2")[i], 18, INK, 600)
        vals = []
        for j, (mode, col) in enumerate((("push", NAVY), ("flashinfer", VIOLET))):
            value = next(
                r["median_us"]
                for r in data["tp-repeats"]
                if r["mode"] == mode and r["round"] == i + 1 and r["bytes"] == 2048
            )
            vals.append(value)
            x = 1018
            yy = 316 + 112 * i + 32 * j
            f.rect(x, yy, value * 63, 21, col, 4)
            f.text(x + value * 63 + 10, yy + 17, f"{value:.2f}", 18, col, 700)
    f.line(935, 639, 1357, 639)
    f.text(935, 677, "这三轮的先后顺序不一致。", 20, INK, 600)
    f.text(935, 708, "两次复测均使用 P0 的 64 次调用协议。", 17, MUTED)
    speed = 100 * (1 - t("push-8", 32) / t("push-1", 32))
    f.footer(
        f"32 KiB 下，8 CTA 相对 1 CTA 耗时降低 {speed:.1f}%。三个进程组的 93 组配对均更快，FlashInfer 仍领先。",
        "左图每组 31 轮，每轮 128 次调用。CTA 指 CUDA 线程块。多线程块只用于微基准，服务仍采用项目原来的单线程块配置。",
    )
    return f.finish()


def timeline(data, raw=RAW):
    rows = records(raw / "profile/kv-network.jsonl")
    out = [r for r in data["network-overlap"] if r["mib"] == 28]
    modes = [
        ("fused", "整批"),
        ("deferred", "拆 4 块后统一写回"),
        ("pipeline", "4 块流水"),
        ("pipeline2", "2 块流水"),
    ]
    f = Figure(
        "02   /   NIXL READ",
        "流水传输中，GPU 写回能覆盖多少等待时间？",
        "双机  ·  28 MiB  ·  每行取 13 次采样中最接近 NVTX 区间中位数的一次。右侧展示各指标独立中位数。",
        892,
    )
    f.card(48, 180, 1344, 575)
    f.key(88, 227, "主机观测到的 READ 在途区间", BLUE)
    f.key(438, 227, "GPU 写回内核", TEAL)
    f.text(1165, 227, "区间时长", 17, MUTED, 600, "middle")
    f.text(1301, 227, "写回重叠率", 17, MUTED, 600, "middle")

    def x(v):
        return 310 + v / 1e6 * 125

    for i in range(7):
        xx = x(i * 1e6)
        f.line(xx, 265, xx, 693, GRID)
        f.text(xx, 722, str(i) + " ms", 17, MUTED, 400, "middle")
    for j, (mode, name) in enumerate(modes):
        summary = next(r for r in out if r["mode"] == mode)
        row = min(
            (r for r in rows if r["backend"] == mode and r["bytes"] == 28 * 1024**2),
            key=lambda r: abs(r["span_ns"] / 1000 - summary["wall_us"]),
        )
        y = 273 + j * 108
        if j:
            f.line(79, y - 15, 1355, y - 15)
        f.text(85, y + 30, name, 19, INK, 700)
        f.text(
            85, y + 60, f"样本 {row['trial'] + 1}   ·   {len(row['read_ns'])} 次 READ", 16, MUTED
        )
        for a, b, i in row["read_ns"]:
            yy = y + (i % 4) * 12
            f.rect(x(a), yy, x(b) - x(a), 10, BLUE, 2)
        for a, b, _, kind, *_ in row["activity_ns"]:
            if kind == "kernel":
                f.rect(x(a), y + 55, x(b) - x(a), 15, TEAL, 2)
        f.text(1165, y + 46, f"{summary['wall_us'] / 1000:.3f} ms", 19, INK, 600, "middle")
        f.text(
            1300,
            y + 46,
            f"{summary['overlap_pct']:.1f}%",
            21,
            TEAL if summary["common_us"] else MUTED,
            700,
            "middle",
        )
    item = next(r for r in out if r["mode"] == "pipeline")
    f.footer(
        f"4 块流水有 {item['common_us']:.0f} µs 的写回与 READ 在途时间重叠。分块也会增加提交开销，重叠比例不能直接当成总延迟降幅。",
        "蓝条从调用 transfer 到主机轮询确认 DONE，包含排队和轮询延迟。绿色区间来自 Nsight Systems。图中未画描述符复制。",
    )
    return f.finish()


def quality(data):
    f = Figure(
        "03   /   ACCURACY",
        "量化前后，总分接近也可能改变单题答案",
        "Qwen3-0.6B  ·  相同输入逐题配对。左侧共用 32 个文本窗口，右侧展示两组独立任务。",
        861,
    )
    f.card(48, 180, 665, 549)
    f.card(732, 180, 660, 549)
    f.title(82, 227, "WikiText-2 困惑度相对变化")
    f.text(82, 264, "INT8 相对 BF16，按窗口重采样的 95% 区间", 18, MUTED)
    points = [r for r in data["wikitext"] if r["mode"] == "int8"]
    bound = max(max(abs(r["ci95_low_pct"]), abs(r["ci95_high_pct"])) for r in points)
    bound = max(0.2, (int(bound * 10) + 1) / 10)

    def x(value):
        return 376 + value / bound * 172

    for v in (-bound, -bound / 2, 0, bound / 2, bound):
        f.line(x(v), 303, x(v), 607, NAVY if not v else GRID, 1.5 if not v else 1)
        f.text(x(v), 639, f"{v:.2f}%", 15, MUTED, 400, "middle")
    for i, r in enumerate(points):
        y = 340 + 76 * i
        f.text(82, y + 7, str(r["context"]) if i < 3 else "合并", 19, INK, 600)
        f.line(x(r["ci95_low_pct"]), y, x(r["ci95_high_pct"]), y, TEAL, 4)
        f.dot(x(r["relative_ppl_pct"]), y, 8, TEAL, PAPER, 2)
        f.text(676, y + 7, f"{r['relative_ppl_pct']:+.3f}%", 18, INK, 600, "end")
    f.text(
        82,
        688,
        f"共 12,288 个计分位置，INT8 的 Top-1 一致率为 {points[-1]['top1_pct']:.2f}%。",
        17,
        MUTED,
    )
    f.title(766, 227, "答题准确率与发生变化的题目")
    f.key(779, 269, "BF16", NAVY)
    f.key(930, 269, "INT8", VIOLET)
    for i, (dataset, name) in enumerate((("mmlu", "MMLU 选项打分"), ("gsm", "GSM8K 在线生成"))):
        a, b = data[dataset][0], data[dataset][-1]
        y = 317 + i * 205
        f.text(767, y, name, 20, INK, 600)
        for j, (r, col) in enumerate(((a, NAVY), (b, VIOLET))):
            yy = y + 23 + 37 * j
            w = r["accuracy_pct"] * 6.25
            f.rect(767, yy, w, 22, col, 4)
            f.text(
                781 + w,
                yy + 18,
                f"{r['correct']}/{r['n']}   {r['accuracy_pct']:.1f}%",
                18,
                col,
                600,
            )
        f.text(767, y + 128, f"对转错 {b['loss']} 道", 18, NEG, 600)
        f.text(919, y + 128, f"错转对 {b['win']} 道", 18, POS, 600)
        f.text(1355, y + 128, f"配对检验 p = {b['mcnemar_p']:.3f}", 17, MUTED, 400, "end")
    f.footer(
        "Fused 的逐位置 logits 与 BF16 参考完全一致。GSM8K 中，原生、Fused 和 Pipeline 的 128 条生成摘要也逐一相同。",
        "测试仅覆盖抽样子集。MMLU 比较 A 至 D 的下一个 token，GSM8K 在缺少指定标记时取最后一个数字。小样本无法证明精度等价。",
    )
    return f.finish()


def initial(tables, raw=RAW):
    return {
        "01-grid": grid(tables),
        "02-overlap": timeline(tables, raw),
        "03-quality": quality(tables),
    }


def kernel(data):
    f = Figure(
        "04   /   HARDWARE COUNTERS",
        "通信内核的等待发生在哪里",
        "Nsight Compute  ·  GPU 0  ·  两项指标分别以活跃 warp 为分母。条长是采样比例，不能直接换算成耗时。",
        892,
    )
    f.card(48, 180, 1344, 566)
    f.key(87, 222, "屏障等待  ·  Barrier", NAVY)
    f.key(366, 222, "长延迟依赖  ·  Long scoreboard", TEAL)
    f.text(1100, 222, "每块线程", 17, MUTED, 600, "middle")
    f.text(1266, 222, "寄存器 / 线程", 17, MUTED, 600, "middle")
    scale = 6.4
    for v in range(0, 101, 20):
        xx = 315 + v * scale
        f.line(xx, 285, xx, 712, GRID)
        f.text(xx, 267, str(v) + "%", 16, MUTED, 500, "middle")
    groups = [
        ("push", "reduce", "Push · 1 CTA"),
        ("push-grid8", "reduce", "Push · 8 CTA"),
        ("hierarchical", "reduce", "分层 · 1 CTA"),
        ("fused", "d2h", "Fused · D2H"),
        ("fused", "h2d", "Fused · H2D"),
        ("int8", "d2h", "INT8 · D2H"),
        ("int8", "h2d", "INT8 · H2D"),
    ]
    for i, (mode, d, label) in enumerate(groups):
        r = next(
            x
            for x in data["counters"]
            if x["mode"] == mode and x["direction"] == d and x["bytes"] in (32768, 28 * 1024**2)
        )
        yy = 289 + i * 60 + int(i >= 3) * 19
        if i == 3:
            f.line(80, yy - 18, 1360, yy - 18, GRID, 2)
        f.text(85, yy + 23, label, 19, INK, 600)
        for j, (k, color) in enumerate([("barrier_pct", NAVY), ("long_scoreboard_pct", TEAL)]):
            value = r[k]
            fy = yy + j * 21
            f.rect(315, fy, value * scale, 15, color, 3)
            f.text(324 + value * scale, fy + 14, f"{value:.1f}%", 16, color, 600)
        f.text(1100, yy + 24, int(r["threads"]), 18, INK, 500, "middle")
        f.text(1266, yy + 24, int(r["registers"]), 18, INK, 500, "middle")
    f.footer(
        "上方三行是 32 KiB 四卡规约，计数范围含 128 次图内调用。下方四行是 28 MiB KV 的单个搬运或编解码内核，未计独立 DMA。",
        "D2H 表示 GPU 写入主机，H2D 表示写回 GPU。较高的等待占比可以提示优化方向，不能单独证明改写后会加速。",
    )
    return f.finish()


PAIR_NAMES = {
    "ref": "NCCL + 原生",
    "fused": "NCCL + Fused",
    "push": "Push + 原生",
    "both": "Push + Fused",
    "fi": "FlashInfer + 原生",
    "fi-fused": "FlashInfer + Fused",
}
ROUTERS = [
    ("baseline", "Baseline", NAVY),
    ("load-aware", "Load-Aware", GOLD),
    ("token-aware", "Token-Aware", TEAL),
]
SHAPE_NAMES = {
    "chat": "短交互",
    "generation": "长输出",
    "qa": "中等问答",
    "rag": "检索",
    "document": "文档",
    "mixed": "混合",
}
ARM_NAMES = {
    "dp2": "DP2",
    "native": "原生 NIXL",
    "fused": "Fused",
    "pipeline": "Pipeline",
    "int8-bulk": "INT8 整批",
    "int8": "INT8 流水",
}


def joint_figure(tables, latency=False):
    rows = tables["joint"]
    key = "ttft_p95_ms" if latency else "out_tok_s"
    title = "六卡联测的首字延迟 P95" if latency else "六卡联测的输出吞吐"
    unit = "ms" if latency else "token/s"
    f = Figure(
        "06   /   TAIL LATENCY" if latency else "05   /   GATEWAY",
        title,
        "Mac → LiteLLM → Dynamo → vLLM  ·  每行固定一组 TP4 和 PD 后端，同一部署依次切换三种代理策略。",
        1016,
    )
    f.card(48, 180, 1344, 704)
    for j, (_, label, color) in enumerate(ROUTERS):
        f.key(90 + 210 * j, 224, label, color)
    f.text(
        1353,
        224,
        "中位数及三轮范围  ·  " + ("越低越好" if latency else "越高越好"),
        17,
        MUTED,
        500,
        "end",
    )
    f.text(86, 276, "TP4 + PD", 18, MUTED, 600)
    for i, label in enumerate(PAIR_NAMES.values()):
        yy = 299 + i * 94
        f.line(82, yy, 1352, yy)
        f.text(84, yy + 53, label, 18, INK, 600)
    for k, c in enumerate(["C4", "C16"]):
        x = 317 + k * 514
        sub = [r for r in rows if r["case"] == c]
        cap = 1.05 * max(r[key + "_max"] for r in sub)
        f.text(x, 276, "并发 " + c[1:] + "  ·  " + unit, 19, INK, 600)
        f.text(x + 470, 276, "0 – " + str(round(cap)), 15, MUTED, 400, "end")
        for i, pair in enumerate(PAIR_NAMES):
            for j, (s, _, color) in enumerate(ROUTERS):
                r = next(x for x in sub if x["strategy"] == s and x["pair"] == pair)
                y = 319 + i * 94 + 24 * j
                v = 385 * r[key] / cap
                a, b = 385 * r[key + "_min"] / cap, 385 * r[key + "_max"] / cap
                f.rect(x, y - 7, v, 14, mix(color, 0.27), 3)
                f.line(x + a, y, x + b, y, color, 2.5)
                f.dot(x + v, y, 5, color, PAPER, 1)
                f.text(x + 470, y + 6, f"{r[key]:,.0f}", 17, color, 600, "end")
    f.footer(
        "每点 3 次独立启动 × 96 次请求。圆点表示三轮中位数，横线跨越三轮最小值与最大值。左右两列分开定标。",
        "同一批次里 75% 为 128 输入 / 64 输出上限，其余为 1,024 输入 / 256 输出上限。计时包含网关、SSH 及流式返回。",
    )
    return f.finish()


def color_signed(value):
    return (
        mix(POS if value > 0 else NEG, min(0.85, 0.035 + 0.86 * abs(value) / 100))
        if abs(value) >= 0.05
        else "#F2F5F6"
    )


def boundary_figure(tables):
    rows = tables["boundary"]
    f = Figure(
        "07   /   DISAGGREGATION",
        "两张卡上，PD 分离在哪些负载下有收益",
        "相对双副本 DP2 的达标率差，单位为百分点。绿色较高，橙色较低。每格都是相同模型、相同到达序列的三轮中位数之差。",
        1137,
    )
    f.card(48, 180, 1344, 816)
    f.text(80, 227, "输入 / 输出上限", 17, MUTED, 600)
    f.text(307, 227, "负载", 17, MUTED, 600, "middle")
    f.text(425, 227, "请求/s", 17, MUTED, 600, "middle")
    f.text(552, 227, "DP2 达标率", 17, MUTED, 600, "middle")
    modes = list(ARM_NAMES)[1:]
    for j, mode in enumerate(modes):
        f.text(700 + j * 147, 227, ARM_NAMES[mode], 18, INK, 600, "middle")
    from .load import LEVELS, SHAPES

    index = {(r["arm"], r["profile"], r["level"]): r for r in rows}
    for i, (profile, name) in enumerate(SHAPE_NAMES.items()):
        y = 251 + i * 121
        f.line(80, y - 6, 1355, y - 6)
        f.text(80, y + 43, name, 19, INK, 650)
        f.text(
            80,
            y + 77,
            " / ".join(map(str, SHAPES[profile])) if profile in SHAPES else "5 种长度",
            17,
            MUTED,
        )
        for k, level in enumerate(LEVELS):
            yy = y + k * 37
            ref = index["dp2", profile, level]
            f.text(307, yy + 24, f"{level:.0%}", 18, MUTED, 500, "middle")
            f.text(425, yy + 24, f"{ref['rate']:.2f}", 18, INK, 500, "middle")
            f.text(552, yy + 24, f"{ref['attain_pct']:.1f}%", 18, NAVY, 600, "middle")
            for j, m in enumerate(modes):
                x = 700 + j * 147
                delta = index[m, profile, level]["attain_pct"] - ref["attain_pct"]
                f.rect(x - 71, yy + 1, 142, 33, color_signed(delta), 4)
                f.text(
                    x,
                    yy + 24,
                    f"{delta:+.1f}" if abs(delta) > 0.05 else "0",
                    17,
                    PAPER if abs(delta) > 75 else INK,
                    600,
                    "middle",
                )
    f.footer(
        "门槛为 TTFT ≤ 500 ms 且 TPOT ≤ 15 ms。每点 40 次开环请求，轮换三次。负载档位按各自形状的 DP2 校准速率换算。",
        "原生、Fused 和 Pipeline 传送 BF16。最右两列使用有损 INT8。两组达标率相同或同时接近零时，还应结合延迟与吞吐判断。",
    )
    return f.finish()


def confirm_figure(tables):
    sub = tables["confirm"]
    cases = sorted({(r["case"], r["rate"]) for r in sub})
    arms = [(m, name) for m, name in PAIR_NAMES.items() if any(r["pair"] == m for r in sub)]
    routers = [(s, n, c) for s, n, c in ROUTERS if any(r["strategy"] == s for r in sub)]
    items = [(m, a, s, n, c) for m, a in arms for s, n, c in routers]
    height = 67 + len(items) * 39
    f = Figure(
        "08   /   HOLDOUT",
        "换一组请求，六卡系统能维持多少达标吞吐",
        "两张卡的边界实验确定形状和到达率后，在六卡集群复验。每组使用新输入编号和新的突发时序。",
        361 + len(cases) * height,
    )
    for i, (name, rate) in enumerate(cases):
        y = 179 + i * height
        f.card(48, y, 1344, height - 14)
        f.title(80, y + 37, SHAPE_NAMES[name] + f"   ·   {rate:.2f} 请求/s")
        f.text(530, y + 37, "达标请求/s", 17, MUTED, 600)
        for x, t in [(975, "达标率"), (1130, "首字 P95"), (1290, "PD 占比")]:
            f.text(x, y + 37, t, 17, MUTED, 600, "middle")
        cap = max(r["goodput_max"] for r in sub if r["case"] == name) or 1
        for j, (pair, label, s, n, color) in enumerate(items):
            r = next(
                r for r in sub if r["case"] == name and r["pair"] == pair and r["strategy"] == s
            )
            yy = y + 67 + 39 * j
            f.text(80, yy, label, 18, INK, 600)
            f.key(305, yy, n, color)
            f.rect(475, yy - 15, 328 * r["goodput"] / cap, 16, color, 3)
            f.text(886, yy, f"{r['goodput']:.2f}", 18, color, 700, "end")
            f.text(975, yy, f"{r['attain_pct']:.1f}%", 18, INK, 500, "middle")
            f.text(1130, yy, f"{r['ttft_p95_ms']:.0f} ms", 18, INK, 500, "middle")
            f.text(1290, yy, f"{r['routed_pd'] / r['ok']:.1%}", 18, INK, 500, "middle")
    f.footer(
        "条件为 TTFT ≤ 500 ms 且 TPOT ≤ 15 ms。每个工作负载独立定标。吞吐与延迟取三轮中位数，PD 占比按成功请求合计。",
        "选点使用双机实验的观测值。此处比较同一六卡部署中的组合，不能把跨阶段的差值归给单个算子。",
    )
    return f.finish()


def incident(data, raw=RAW):
    """One fully observed gateway interval. Identify it by a fixed selection rule."""
    import math

    from .joint import TRACES
    from .stats import blocks

    runs = [r for r in data["joint-runs"] if r["strategy"] in TRACES]
    case = max(runs, key=lambda x: x["ttft_p95_ms"])
    policy = case["strategy"]
    folder = raw / "gateway" / case["run"]
    h, items = next(
        (h, v) for h, v in blocks(folder / policy) if "C" + str(h["clients"]) == case["case"]
    )
    probes = [
        r
        for r in records(folder / "samples.jsonl")
        if r["deployment"] == "cluster-pd" and h["mono"] <= r["time"] < h["mono"] + h["seconds"]
    ]
    trace = [
        r
        for r in records(folder / TRACES[policy])
        if h["mono"] <= r["at"] < h["mono"] + h["seconds"]
    ]
    limited = [r for r in trace if len(r["scores"]) < 2]
    slow = sum(x.get("ttft_ms", 0) > 1000 for x in items)
    fails = sum(bool(r["error"]) for r in probes)
    label = PAIR_NAMES[case["pair"]]
    f = Figure(
        "09   /   REQUEST TRACE",
        "一次首字延迟尖峰中的选路和负载采集",
        f"两种自定义路由中首字 P95 最高的批次  ·  {label}  ·  {policy}  ·  并发 {h['clients']}  ·  第 {case['round']} 轮",
        976,
    )
    f.card(48, 180, 1344, 652)
    for x, name, c in [
        (92, "请求到首字的区间", NAVY),
        (390, "首字超过 1 秒", NEG),
        (663, "遥测采样完成", TEAL),
        (937, "采样失败", NEG),
    ]:
        f.key(x, 225, name, c)
    end = math.ceil(h["seconds"])

    def tx(t):
        return 323 + 1008 * t / end

    for i in range(7):
        x = tx(i * end / 6)
        f.line(x, 255, x, 767, GRID)
        f.text(x, 802, f"{i * end / 6:g} s", 17, MUTED, 400, "middle")
    f.text(86, 282, "PD 指标", 19, INK, 650)
    for r in probes:
        f.dot(tx(r["time"] - h["mono"]), 275, 6, NEG if r["error"] else TEAL, PAPER, 1)
    f.text(86, 326, "可评分候选不足两个", 18, INK, 600)
    for e in limited:
        x = tx(e["at"] - h["mono"])
        f.line(x, 306, x, 329, GOLD, 2)
    f.line(85, 348, 1352, 348)
    for tag, route, top, height in [
        ("cluster-pd", "PD", 369, 141),
        ("cluster-a", "TP4", 545, 211),
    ]:
        seq = sorted(
            (r for r in items if r.get("deployment") == tag and r["ok"]),
            key=lambda r: r["offset_us"],
        )
        f.text(86, top + 44, f"{route}  ·  {len(seq)} 条", 21, INK, 700)
        if seq:
            q = median(x["ttft_ms"] for x in seq)
            f.text(86, top + 80, f"首字中位数 {q:,.0f} ms", 17, MUTED, 500)
        for j, r in enumerate(seq):
            t = r["offset_us"] / 1e6
            yy = top + height * (j + 0.5) / len(seq)
            f.line(
                tx(t),
                yy,
                tx(t + r["ttft_ms"] / 1000),
                yy,
                NEG if r["ttft_ms"] > 1000 else NAVY,
                min(5, 0.75 * height / len(seq)),
            )
    f.footer(
        f"同一窗口内观察到 {fails} 次 PD 遥测采样失败、{len(limited)} 次候选不足和 {slow} 条首字超过 1 秒的请求。所有请求均纳入性能统计。",
        "各后端按发起时刻排序，横轴为自批次开始经过的时间。采样点与请求同用 Mac 单调时钟。时间相邻不足以证明因果关系。",
    )
    return f.finish()


def controls_figure(data):
    from benchmarks.figures import COLORS, scale

    from .controls import ISOLATED, REPLAY
    from .load import LEVELS, SHAPES

    f = Figure(
        "10   /   SENSITIVITY",
        "去掉并发排队，控制长请求的输出量",
        "上半图只发一个在途请求，输出上限固定为 128。下半图重放双机到达序列，把原上限 1,024 的请求改为 384。",
        1200,
    )
    rows = {(x["arm"], x["profile"], x["level"]): x for x in data["controls"]}
    ref = {(x["arm"], x["profile"], x["level"]): x for x in data["boundary"]}
    f.card(48, 180, 1344, 413)
    f.title(81, 225, "单并发首字延迟中位数")
    f.text(1353, 225, "单位为 ms，每一列单独定标，横线覆盖三轮范围", 17, MUTED, 500, "end")
    for j, k in enumerate(ISOLATED):
        x = 250 + 281 * j
        cap = scale(max(rows[a, k, None]["ttft_p50_high_ms"] for a in ARM_NAMES))
        f.text(x, 270, f"{SHAPES[k][0]:,} 输入", 18, INK, 600)
        f.text(x + 247, 270, f"0 – {cap:g}", 16, MUTED, 400, "end")
        for i, (a, label) in enumerate(ARM_NAMES.items()):
            v = rows[a, k, None]
            y = 311 + 46 * i
            if not j:
                f.key(87, y + 6, label, COLORS[a])
            f.rect(x, y - 8, 162, 16, "#EFF3F5", 3)
            f.rect(x, y - 8, 162 * v["ttft_p50_ms"] / cap, 16, COLORS[a], 3)
            f.line(
                x + 162 * v["ttft_p50_low_ms"] / cap,
                y,
                x + 162 * v["ttft_p50_high_ms"] / cap,
                y,
                INK,
                2,
            )
            f.dot(x + 162 * v["ttft_p50_ms"] / cap, y, 4, INK, PAPER, 1)
            f.text(x + 247, y + 6, f"{v['ttft_p50_ms']:,.1f}", 18, INK, 600, "end")
    f.card(48, 619, 1344, 449)
    f.title(81, 666, "同一批输入在不同输出上限下的达标率")
    f.text(1353, 666, "原始 → 降低上限后  ·  %", 18, MUTED, 600, "end")
    for j, k in enumerate(REPLAY):
        center = 509 + 566 * j
        f.text(center, 710, SHAPE_NAMES[k] + "负载", 19, INK, 650, "middle")
        f.line(center - 271, 721, center + 271, 721, GRID)
        for h, lvl in enumerate(LEVELS):
            x = center + (h - 1) * 183
            f.text(x, 749, f"{lvl:.0%}", 17, MUTED, 500, "middle")
            for i, (a, label) in enumerate(ARM_NAMES.items()):
                y = 779 + 46 * i
                if not h and not j:
                    f.key(87, y + 6, label, COLORS[a])
                before = ref[a, k, lvl]["attain_pct"]
                after = rows[a, k, lvl]["attain_pct"]
                f.rect(x - 88, y - 17, 176, 36, color_signed(after - before), 5)
                f.text(
                    x,
                    y + 7,
                    f"{before:.1f}  →  {after:.1f}",
                    18,
                    PAPER if abs(after - before) > 75 else INK,
                    550,
                    "middle",
                )
    f.footer(
        "每轮单并发每点 12 条，开环每点 40 条，各测三轮。门槛为 TTFT ≤ 500 ms 且 TPOT ≤ 15 ms。绿色表示达标率提高，橙色表示降低。",
        "改变上限也改变了生成工作量。原输入、编号与计划到达时间保持一致。补测独立于六卡复验的选点过程。",
    )
    return f.finish()


def pause_figure(data):
    from benchmarks.figures import COLORS

    cases = {
        r["arm"]: r for r in data["boundary"] if r["profile"] == "document" and r["level"] == 0.45
    }
    series = {
        (r["arm"], r["max_pause_ms"]): r
        for r in data["boundary-pauses"]
        if r["profile"] == "document" and r["level"] == 0.45
    }
    f = Figure(
        "11   /   STREAMING",
        "首字之后会停多久",
        f"8,192 输入、512 输出上限，{cases['dp2']['rate']:.2f} 请求/s。先要求首字 ≤ 500 ms、TPOT ≤ 15 ms，再逐步放宽最大停顿。",
        1044,
    )
    f.card(48, 180, 697, 464)
    f.card(764, 180, 628, 464)
    f.title(80, 226, "停顿上限与达标率")
    f.title(795, 226, "同一负载下的六种配置")
    draw = ("dp2", "native", "fused")
    f.legend(80, 268, [(ARM_NAMES[a], COLORS[a]) for a in draw], 168)

    def px(n):
        return 153 + 540 * n / 250

    def py(v):
        return 548 - v * 2.36

    for n in (0, 25, 50, 75, 100):
        f.line(px(0), py(n), px(250), py(n))
        f.text(px(0) - 16, py(n) + 6, f"{n}%", 16, MUTED, 500, "end")
    for n in range(0, 251, 50):
        f.text(px(n), 582, n, 17, TEAL if n == 100 else MUTED, 600 if n == 100 else 400, "middle")
    f.line(px(100), py(0), px(100), py(100), TEAL, 1.5)
    f.text(420, 619, "相邻非空内容事件的最大允许间隔（ms）", 17, MUTED, 500, "middle")
    for a in draw:
        path = []
        for limit in range(0, 251, 5):
            v = series[a, limit]["median_pct"]
            x, y = px(limit), py(v)
            path.append(f"M{x:g} {y:g}" if limit == 0 else f"H{x:g}V{y:g}")
        f.p.append(
            f'<path d="{"".join(path)}" fill="none" stroke="{COLORS[a]}" stroke-width="3.5" stroke-linejoin="round"/>'
        )
    for a in draw:
        f.dot(px(100), py(series[a, 100]["median_pct"]), 6, COLORS[a], PAPER, 1.5)
    for x, t in [(996, "首字"), (1110, "最大停顿"), (1225, "原门槛"), (1332, "加 100 ms")]:
        f.text(x, 276, t, 16, MUTED, 600, "middle")
    f.text(795, 276, "后端", 16, MUTED, 600)
    for i, (a, label) in enumerate(ARM_NAMES.items()):
        v = cases[a]
        y = 323 + i * 49
        f.line(795, y - 31, 1360, y - 31)
        f.key(801, y, label, COLORS[a])
        for x, k in [(996, "ttft_p95_ms"), (1110, "max_gap_p95_ms")]:
            f.text(x, y, f"{v[k]:,.1f}", 17, INK, 500, "middle")
        for x, limit in [(1225, None), (1332, 100)]:
            r = series[a, limit]["median_pct"]
            f.text(x, y, f"{r:.1f}%", 17, TEAL if limit else INK, 650, "middle")
    f.text(795, 616, "时间列均为逐轮 P95 的中位数，单位为毫秒。", 16, MUTED, 500)
    f.card(48, 663, 1344, 253)
    f.title(80, 707, "分别核对第一轮和后两轮")
    f.text(1356, 707, "达标数 / 每批 40 条", 17, MUTED, 500, "end")
    centers = [394, 759, 1124]
    for rnd, c in enumerate(centers, 1):
        f.text(
            c,
            746,
            "第一轮  ·  观察"
            if rnd == 1
            else ("第二轮  ·  复核" if rnd == 2 else "第三轮  ·  复核"),
            17,
            INK,
            650,
            "middle",
        )
        for i, a in enumerate(draw):
            y = 777 + i * 49
            if rnd == 1:
                f.key(87, y + 6, ARM_NAMES[a], COLORS[a])
            before = round(series[a, None][f"round{rnd}_pct"] * 0.4)
            after = round(series[a, 100][f"round{rnd}_pct"] * 0.4)
            f.rect(c - 146, y - 8, 196, 17, "#EFF3F5", 4)
            f.rect(c - 146, y - 8, 196 * before / 40, 17, mix(COLORS[a], 0.32), 4)
            f.rect(c - 146, y - 8, 196 * after / 40, 17, COLORS[a], 4)
            f.text(c + 155, y + 6, f"{before}  →  {after}", 18, INK, 600, "end")
    f.footer(
        "上图按每 5 ms 计算三轮达标率中位数。下图浅色为原门槛，深色再限制流中最大停顿不超过 100 ms。分母含整批请求。",
        "该负载选自第一轮观察，属于补充分析。停顿由客户端流事件测得，可能同时包含推理、传输与事件合并。默认门槛与复验选点保持不变。",
    )
    return f.finish()


def stream_figure(data, raw=RAW):
    from itertools import pairwise
    from math import ceil

    from .streaming import target

    runs = data["boundary-runs"]
    arms = ("dp2", "fused")
    series = {a: target(runs, a, 1, raw) for a in arms}
    n = 12
    limit = max(
        (r["offset_us"] + r["content_events_us"][-1]) / 1e6
        for rows in series.values()
        for r in rows[:n]
        if r["ok"]
    )
    limit = max(2, 2 * ceil((limit + 0.15) / 2))

    def x(us):
        return 155 + 915 * us / 1e6 / limit

    f = Figure(
        "12   /   DISPATCH TIMING",
        "新请求到达时，正在生成的响应有没有停顿",
        "低档 8K 文档第一轮，按发起顺序展示前 12 条请求。每行从发起画到最后一个非空内容事件，两组共用时间尺度。",
        1240,
    )
    f.card(48, 179, 1344, 71)
    f.legend(
        83, 222, [("首字前等待", "#AFBECD"), ("流式返回", TEAL), ("间隔 > 100 ms", NEG)], 239
    )
    f.dot(904, 215, 5, GOLD)
    f.text(920, 222, "请求发起时刻，含第 12 条之后的请求", 18, INK, 550)
    for i, a in enumerate(arms):
        rows = series[a]
        b = 269 + 433 * i
        f.card(48, b, 1344, 414)
        f.title(80, b + 43, ("双副本 DP2" if not i else "1P1D · Fused"))
        f.text(870, b + 43, "相对批次开始的时间", 16, MUTED, 500)
        for u, name in ((1176, "首字"), (1300, "最长停顿")):
            f.text(u, b + 44, name + " (ms)", 17, MUTED, 550, "middle")
        for t in range(9):
            xx = x(limit * t * 1e6 / 8)
            f.line(xx, b + 73, xx, b + 365, GRID)
            f.text(xx, b + 393, f"{limit * t / 8:g} s", 16, MUTED, 500, "middle")
        for r in rows:
            v = x(r["offset_us"])
            if v <= x(limit * 1e6):
                f.p.append(
                    f'<line x1="{v:g}" x2="{v:g}" y1="{b + 72}" y2="{b + 364}" stroke="{GOLD}" stroke-opacity=".48" stroke-dasharray="3 4"/>'
                )
                f.dot(v, b + 67, 4, GOLD)
        for j, r in enumerate(rows[:n]):
            y = b + 88 + 24 * j
            f.text(80, y + 5, f"#{j + 1:02}", 16, MUTED, 550)
            if not r["ok"]:
                f.text(1176, y + 5, "失败", 16, NEG, 550, "middle")
                continue
            start = x(r["offset_us"])
            ts = [r["offset_us"] + t for t in r["content_events_us"]]
            first = x(ts[0])
            f.rect(start, y - 5, first - start, 10, "#AFBECD", 2)
            f.rect(first, y - 5, x(ts[-1]) - first, 10, TEAL, 2)
            for u, v in pairwise(ts):
                if v - u > 100000:
                    f.rect(x(u), y - 7, x(v) - x(u), 14, NEG, 1)
            gap = max(v - u for u, v in pairwise(ts)) / 1000
            f.text(1176, y + 5, f"{r['ttft_ms']:.0f}", 16, NAVY, 600, "middle")
            f.text(1300, y + 5, f"{gap:.0f}", 16, NEG if gap > 100 else TEAL, 600, "middle")
    f.footer(
        "同一批请求的到达和响应时间戳均来自 Decode 主机上的客户端。竖虚线标记发起请求，红段表示相邻内容事件之间没有新内容到达。",
        "两组都按相同计划到达，序号对应相同输入。未记录每个 DP2 请求的实际副本及其 CUDA 排队时间，不能据图单独断定停顿的原因。",
    )
    return f.finish()


def length_figure(data):
    """Keep the reference backend fixed across original, capped and balanced traffic."""
    views = [
        ("confirm", "原始复验", "上限 1,024 · 每种策略每轮各用一组前缀"),
        ("recheck", "缩短上限", "上限 384 · 沿用各策略在原始复验的输入与时序"),
        ("crossover", "同输入对照", "上限 1,024 · 每种策略每轮都跑全部三组前缀"),
    ]
    series = {
        (task, r["strategy"]): r
        for task, _, _ in views
        for r in data[task]
        if r["case"] == "generation" and r["pair"] == "ref"
    }
    rate = series["confirm", "baseline"]["rate"]
    maximum = max(r["ttft_p95_ms"] for r in series.values()) or 1
    f = Figure(
        "13   /   OUTPUT LENGTH",
        "比较长输出的调度延迟前，先对齐生成工作量",
        f"六卡  ·  NCCL + 原生 NIXL  ·  输入 128 token  ·  每秒 {rate:.3f} 条请求。两组补测用于解释原始复验的差异。",
        1030,
    )
    for i, (task, label, desc) in enumerate(views):
        y = 182 + 245 * i
        f.card(48, y, 1344, 230)
        f.title(79, y + 40, label)
        f.text(307, y + 39, desc, 18, MUTED)
        for x, txt in [
            (80, "路由策略"),
            (288, "平均生成 token"),
            (621, "首字 P95 · ms"),
            (952, "未到上限 / 请求数"),
            (1195, "达标请求/s"),
        ]:
            f.text(x, y + 82, txt, 17, MUTED, 600)
        for j, (strategy, name, col) in enumerate(ROUTERS):
            r = series[task, strategy]
            yy = y + 120 + j * 40
            f.key(85, yy, name, col)
            mean = r["generated_tokens"] / r["ok"]
            for x, ratio, value in (
                (288, mean / 1024, mean),
                (621, r["ttft_p95_ms"] / maximum, r["ttft_p95_ms"]),
            ):
                f.rect(x, yy - 14, 206, 15, GRID, 3)
                f.rect(x, yy - 14, 206 * ratio, 15, col, 3)
                f.text(x + 284, yy, f"{value:,.1f}", 18, INK, 600, "end")
            f.text(1024, yy, f"{r['short_outputs']} / {r['n']}", 19, INK, 500, "middle")
            f.text(1247, yy, f"{r['goodput']:.3f}", 19, INK, 600, "middle")
    f.footer(
        "平均长度按成功请求合计，首字与达标吞吐取三轮中位数。每一列使用统一刻度。缩短上限也减少了服务要做的工作。",
        "同输入对照复用三个原始参考部署，另加六次独立部署。策略轮换之后，实际路线、输出长度和文本仍可能不同。",
    )
    return f.finish()


def paired_figure(data):
    rows = data["crossover-paired"]
    cases = list(dict.fromkeys(r["case"] for r in data["crossover-runs"]))
    groups = []
    for case in cases:
        for strategy, name, col in ROUTERS[1:]:
            selected = [r for r in rows if r["case"] == case and r["strategy"] == strategy]
            totals = {
                key: sum(r[key] for r in selected)
                for key in (
                    "n",
                    "paired_success",
                    "changed_length",
                    "changed_route",
                    "lost_slo",
                    "gained_slo",
                )
            }
            groups.append((case, name, col, totals))
    cap = max(max(v["gained_slo"], v["lost_slo"]) for _, _, _, v in groups) or 1
    height = 177 + 145 * len(cases)
    f = Figure(
        "14   /   MATCHED INPUTS",
        "相同输入换调度策略，有多少请求跨过达标线",
        "六卡  ·  NCCL + 原生 NIXL  ·  每条请求与相同输入和计划时刻下的 Baseline 配对。达标要求为首字 ≤ 500 ms 且 TPOT ≤ 15 ms。",
        height + 320,
    )
    f.card(48, 180, 1344, height)
    f.key(88, 225, "原本达标，换策略后超限", NEG)
    f.key(425, 225, "原本超限，换策略后达标", TEAL)
    f.text(1350, 225, "计数单位为请求", 17, MUTED, 500, "end")
    for x, name in [
        (86, "负载"),
        (223, "路由策略"),
        (496, "失去达标"),
        (765, "新增达标"),
        (942, "净增"),
        (1083, "更换路线"),
        (1263, "长度变化"),
    ]:
        f.text(x, 284, name, 18, MUTED, 600, "start" if x < 400 else "middle")
    center = 629
    for i, (case, name, col, v) in enumerate(groups):
        y = 343 + (i // 2) * 145 + (i % 2) * 54
        if i % 2 == 0:
            f.line(82, y - 35, 1353, y - 35)
            f.text(86, y + 25, SHAPE_NAMES[case], 20, INK, 700)
            f.line(center, y - 24, center, y + 65, MUTED, 1)
        f.key(230, y, name, col)
        lose = v["lost_slo"]
        gain = v["gained_slo"]
        left = lose * 185 / cap
        right = gain * 185 / cap
        f.rect(center - left, y - 15, left, 18, NEG, 3)
        f.rect(center, y - 15, right, 18, TEAL, 3)
        f.text(center - left - 14, y, str(lose), 19, NEG, 700, "end")
        f.text(center + right + 14, y, str(gain), 19, TEAL, 700)
        f.text(
            942,
            y,
            f"{gain - lose:+d}",
            21,
            POS if gain > lose else NEG if lose > gain else INK,
            700,
            "middle",
        )
        for x, k in [(1083, "changed_route"), (1263, "changed_length")]:
            f.text(x, y, f"{v[k]} / {v['paired_success']}", 18, INK, 500, "middle")
    f.footer(
        "分母为两侧都成功的配对请求。横条只显示达标状态改变的请求。两种策略共用同一批基线，请勿将两行相加。",
        "更换路线与长度变化可以同时发生。批处理交错、流式转发和独立部署时的环境波动仍会影响结果。",
    )
    return f.finish()


def all_figures(data, raw=RAW):
    return {
        **initial(data, raw),
        "04-kernel": kernel(data),
        "05-joint": joint_figure(data),
        "06-tail": joint_figure(data, True),
        "07-boundary": boundary_figure(data),
        "08-confirmation": confirm_figure(data),
        "09-incident": incident(data, raw),
        "10-controls": controls_figure(data),
        "11-pauses": pause_figure(data),
        "12-stream": stream_figure(data, raw),
        "13-length": length_figure(data),
        "14-matched": paired_figure(data),
    }
