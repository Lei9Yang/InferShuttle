"""Vector figures rendered directly from the audited measurements, without chart dependencies."""

import math
from html import escape

from .summary import ARMS, PD

W = 1440
BG = "#F5F7F8"
INK = "#14283E"
MUTED = "#54687C"
GRID = "#DCE4EA"
PAPER = "#FFFFFF"
POS = "#087969"
NEG = "#AD4527"
NAVY = "#355976"
VIOLET = "#7754B6"
BLUE = "#2266B0"
GOLD = "#B16B13"
TEAL = "#008877"
COLORS = dict(
    nccl=NAVY,
    flashinfer=VIOLET,
    push=TEAL,
    hierarchical=GOLD,
    default="#6389B2",
    dp2=NAVY,
    native=BLUE,
    fused=TEAL,
    pipeline="#B77419",
    int8=VIOLET,
    **{"int8-bulk": "#9366B8"},
)
NAMES = dict(
    nccl="NCCL · PHB",
    flashinfer="FlashInfer PCIe",
    push="Push",
    hierarchical="Hierarchical",
    default="vLLM 默认",
    dp2="双副本 DP2",
    native="原生 NIXL",
    fused="Fused",
    pipeline="Pipeline",
    int8="INT8 + Pipeline",
    **{"int8-bulk": "INT8 · 整批"},
)
DISPLAY = {key: NAMES[key.split("-", 1)[1]] for key in ARMS}
DISPLAY.update({key: NAMES[key] for key in PD})


class Figure:
    def __init__(self, num, heading, subtitle, h):
        self.h = h
        self.p = [
            f'<svg viewBox="0 0 {W} {h}" width="{W}" height="{h}" xmlns="http://www.w3.org/2000/svg" role="img">',
            f"<title>{escape(heading)}</title><desc>{escape(subtitle)}</desc>",
            '<style>text{font-family:Inter,"Helvetica Neue",Arial,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>',
        ]
        self.rect(0, 0, W, h, BG)
        self.rect(0, 0, W, 7, TEAL)
        self.text(50, 49, "DISTRIBUTED INFER    /    P0    ·    " + num, 17, TEAL, 700)
        self.text(W - 50, 49, "RTX PRO 5000 72 GB     /     BF16", 17, MUTED, 600, "end")
        self.text(49, 103, heading, 40, INK, 700)
        self.text(51, 146, subtitle, 21, MUTED)

    def text(self, x, y, val, size=19, color=INK, bold=400, align="start"):
        self.p.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{escape(str(val))}</text>'
        )

    def rect(self, x, y, w, h, fill=PAPER, radius=0):
        self.p.append(
            f'<rect x="{x:g}" y="{y:g}" width="{max(w, 0):g}" height="{max(h, 0):g}" rx="{radius:g}" fill="{fill}"/>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, weight=1):
        self.p.append(
            f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{weight}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, r, color, edge="none", width=1):
        self.p.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}" stroke="{edge}" stroke-width="{width}"/>'
        )

    def legend(self, x, y, items, step):
        for i, (name, color) in enumerate(items):
            self.rect(x + i * step, y - 14, 17, 17, color, 4)
            self.text(x + i * step + 27, y, name, 18, INK, 600)

    def footer(self, first, second):
        self.line(50, self.h - 94, W - 50, self.h - 94)
        self.text(50, self.h - 58, first, 18, INK, 600)
        self.text(50, self.h - 25, second, 17, MUTED)

    def finish(self):
        return "\n".join([*self.p, "</svg>"]) + "\n"


def scale(x):
    unit = 10 ** math.floor(math.log10(max(x, 1e-5)))
    return unit * next(t for t in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if t * unit >= x)


def mix(hue, v):
    values = [int(hue[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 * (1 - v) + a * v):02x}" for a in values)


def collective_figure(data):
    f = Figure(
        "01    /    COLLECTIVES",
        "四卡 AllReduce 在真实解码形状下的耗时",
        "CUDA Graph 回放  ·  每卡每步 1,024 个 BF16 元素 × batch  ·  纵轴为单次规约的中位耗时，越低越好",
        865,
    )
    modes = ("nccl", "flashinfer", "push", "hierarchical")
    f.rect(48, 180, 1344, 556, PAPER, 16)
    f.legend(111, 226, [(NAMES[m], COLORS[m]) for m in modes], 325)
    values = {(r["bytes"], r["backend"]): r for r in data["allreduce"] if r["series"] == "decode"}
    limit = scale(1.12 * max(r["gpu_p50_us"] for r in values.values()))
    low, high = 650, 282
    for t in range(5):
        y = low - (low - high) * t / 4
        f.line(128, y, 1350, y)
        f.text(111, y + 6, f"{limit * t / 4:g}", 17, MUTED, 400, "end")
    f.text(89, 264, "µs", 17, MUTED, 500)
    for i, batch in enumerate([1, 2, 4, 8, 16]):
        center = 249 + 244 * i
        for j, m in enumerate(modes):
            v = values[batch * 2048, m]["gpu_p50_us"]
            x = center + 54 * (j - 1.5)
            y = low - v / limit * (low - high)
            f.rect(x - 20, y, 40, low - y, COLORS[m], 3)
            f.text(x, y - 12, f"{v:.2f}", 16, INK, 600, "middle")
        f.text(center, 684, "B = " + str(batch), 20, INK, 600, "middle")
        f.text(center, 712, f"{batch * 2} KiB", 17, MUTED, 400, "middle")
    f.footer(
        "每轮取四个 rank 中最慢的平均耗时，再对 21 轮取中位数。各后端同流、同输入、同样使用预分配输出。",
        "FlashInfer PCIe 先完成调优并校验形状。B = 16 仅用于微基准，服务实验的最大并发为 8。原始数据见 raw/micro/decode。",
    )
    return f.finish()


def sweep_figure(data):
    f = Figure(
        "02    /    TOPOLOGY",
        "小消息规约与拓扑配对选择",
        "四张 GPU 的 12 条有向 P2P 读写链路均可用  ·  上图比较两种 NCCL 设置，下表比较六种固定配对",
        994,
    )
    values = {
        (r["series"], r["execution"], r["bytes"], r["backend"]): r["gpu_p50_us"]
        for r in data["allreduce"]
    }
    specs = [
        ("tp_auto", "nccl", "NCCL · Auto", BLUE),
        ("tp_phb", "nccl", "NCCL · PHB", NAVY),
        ("tp_phb", "push", "Push", TEAL),
        ("tp_phb", "hierarchical", "Hierarchical", GOLD),
    ]
    f.rect(48, 173, 1344, 405, PAPER, 15)
    f.legend(113, 211, [(name, c) for _, _, name, c in specs], 324)
    sizes = [512 * 2**i for i in range(7)]
    lim = scale(
        max(values[s, e, b, m] for s, m, _, _ in specs for b in sizes for e in ["eager", "graph"])
        * 1.02
    )
    for idx, e in enumerate(["eager", "graph"]):
        left = 126 + idx * 672
        f.text(left - 18, 259, "Eager" if e == "eager" else "CUDA Graph", 22, INK, 700)
        f.text(left + 533, 259, "中位耗时 · µs", 17, MUTED, 500, "end")
        for t in range(5):
            y = 515 - 212 * t / 4
            f.line(left, y, left + 534, y)
            f.text(left - 14, y + 5, f"{t * lim / 4:g}", 16, MUTED, 400, "end")
        for i, b in enumerate(sizes):
            f.text(
                left + i * 89,
                549,
                "512 B" if b == 512 else f"{b // 1024} KiB",
                15,
                MUTED,
                500,
                "middle",
            )
        for s, mode, _, color in specs:
            pts = [
                (left + i * 89, 515 - 212 * values[s, e, b, mode] / lim)
                for i, b in enumerate(sizes)
            ]
            for p, q in zip(pts[:-1], pts[1:], strict=True):
                f.line(*p, *q, color, 3.2)
            for x, y in pts:
                f.dot(x, y, 5, color, PAPER, 1.6)
    f.rect(48, 598, 1344, 276, PAPER, 15)
    f.text(77, 638, "分层规约 · CUDA Graph", 22, INK, 700)
    f.text(
        1360, 638, "固定配对按第一阶段与第二阶段的 XOR 掩码标记，单位 µs", 17, MUTED, 400, "end"
    )
    cols = ["fixed-12", "fixed-13", "fixed-21", "fixed-23", "fixed-31", "fixed-32"]
    xs = [103, 260, 395, 530, 665, 800, 935, 1102, 1281]
    for x, name in zip(
        xs,
        [
            "消息",
            "1 / 2",
            "1 / 3",
            "2 / 1",
            "2 / 3",
            "3 / 1",
            "3 / 2",
            "自动选择",
            "距最快固定值",
        ],
        strict=True,
    ):
        f.text(x, 682, name, 17, MUTED, 600, "middle")
    for i, r in enumerate(row for row in data["pairing"] if row["execution"] == "graph"):
        y = 723 + i * 52
        f.line(71, y - 27, 1362, y - 27)
        f.text(xs[0], y + 5, str(r["bytes"] // 1024) + " KiB", 18, INK, 600, "middle")
        for x, col in zip(xs[1:-2], cols, strict=True):
            if col == r["fastest"]:
                f.rect(x - 51, y - 21, 102, 36, "#D9F3EA", 7)
            f.text(
                x, y + 5, f"{r[col]:.3f}", 18, POS if col == r["fastest"] else INK, 600, "middle"
            )
        f.text(xs[-2], y + 5, f"{r['selected_us']:.3f}", 18, INK, 700, "middle")
        f.text(
            xs[-1],
            y + 5,
            f"{r['regret_pct']:+.1f}%",
            19,
            NEG if r["regret_pct"] > 0 else POS,
            700,
            "middle",
        )
    f.footer(
        "配对启发式来自启动时的定向写入探测。绿色标记为各行实测最快的固定配对，展示值经四舍五入。",
        "超过 32 KiB 的调用由 vLLM 原有通信器处理。64 KiB 至 4 MiB 的 NCCL 数据另见 summary/allreduce.csv。",
    )
    return f.finish()


def kv_figure(data):
    f = Figure(
        "03    /    KV TRANSFER",
        "KV 搬运与跨机读取分别计时",
        "4 个非连续物理页  ·  每页 64 个 token  ·  两种层数分别计量  ·  横轴为 31 轮耗时的中位数，越短越好",
        962,
    )
    rows = {(r["phase"], r["layers"], r["mode"]): r for r in data["kv"]}
    stages = [
        ("native", "原生搬运", NAVY),
        ("fused", "Fused", TEAL),
        ("local_chunks", "分块写回", GOLD),
        ("int8", "INT8", VIOLET),
    ]
    reads = [
        ("fused", "整批读取", TEAL),
        ("deferred", "延后回写", NAVY),
        ("pipeline", "逐页流水", GOLD),
        ("pipeline2", "两页一组", BLUE),
    ]
    for y, phase, title, note, spec in (
        (175, "stage", "单卡  /  GPU → CPU → GPU", "包括同步与编解码，不经过网络", stages),
        (
            524,
            "peer",
            "双机  /  NIXL READ → GPU",
            "从预置的 CPU 缓冲读取，计至接收端 GPU 可用",
            reads,
        ),
    ):
        f.rect(48, y, 1344, 319, PAPER, 16)
        f.text(77, y + 44, title, 24, INK, 700)
        f.text(1360, y + 43, note, 17, MUTED, 400, "end")
        f.line(719, y + 73, 719, y + 296)
        for col, layers in enumerate([4, 28]):
            x = 80 + col * 669
            f.text(x, y + 89, f"{layers} 层    ·    原始数据 {layers} MiB", 18, INK, 600)
            f.text(x + 599, y + 88, "毫秒", 16, MUTED, 400, "end")
            limit = max(rows[phase, layers, m]["total_p50_us"] for m, _, _ in spec)
            for j, (mode, label, color) in enumerate(spec):
                v = rows[phase, layers, mode]["total_p50_us"]
                ypos = y + 130 + 46 * j
                f.text(x, ypos + 7, label, 18, INK, 500)
                f.rect(x + 125, ypos - 10, 350, 20, "#EFF3F6", 4)
                f.rect(x + 125, ypos - 10, v / limit * 350, 20, color, 4)
                f.text(x + 598, ypos + 7, f"{v / 1000:.3f}", 19, INK, 600, "end")
    f.footer(
        "两栏各自以组内最慢路径为满刻度。延后回写与逐页流水使用相同的分块和窗口，仅改变 H2D 的发起时机。",
        "INT8 为有损传输，编码大小含 scale。双机微基准使用同一份 BF16 载荷，包含请求构造、NIXL 读取、回写与 GPU 同步。",
    )
    return f.finish()


def color(arm):
    return COLORS[arm if arm in PD else arm.split("-", 1)[1]]


def heatmap(data, scope):
    is_tp = scope == "tp"
    arms = ARMS if is_tp else PD
    header = "TP4 服务吞吐" if is_tp else "双机服务吞吐"
    note = (
        "每个执行模式独立以显式 NCCL · PHB 为基线"
        if is_tp
        else "同两张卡、每个 worker 配置 2 GiB KV，以原生 1P1D 为基线"
    )
    h = 1110 if is_tp else 850
    f = Figure(
        "04    /    TP4" if is_tp else "05    /    TWO HOSTS",
        header + "    /    输出 token 每秒",
        note + "  ·  绿色表示更高，橙色表示更低",
        h,
    )
    f.rect(48, 177, 1344, h - 298, PAPER, 16)
    tab = {(r["arm"], r["clients"], r["prompt"]): r for r in data["serving"]}
    x0, w = 320, 174
    for col, length in enumerate([128, 1024]):
        x = x0 + col * 3 * w
        f.text(x + 1.5 * w, 219, f"输入 {length:,} token", 22, INK, 700, "middle")
        f.line(x + 8, 237, x + 3 * w - 8, 237)
        for j, c in enumerate([1, 4, 8]):
            f.text(x + (j + 0.5) * w, 265, "C = " + str(c), 17, MUTED, 600, "middle")
    f.text(79, 261, "执行路径", 18, MUTED, 600)
    start = 286
    for idx, arm in enumerate(arms):
        y = start + idx * 71 + (52 if is_tp and idx >= 4 else 0)
        if is_tp and idx == 4:
            f.line(74, y - 29, 1360, y - 29)
        if is_tp:
            f.text(
                98, y + 22, "EAGER" if arm.startswith("eager") else "CUDA GRAPH", 13, MUTED, 600
            )
        f.rect(77, y + 11, 6, 42, color(arm), 3)
        f.text(98, y + (49 if is_tp else 39), DISPLAY[arm], 19, INK, 600)
        ref = arm.split("-")[0] + "-nccl" if is_tp else "native"
        for j, (length, c) in enumerate((n, c) for n in (128, 1024) for c in (1, 4, 8)):
            row = tab[arm, c, length]
            v = row["output_tps"]
            diff = 100 * (v / tab[ref, c, length]["output_tps"] - 1)
            x = x0 + j * w
            tone = POS if diff >= 0 else NEG
            fill = mix(tone, min(0.245, 0.03 + abs(diff) ** 0.7 * 0.019))
            label = f"{diff:+.1f}%"
            if ref == arm:
                fill, tone, label = "#EDF1F6", MUTED, "基线"
            f.rect(x + 4, y, w - 8, 63, fill, 6)
            f.text(x + w / 2, y + 26, f"{v:,.1f}", 22, INK, 700, "middle")
            f.text(x + w / 2, y + 50, label, 16, tone, 600, "middle")
    f.footer(
        "三轮输出 token 总数除以三轮计时总时长。C 为闭环并发数，生成长度 64。每个单元格含 108 或 216 条正式请求。",
        "同一组四卡，Eager 与 CUDA Graph 分开比较。vLLM 默认保留自动选择，其他行使用 PHB 策略。"
        if is_tp
        else "双副本由同一个 Dynamo 前端路由。两种 INT8 仅压缩在途 KV，均有损。1P1D 使用 UCX TCP。",
    )
    return f.finish()


def tails(data, scope):
    is_tp = scope == "tp"
    arms = ARMS if is_tp else PD
    f = Figure(
        "06    /    TP4 LATENCY" if is_tp else "07    /    TWO HOSTS",
        ("TP4" if is_tp else "双机") + " 长输入延迟分布",
        "输入 1,024 token  ·  输出 64 token  ·  并发 8  ·  每组 216 条请求  ·  实心点为 P50，空心点为 P95，越靠左越好",
        1000 if is_tp else 776,
    )
    byarm = {r["arm"]: r for r in data["serving"] if r["prompt"] == 1024 and r["clients"] == 8}
    f.rect(48, 179, 1344, f.h - 301, PAPER, 16)
    for i, arm in enumerate(arms):
        y = 315 + i * 61 + (26 if is_tp and i >= 4 else 0)
        f.rect(74, y - 17, 6, 34, color(arm), 2)
        f.text(94, y + 7, DISPLAY[arm], 18, INK, 600)
        if is_tp:
            f.text(255, y + 6, "EG" if i < 4 else "CG", 14, MUTED, 700)
        if i == 4 and is_tp:
            f.line(74, y - 43, 1366, y - 43)
    for idx, (key, label) in enumerate(
        [("ttft", "首个内容片段  ·  TTFT"), ("tpot", "每输出 token  ·  TPOT")]
    ):
        left = 318 + 536 * idx
        f.text(left, 222, label, 21, INK, 700)
        f.text(left + 492, 222, "P50   /   P95  ·  ms", 16, MUTED, 500, "end")
        limit = scale(max(byarm[m][key + "_p95_ms"] for m in arms))
        width = 312
        for k in range(5):
            x = left + k * width / 4
            f.line(x, 275, x, f.h - 161, GRID)
            f.text(x, 261, f"{limit * k / 4:g}", 16, MUTED, 400, "middle")
        for i, arm in enumerate(arms):
            y = 315 + i * 61 + (26 if is_tp and i >= 4 else 0)
            a, b = (byarm[arm][key + f"_p{q}_ms"] for q in (50, 95))
            x, z = (left + t / limit * width for t in [a, b])
            f.line(x, y, z, y, color(arm), 3.5)
            f.dot(x, y, 6, color(arm))
            f.dot(z, y, 6, PAPER, color(arm), 2.6)
            f.text(
                left + 491,
                y + 6,
                f"{a:.1f}  /  {b:.1f}" if idx == 0 else f"{a:.2f}  /  {b:.2f}",
                17,
                INK,
                600,
                "end",
            )
    f.footer(
        "TTFT 从提交 HTTP 请求至首个非空内容片段。TPOT 用末首内容时差除以实际生成 token 数减一。",
        "EG 为 Eager，CG 为 CUDA Graph。P99、其他并发与输入长度见 summary/serving.csv。"
        if is_tp
        else "时间戳采自 Decode 主机上的同一个客户端。P99、到第二个内容片段的耗时及相邻片段间隔另见明细。",
    )
    return f.finish()


def contrast_figure(data):
    compare = [
        ("eager-default", "eager-nccl", "默认 → NCCL · PHB"),
        ("eager-nccl", "eager-push", "NCCL · PHB → Push"),
        ("eager-nccl", "eager-hierarchical", "NCCL · PHB → 分层"),
        ("eager-hierarchical", "eager-push", "分层 → Push"),
        ("graph-default", "graph-nccl", "默认 → NCCL · PHB"),
        ("graph-nccl", "graph-push", "NCCL · PHB → Push"),
        ("graph-nccl", "graph-hierarchical", "NCCL · PHB → 分层"),
        ("graph-flashinfer", "graph-push", "FlashInfer → Push"),
        ("graph-flashinfer", "graph-hierarchical", "FlashInfer → 分层"),
        ("dp2", "native", "双副本 → 原生 1P1D"),
        ("native", "fused", "原生 → Fused"),
        ("fused", "pipeline", "Fused → Pipeline"),
        ("fused", "int8-bulk", "Fused → INT8 整批"),
        ("int8-bulk", "int8", "INT8 整批 → 分块"),
    ]
    f = Figure(
        "08    /    PAIRED RUNS",
        "切换通信路径后，三轮吞吐变化是否一致",
        "并发 8  ·  以箭头左侧为基线  ·  短线覆盖三轮变化范围，圆点为配对变化的中位数，向右为提升",
        1318,
    )
    tab = {
        (r["reference"], r["test"], r["prompt"]): r
        for r in data["contrasts"]
        if r["clients"] == 8
    }
    f.rect(48, 180, 1344, 1014, PAPER, 16)
    f.text(78, 230, "TP4   /   Eager", 21, INK, 700)
    f.text(78, 526, "TP4   /   CUDA Graph", 21, INK, 700)
    f.text(78, 866, "双机   /   Eager", 21, INK, 700)
    f.line(74, 490, 1354, 490, GRID, 1.5)
    f.line(74, 831, 1354, 831, GRID, 1.5)

    def y_at(i):
        return 295 + i * 53 + 76 * ((i >= 4) + (i >= 9))

    for i, (_, _, label) in enumerate(compare):
        f.text(78, y_at(i) + 6, label, 19, INK, 500)
    for j, n in enumerate((128, 1024)):
        x = 385 + j * 512
        f.text(x, 224, f"输入 {n:,} token", 19, INK, 700)
        f.text(x + 448, 224, "配对中位数", 16, MUTED, 400, "end")
        for offset, count in ((0, 4), (4, 5), (9, 5)):
            entries = [tab[a, b, n] for a, b, _ in compare[offset : offset + count]]
            limit = scale(
                max(
                    max(abs(r["paired_tps_min_pct"]), abs(r["paired_tps_max_pct"]))
                    for r in entries
                )
            )
            center = x + 167
            for k in [-1, 0, 1]:
                xc = center + 167 * k
                f.line(
                    xc,
                    y_at(offset) - 21,
                    xc,
                    y_at(offset + count - 1) + 17,
                    GRID if k else "#8FA0AF",
                    1.1 if k else 1.8,
                )
                f.text(xc, y_at(offset) - 33, f"{k * limit:g}%", 15, MUTED, 500, "middle")
            for i, r in enumerate(entries):
                y = y_at(i + offset)
                lo, med, hi = (r[f"paired_tps_{q}_pct"] for q in ("min", "median", "max"))
                a, b, c = (center + v / limit * 167 for v in [lo, med, hi])
                clr = POS if lo > 0 else NEG if hi < 0 else MUTED
                f.line(a, y, c, y, clr, 4)
                f.line(a, y - 5, a, y + 5, clr, 2)
                f.line(c, y - 5, c, y + 5, clr, 2)
                f.dot(b, y, 7, clr, PAPER, 1.3)
                f.text(x + 445, y + 6, f"{med:+.1f}%", 19, clr, 700, "end")
    f.footer(
        "绿色代表三轮均提升，橙色代表三轮均下降，灰色代表方向不一致或持平。各分区独立对称刻度。",
        "每轮对相同输入、并发与请求顺序求吞吐比。三轮的最小值和最大值只描述重启波动，不能当作置信区间。",
    )
    return f.finish()


def figures(data):
    return {
        "01-allreduce": collective_figure(data),
        "02-topology": sweep_figure(data),
        "03-kv": kv_figure(data),
        "04-tp-throughput": heatmap(data, "tp"),
        "05-pd-throughput": heatmap(data, "pd"),
        "06-tp-latency": tails(data, "tp"),
        "07-pd-latency": tails(data, "pd"),
        "08-paired-changes": contrast_figure(data),
    }
