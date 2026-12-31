"""Rebuild comparison tables from unprofiled timing and scoped Nsight exports."""

from collections import Counter
from statistics import median

from .stats import RAW, grouped, quantile, records, require


def union_ns(items):
    spans = []
    for a, b, *_ in sorted(items):
        if not spans or spans[-1][1] < a:
            spans.append([a, b])
        else:
            spans[-1][1] = max(spans[-1][1], b)
    return sum(b - a for a, b in spans)


def overlap(row):
    kernels = [(x[0], x[1]) for x in row["activity_ns"] if x[3] == "kernel"]
    reads = [(a, b) for a, b, _ in row["read_ns"]]
    gpu = union_ns(kernels)
    common = gpu + union_ns(reads) - union_ns(kernels + reads)
    return dict(
        kernel_us=gpu / 1000,
        read_us=union_ns(reads) / 1000,
        common_us=common / 1000,
        overlap_pct=100 * common / gpu,
        wall_us=row["span_ns"] / 1000,
    )


def timelines(root):
    rows = records(root / "profile/kv-network.jsonl")
    e2e = records(root / "peerfinal/samples.jsonl")
    require(len(rows) == len(e2e) == 104, "NIXL trace count")
    times = {
        (r["mode"], r["payload_bytes"], r["trial"]): r["total_us"] for r in e2e if r["verified"]
    }
    network = []
    for (name, size), items in grouped(rows, "backend", "bytes").items():
        data = [overlap(x) for x in items]
        total = [times[name, size, x["trial"]] for x in items]
        require(
            len(items) == 13
            and max(abs(d["wall_us"] - t) for d, t in zip(data, total, strict=True)) < 10000,
            "profiled reads",
        )
        network.append(
            dict(
                mode=name,
                mib=size / 1024**2,
                n=len(items),
                reads=len(items[0]["read_ns"]),
                **{k: median(t[k] for t in data) for k in data[0]},
                measured_us=median(total),
            )
        )
    stages = []
    rows = records(root / "profile/kv-stage.jsonl")
    require(len(rows) == 66, "stage trace count")
    for (mode, d), g in grouped(rows, "backend", "direction").items():

        def dims(r):
            active = r["activity_ns"]
            ks = [x for x in active if x[3] == "kernel"]
            ms = [x for x in active if x[3] == "memcpy"]
            return len(ks), len(ms), sum(x[5] for x in ms), ks[0][4], ks[0][5], ks[0][6], ks[0][7]

        shape = {dims(x) for x in g}
        require(len(shape) == 1 and len(g) == 11, (mode, d, "stage variability"))
        nk, nm, b, name, grid, threads, regs = shape.pop()
        stages.append(
            dict(
                mode=mode,
                direction=d,
                n=len(g),
                kernels=nk,
                memcpys=nm,
                explicit_copy_bytes=b,
                name=name,
                blocks=grid,
                threads=threads,
                registers=regs,
                wall_us=median(x["span_ns"] / 1000 for x in g),
                gpu_kernel_us=median(overlap(x)["kernel_us"] for x in g),
            )
        )
    graph = records(root / "profileTP/graph.jsonl")
    require(len(graph) == 432 and all(len(x["activity_ns"]) == 16 for x in graph), "TP profile")
    dispatch = []
    for (mode, size), g in grouped(graph, "backend", "bytes").items():
        require({x["rank"] for x in g} == set(range(4)) and len(g) == 36, "missing rank/trial")
        shapes = Counter(tuple(a[4:]) for r in g for a in r["activity_ns"] if a[3] == "kernel")
        for (name, grid, threads, regs), n in shapes.items():
            dispatch.append(
                dict(
                    mode=mode,
                    bytes=size,
                    name=name,
                    blocks=grid,
                    threads=threads,
                    registers=regs,
                    events=n,
                )
            )
    require(sum(x["events"] for x in dispatch) == 6912, "missing kernels")
    return network, stages, dispatch


def counters(root):
    paths = [
        root / "profile/kv-ncu.jsonl",
        root / "profileTP/range.jsonl",
        root / "profileTP/grid8.jsonl",
    ]
    rows = [r for f in paths for r in records(f)]
    require(len(rows) == 13 and all(x["device"] == 0 for x in rows), "counter coverage")
    result = []
    for r in rows:
        v = r["values"]
        calls = r.get("calls", 1)
        result.append(
            dict(
                mode=r["backend"],
                bytes=r["bytes"],
                direction=r["direction"],
                calls=calls,
                grid=v["launch__grid_size"],
                threads=v["launch__block_size"],
                registers=v["launch__registers_per_thread"],
                warps_active_pct=v["sm__warps_active.avg.pct_of_peak_sustained_active"],
                read_bytes_per_call=v["pcie__read_bytes.sum"] / calls,
                write_bytes_per_call=v["pcie__write_bytes.sum"] / calls,
                **{
                    s + "_pct": v[f"smsp__warp_issue_stalled_{s}_per_warp_active.pct"]
                    for s in ("barrier", "long_scoreboard", "short_scoreboard", "wait", "membar")
                },
            )
        )
    return result


def timing(root, grid):
    out = []
    for rnd in (1, 2, 3):
        if grid:
            d = root / ("grid" if rnd == 1 else f"grid_r{rnd}")
            rows = [r for f in sorted(d.glob("rank*.jsonl")) for r in records(f)]
            for r in rows:
                if r["grid"]:
                    r["backend"] = f"push-{r['grid']}"
        else:
            d = RAW.parent.parent / "p0/raw/micro/decode" if rnd == 1 else root / f"dec_r{rnd}"
            rows = records(d / "ranks.jsonl")
        n = 31 if grid else 21
        require(
            len(rows) == n * 4 * 5 * (5 if grid else 4)
            and all(x["verified" if grid else "exact"] for x in rows),
            d,
        )
        times = {}
        for k, g in grouped(rows, "backend", "bytes", "trial").items():
            require(len(g) == 4 and set(x["rank"] for x in g) == set(range(4)), k)
            times[k] = max(x["gpu_us"] for x in g)
        for name, b in sorted({(m, size) for m, size, t in times}):
            arr = [times[name, b, j] for j in range(n)]
            ref = "push-1" if grid else "flashinfer"
            v = [times[ref, b, j] for j in range(n)]
            out.append(
                dict(
                    round=rnd,
                    mode=name,
                    bytes=b,
                    trials=n,
                    calls=rows[0]["calls"],
                    median_us=median(arr),
                    p95_us=quantile(arr, 0.95),
                    reference=ref,
                    lower_in=sum(a < other for a, other in zip(arr, v, strict=True)),
                    time_saved_pct=100 * (1 - median(arr) / median(v)),
                )
            )
    return out


def tables(root=RAW):
    network, stages, dispatch = timelines(root)
    return {
        "network-overlap": network,
        "kv-launches": stages,
        "tp-launches": dispatch,
        "counters": counters(root),
        "tp-repeats": timing(root, False),
        "tp-grid": timing(root, True),
    }
