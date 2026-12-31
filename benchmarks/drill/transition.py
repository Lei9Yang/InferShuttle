"""One continuous open-loop SSE run. Interrupt only sockets owned by the CPU fixture."""

import asyncio
import json
import time

from benchmarks.capacity import run_window, summarize
from benchmarks.capacity.report import number, request_stats

from .backend import LocalBackend
from .harness import LocalGateway

SCHEMA = "infershuttle.transition/v1"
RATE, REQUESTS = 28, 112
POLICY = dict(ttft_ms=500, tpot_ms=100, min_attainment=0.95)
PHASES = ("healthy", "cut", "isolated", "recovering", "restored")
EVENTS = ("fault", "isolated", "repair", "first_slot", "full")
OUTCOMES = dict(
    completed="ok",
    rejected="rejected",
    interrupted="interrupted",
    timed_out="timeout",
    error="error",
    not_sent="dropped",
)


async def _fault(gateway, backend, start):
    async def observe(state):
        async with asyncio.timeout(2):
            while True:
                status = await asyncio.to_thread(gateway.status)
                if status["pools"]["a"]["state"] == state:
                    return time.monotonic()
                await asyncio.sleep(0.015)

    origin = await start
    await asyncio.sleep(0.8)
    async with asyncio.timeout(1):
        while not (cut := backend.cut_streams()):
            await asyncio.sleep(0.005)
    fault, affected = cut
    isolated = await observe("open")
    await asyncio.sleep(0.7)
    backend.update(healthy=True)
    repair = time.monotonic()
    first = await observe("recovering")
    full = await observe("ready")
    marks = (fault, isolated, repair, first, full)
    return {k: (t - origin) * 1000 for k, t in zip(EVENTS, marks, strict=True)}, affected


async def _measure(gateway, a, b):
    import httpx

    ids = {}
    start = asyncio.get_running_loop().create_future()

    def identify(seq, response):
        ids[seq] = response.headers.get("x-request-id")

    headers = {"Authorization": f"Bearer {gateway.api_key}"}
    async with (
        httpx.AsyncClient(headers=headers, trust_env=False) as client,
        asyncio.TaskGroup() as tasks,
    ):
        injection = tasks.create_task(_fault(gateway, a, start))
        rows = await run_window(
            client,
            base_url=gateway.base_url,
            model="chat",
            pool="all",
            hardware="cpu",
            config_id="drill-transition-v1",
            phase="transition",
            window="continuous",
            source="simulation",
            rate=RATE,
            requests=REQUESTS,
            max_tokens=8,
            timeout_s=3,
            profile="short",
            max_inflight=16,
            on_start=start.set_result,
            on_response=identify,
        )
    marks, affected = injection.result()
    # Request IDs are only join keys in memory. Export counts and the anonymous sequence.
    for row in rows:
        rid = ids.get(row["seq"])
        row.update(
            cut=bool(rid and rid in affected),
            via_a=a.attempts[rid] if rid else 0,
            via_b=b.attempts[rid] if rid else 0,
        )
    return dict(
        schema=SCHEMA,
        source="simulation",
        policy=POLICY,
        events_ms=marks,
        rows=rows,
        cut_connections=len(affected),
        attempts={"a": a.requests, "b": b.requests},
    )


def measure():
    with LocalBackend("a", slots=2, track=True) as a, LocalBackend("b", slots=2, track=True) as b:
        for backend in (a, b):
            backend.update(chunk_delay_s=0.052)
        with LocalGateway([a, b]) as gateway:
            return asyncio.run(_measure(gateway, a, b))


def _window(rows):
    # Charge a crossing request and its tail to the original scheduled arrival only.
    first = rows[0]["planned_ms"]
    elapsed = max(len(rows) * 1000 / RATE, max(r["end_ms"] for r in rows) - first)
    stats = request_stats(rows, elapsed / 1000, POLICY)
    return dict(
        offered=len(rows),
        **{label: stats["counts"][key] for label, key in OUTCOMES.items()},
        duration_ms=elapsed,
        **{
            key: stats[key]
            for key in (
                "met",
                "unknown",
                "attainment",
                "goodput_rps",
                "http_status",
                "lag_ms_p95",
                "ttft_ms_p95",
                "tpot_ms_p95",
            )
        },
    )


def analyze(bundle):
    if (
        bundle.get("schema") != SCHEMA
        or bundle.get("source") != "simulation"
        or bundle.get("policy") != POLICY
    ):
        raise ValueError("invalid transition bundle")
    rows = bundle["rows"]
    windows = summarize(rows, **POLICY)["windows"]
    if (
        len(windows) != 1
        or len(rows) != REQUESTS
        or windows[0]["rate"] != RATE
        or windows[0]["source"] != "simulation"
        or windows[0]["phase"] != "transition"
        or windows[0]["config_id"] != "drill-transition-v1"
        or any(r.get("planned_count") != REQUESTS for r in rows)
    ):
        raise ValueError("incomplete or incompatible traffic plan")
    rows = sorted(rows, key=lambda row: row["seq"])
    marks = bundle["events_ms"]
    times = [number(marks[k], k) for k in EVENTS]
    fault, isolated, repair, first, full = times
    if not 0 < fault < isolated < repair < first < full:
        raise ValueError("invalid lifecycle order")
    for r in rows:
        if type(r.get("cut")) is not bool:
            raise ValueError("missing cut attribution")
        for key in ("via_a", "via_b"):
            number(r[key], key, integer=True)
    victims = [r for r in rows if r["cut"]]
    if not victims or len(victims) != number(
        bundle["cut_connections"], "cut_connections", integer=True
    ):
        raise ValueError("incomplete cut attribution")
    issues = []
    if any(
        sum(r["via_" + k] for r in rows) != number(bundle["attempts"][k], k, integer=True)
        for k in ("a", "b")
    ):
        issues.append("unattributed_attempts")
    if len(victims) != windows[0]["counts"]["interrupted"] or not all(
        r["outcome"] == "interrupted"
        and r["status"] == 200
        and r["ttft_ms"] is not None
        and r["sent_ms"] + r["ttft_ms"] <= fault <= r["end_ms"]
        for r in victims
    ):
        issues.append("interruption_unconfirmed")
    if any(r["via_a"] != 1 or r["via_b"] for r in victims):
        issues.append("possible_replay")
    if any(r["via_a"] for r in rows if isolated <= r["planned_ms"] < repair):
        issues.append("isolated_pool_dispatched")
    if not any(r["via_a"] and r["outcome"] == "ok" and r["planned_ms"] >= full for r in rows):
        issues.append("no_service_after_recovery")
    if (windows[0]["lag_ms_p95"] or 0) > 50 or windows[0]["counts"]["dropped"]:
        issues.append("client_overload")
    if windows[0]["unknown"]:
        issues.append("missing_stream_measurements")
    # The cut window includes the arrivals whose streams were already on the wire.
    edges = [0, victims[0]["planned_ms"], isolated, repair, full, REQUESTS * 1000 / RATE]
    stages = {}
    for index, key in enumerate(PHASES):
        part = [r for r in rows if edges[index] <= r["planned_ms"] < edges[index + 1]]
        stages[key] = _window(part) if part else None
        if not part:
            issues.append("missing_" + key)
    worst = {}
    if not issues:
        for metric in ("attainment", "goodput_rps"):
            key = min(PHASES[1:-1], key=lambda name: stages[name][metric])
            worst[metric] = {"phase": key, "value": stages[key][metric]}
    return dict(
        schema=SCHEMA + "/report",
        source="simulation",
        inference_gate="unknown",
        simulation_meets_slo=None
        if issues
        else windows[0]["attainment"] >= POLICY["min_attainment"],
        ok=not issues,
        issues=issues,
        policy=POLICY,
        rate=RATE,
        timing_ms=dict(
            fault_to_isolation=isolated - fault,
            isolation_to_first_slot=first - isolated,
            isolation_to_full=full - isolated,
            repair_to_full=full - repair,
        ),
        affected=len(victims),
        no_replay=not any(
            code in issues
            for code in ("unattributed_attempts", "interruption_unconfirmed", "possible_replay")
        ),
        total=_window(rows),
        phases=stages,
        worst=worst,
    )


def _table(report):
    print(f"CPU simulation | {report['rate']} scheduled SSE requests/s | inference gate unknown")
    print(
        f"SLO TTFT <= {POLICY['ttft_ms']} ms, TPOT <= {POLICY['tpot_ms']} ms, target {POLICY['min_attainment']:.0%}"
    )
    print("phase        offered complete reject broken timeout error unsent   SLO met  goodput/s")
    for name, row in {**report["phases"], "total": report["total"]}.items():
        if row:
            print(
                f"{name:<12}{row['offered']:>8}{row['completed']:>9}{row['rejected']:>7}"
                f"{row['interrupted']:>7}{row['timed_out']:>8}{row['error']:>6}{row['not_sent']:>7}"
                f"{row['attainment']:>10.1%}{row['goodput_rps']:>11.2f}"
            )
    print(" | ".join(f"{k}={v:.1f} ms" for k, v in report["timing_ms"].items()))
    print(f"Cut streams={report['affected']}  no replay verified={report['no_replay']}")
    print(f"Simulation meets SLO={report['simulation_meets_slo']}")
    for metric, result in report["worst"].items():
        print(f"Worst {metric} = {result['value']:.4f} in {result['phase']}")
    if report["issues"]:
        print("Incomplete measurement: " + ", ".join(report["issues"]))


def execute(args, save):
    try:
        if args.replay:
            bundle = json.loads(args.replay.read_text(encoding="utf-8"))
        else:
            bundle = measure()
            if args.out:
                save(args.out, bundle, "samples.json")
        report = analyze(bundle)
        if args.out:
            save(args.out, report)
        _table(report)
        return 0 if report["ok"] else 1
    except Exception as exc:
        # Payloads, URLs, response headers and transport errors must not reach the output.
        print(
            f"Transition unavailable ({type(exc).__name__}), check installation and sample file"
        )
        return 2
