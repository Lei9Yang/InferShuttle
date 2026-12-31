"""Report observed SLO goodput with each pool withdrawn in turn."""

import argparse
import asyncio
import json
import os
import re
import signal
import sys
from contextlib import AsyncExitStack, nullcontext
from functools import partial
from pathlib import Path

from benchmarks.capacity.gateways import (
    INSTANCE_HEADER,
    endpoints,
    gateway_fingerprint,
    gateway_layout,
)
from benchmarks.capacity.report import PREFIX_MODES

from .exercise import Control, exercise, gateway_origin
from .fleet import Fleet
from .fleet_report import FLEET_SCHEMA, analyze_fleet
from .report import DEFAULTS, SCHEMA, analyze, checked_policy, validate_pools


def _pools(raw):
    return validate_pools(raw.split(","))


def _matrix_options(parser, *, required=True):
    parser.add_argument("--rates", required=required, help="ascending rates, e.g. 8,12,16,20,24")
    parser.add_argument("--seeds", required=required, help="distinct seeds, e.g. 1,2,3")
    parser.add_argument(
        "--min-goodput-fraction",
        type=float,
        help="optional floor relative to each group's share of its offered rate",
    )


def _parser():
    parser = argparse.ArgumentParser(prog="./di resilience", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    # Like the gateway CLI, defer loading the live HTTP client until selected.
    sub.add_parser("precheck", help="compare a measured maintenance window with live gateways")
    matrix = sub.add_parser(
        "sweep",
        allow_abbrev=False,
        help="verify an explicit rate × seed plan from saved runs only",
    )
    _matrix_options(matrix, required=False)
    matrix.add_argument(
        "--plan",
        type=Path,
        help="verify against the original fleet-sweep plan.json instead of supplying --rates and --seeds",
    )
    matrix.add_argument("--scope", choices=("single", "fleet"), help="default: fleet")
    matrix.add_argument(
        "--source", choices=("inference", "simulation"), help="default: inference or plan source"
    )
    matrix.add_argument(
        "--check-rate", type=float, help="require this exact rate to pass on inference data"
    )
    matrix.add_argument(
        "--check-pool", help="with --check-rate, plan withdrawal of this pool only (default: any)"
    )
    matrix.add_argument(
        "--output", type=Path, help="write full JSON to a new file and print a brief summary"
    )
    matrix.add_argument("inputs", type=Path, nargs="+", help="one raw run JSON per rate and seed")
    read = sub.add_parser("analyze", help="read saved measurements only (no HTTP)")
    read.add_argument(
        "inputs", type=Path, nargs="+", help="one run JSON or capacity JSONL files with --pools"
    )
    demo = sub.add_parser("demo", help="run a disposable local gateway and two CPU fixtures")
    demo.add_argument("--json", action="store_true", help="show the full JSON report")
    demo.set_defaults(
        pools=["a", "b"],
        source="simulation",
        model="chat",
        hardware="cpu",
        config_id="demo-v1",
        profile="mixed",
        rate=20,
        requests=40,
        short_input=16,
        long_input=512,
        max_tokens=64,
        max_inflight=32,
        timeout_s=5,
        settle_s=10,
        seed=1,
    )
    online = sub.add_parser(
        "run", allow_abbrev=False, help="withdraw pools on one isolated, non-shared test gateway"
    )
    fleet = sub.add_parser(
        "fleet",
        allow_abbrev=False,
        help="withdraw pools across ALL users of an isolated Redis fleet",
        description="Global writes affect the whole Redis domain. Use direct test gateways only.",
    )
    batch = sub.add_parser(
        "fleet-sweep",
        allow_abbrev=False,
        help="preview a bounded fleet experiment, or run it with --execute",
        description="Loopback only. --execute affects the entire isolated Redis domain.",
    )
    batch.set_defaults(allow_remote=False)
    batch.add_argument("--execute", action="store_true", help="perform the planned withdrawals")
    batch.add_argument("--output", "--out", type=Path, required=True, help="new directory")
    _matrix_options(batch)
    for p in (fleet, batch):
        p.add_argument(
            "--base-url",
            action="append",
            required=True,
            help="repeat in gateway order, e.g. http://127.0.0.1:14000/v1",
        )
        p.add_argument(
            "--topology-id", required=True, help="public label for the ordered gateways"
        )
        p.add_argument(
            "--fleet-revision", required=True, help="current revision from admin fleet-status"
        )
        for key, default in (("key", "INFER_API_KEY"), ("admin-key", "INFER_ADMIN_KEY")):
            p.add_argument(
                "--" + key + "-env",
                action="append",
                help=f"environment name, one per gateway or a common name (default {default})",
            )
    for p in (online, fleet, batch, read, demo):
        if p is not read:
            p.add_argument(
                "--prefix-mode",
                choices=PREFIX_MODES,
                default="unique",
                help="isolate prompt prefixes per phase (default), or replay the same prompts",
            )
        if p is not demo:
            p.add_argument(
                "--pools", type=_pools, required=p is not read, help="complete list: a,b"
            )
        for field, default in DEFAULTS.items():
            p.add_argument(
                "--" + field.replace("_", "-"),
                type=int if field in ("min_requests", "min_per_workload") else float,
                help=f"default {default}, or saved policy when analyzing a run",
            )
        if p is batch:
            continue
        p.add_argument(
            "--output", type=Path, required=p in (online, fleet), help="new file, never replaced"
        )
        p.add_argument(
            "--require-slo",
            action="store_true",
            help="exit 1 unless complete live-inference evidence meets all class targets",
        )
    for p in (online, fleet, batch):
        p.add_argument(
            "--isolated-test",
            action="store_true",
            required=True,
            help="confirm exclusive authorization to drain pools and replay load here",
        )
    online.add_argument(
        "--admin-url",
        required=True,
        help="one gateway origin without /v1 or a load balancer, shared_pools=false required",
    )
    for p in (online, fleet):
        p.add_argument("--allow-remote", action="store_true", help="authorize remote HTTPS")
    online.add_argument("--key-env", default="INFER_API_KEY", help="tenant key environment name")
    for p in (online, fleet, batch):
        p.add_argument("--source", choices=("simulation", "inference"), required=True)
        for key in ("model", "hardware", "config-id"):
            p.add_argument(f"--{key}", required=True, help="public label, no secrets or URLs")
        p.add_argument("--profile", choices=("short", "long", "mixed"), default="mixed")
        if p is not batch:
            p.add_argument(
                "--rate", type=float, required=True, help="offered requests/s per phase"
            )
            p.add_argument("--seed", type=int, default=1)
        p.add_argument(
            "--requests", type=int, default=40 if p is online else 120, help="arrivals per phase"
        )
        p.add_argument("--short-input", type=int, default=16)
        p.add_argument("--long-input", type=int, default=512)
        p.add_argument("--max-tokens", type=int, default=64)
        p.add_argument("--max-inflight", type=int, default=32)
        p.add_argument("--timeout-s", type=float, default=30)
        p.add_argument("--settle-s", type=float, default=10, help="control-plane wait limit")
    return parser


def _load(args):
    if all(path.suffix == ".jsonl" for path in args.inputs):
        if not args.pools:
            raise ValueError("capacity JSONL needs --pools, including any untested pools")
        rows = []
        for path in args.inputs:
            with path.open(encoding="utf-8") as stream:
                rows.extend(json.loads(s) for s in stream if s.strip())
        return dict(schema=SCHEMA, pools=args.pools, source="import", rows=rows)
    if len(args.inputs) != 1:
        raise ValueError("analyze one run JSON or one or more capacity JSONL files")
    data = json.loads(args.inputs[0].read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (args.pools and data.get("pools") != args.pools):
        raise ValueError("bad run file or pool list mismatch")
    return data


def _credentials(key_env, admin_env="INFER_ADMIN_KEY"):
    admin = os.getenv(admin_env)
    tenant = os.getenv(key_env)
    if (
        not admin
        or not tenant
        or tenant == admin
        or not all(
            key.isascii() and key.isprintable() and " " not in key for key in (admin, tenant)
        )
    ):
        raise ValueError("set distinct INFER_ADMIN_KEY and tenant credentials in the environment")
    return admin, tenant


def _fleet_targets(args, bundle):
    count = len(args.base_url)
    if count < 2 or not re.fullmatch("[a-f0-9]{32}", args.fleet_revision):
        raise ValueError("fleet requires at least two gateways and the 32-hex fleet revision")
    layout = gateway_layout(count, args.topology_id)
    endpoints(args.base_url)
    origins = [
        gateway_origin(url.rstrip("/").removesuffix("/v1"), args.allow_remote)
        for url in args.base_url
    ]

    def names(values, default):
        values = values or [default]
        if len(values) not in (1, count):
            raise ValueError("supply one key environment name or one per gateway")
        return values * count if len(values) == 1 else values

    tenants = names(args.key_env, "INFER_API_KEY")
    admins = names(args.admin_key_env, "INFER_ADMIN_KEY")
    bundle.update(
        schema=FLEET_SCHEMA, shared_pools=True, gateways=[f"g{i}" for i in range(count)], **layout
    )
    if args.action == "fleet-sweep" and not args.execute:
        return []
    result = [
        (origin, *_credentials(key, admin))
        for origin, key, admin in zip(origins, tenants, admins, strict=True)
    ]
    if {a for _, a, _ in result} & {k for _, _, k in result}:
        raise ValueError("administrator and tenant keys must be separate across the entire fleet")
    return result


async def _discover(data, model):
    import httpx

    try:
        async with asyncio.timeout(5):
            discovery = await data.get("/v1/models")
        models = discovery.json().get("data")
        if (
            discovery.status_code != 200
            or not isinstance(models, list)
            or not any(isinstance(m, dict) and m.get("id") == model for m in models)
        ):
            raise ValueError("missing model")
        return gateway_fingerprint(discovery.headers.get(INSTANCE_HEADER))
    except (TimeoutError, httpx.HTTPError, AttributeError, ValueError):
        raise ValueError("tenant cannot discover the requested model alias") from None


class _ObservedControl(Control):
    """Capture the strategy from the status checks already made before each window."""

    async def status(self):
        state = await super().status()
        strategies = state.get("effective_strategy")
        self.strategy = strategies.get(self.model) if isinstance(strategies, dict) else None
        return state


async def _run(args, bundle, targets, *, batch=None):
    import httpx

    from benchmarks.capacity import run_window

    def client(origin, key):
        return httpx.AsyncClient(
            base_url=origin,
            headers={"Authorization": f"Bearer {key}"},
            trust_env=False,
            follow_redirects=False,
            timeout=5,
            limits=httpx.Limits(max_connections=max(2, args.max_inflight)),
        )

    async with AsyncExitStack() as stack:
        controls, gateways, instances = [], [], []
        for origin, admin_key, api_key in targets:
            admin = await stack.enter_async_context(client(origin, admin_key))
            data = await stack.enter_async_context(client(origin, api_key))
            controls.append(_ObservedControl(admin, args.pools, args.model, args.settle_s))
            gateways.append((data, origin + "/v1"))
            instances.append(await _discover(data, args.model))
        fleet = None
        if args.action in ("fleet", "fleet-sweep"):
            fleet = Fleet(
                controls,
                instances,
                args.fleet_revision,
                bundle,
            )
            routes = dict(gateways=gateways, topology_id=args.topology_id)
        else:
            routes = dict(client=gateways[0][0], base_url=gateways[0][1])

        async def measure(name, *, rate, seed):
            current = fleet.bundle if fleet else bundle
            strategy = controls[0].strategy
            if (
                strategy not in ("baseline", "load-aware", "token-aware")
                or any(c.strategy != strategy for c in controls)
                or current.setdefault("effective_strategy", strategy) != strategy
            ):
                raise ValueError("missing or inconsistent effective strategy")
            current["stages"][-1]["effective_strategy"] = strategy
            rows = await run_window(
                **routes,
                model=args.model,
                pool="all",
                hardware=args.hardware,
                config_id=args.config_id,
                source=args.source,
                phase=name,
                window=name,
                rate=rate,
                requests=args.requests,
                profile=args.profile,
                short_input=args.short_input,
                long_input=args.long_input,
                seed=seed,
                prefix_mode=args.prefix_mode,
                max_tokens=args.max_tokens,
                max_inflight=args.max_inflight,
                timeout_s=args.timeout_s,
            )
            for row in rows:
                row["effective_strategy"] = strategy
            return rows

        # asyncio.run cancels the main task on SIGINT. Route SIGTERM through
        # the same cleanup path so a normal process stop also resumes our drain.
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        previous = signal.getsignal(signal.SIGTERM)
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            if batch:
                await batch.collect(fleet, measure)
            else:
                one = partial(measure, rate=args.rate, seed=args.seed)
                if fleet:
                    await fleet.run(one)
                else:
                    await exercise(bundle, controls[0], one)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, previous)


def _write(stream, document):
    json.dump(document, stream, allow_nan=False, indent=2)
    stream.write("\n")


def _demo(args, bundle):
    from benchmarks.drill.backend import LocalBackend
    from benchmarks.drill.harness import LocalGateway

    with LocalBackend("a", slots=2) as a, LocalBackend("b", slots=1) as b:
        b.update(delay_s=0.12)
        with LocalGateway([a, b]) as gateway:
            asyncio.run(
                _run(args, bundle, [(gateway.root_url, gateway.admin_key, gateway.api_key)])
            )


def _table(report):
    print(
        f"CPU simulation | 20 requests/s | 40 arrivals per phase | prefixes: {report['prefix_mode']}"
    )
    p = report["policy"]
    print(
        f"TTFT <= {p['ttft_ms']} ms, TPOT <= {p['tpot_ms']} ms"
        f" | target >= {p['min_attainment']:.1%} in each class"
    )
    print("phase          met/total   rejected   attainment   goodput/s")
    for name, w in report["windows"].items():
        rows = [(name, w)] + [(f"  {k}", v) for k, v in sorted(w["by_workload"].items())]
        for kind, item in rows:
            met = f"{item['met']}/{item['attempts']}"
            print(
                f"{kind:<14}{met:>10}{item['counts']['rejected']:>11}"
                f"{item['attainment']:>13.1%}{item['goodput_rps']:>12.2f}"
            )
        if w["met"] != w["attempts"]:
            misses = {k: v for k, v in w["counts"].items() if k != "ok"}
            misses["slow"] = w["counts"]["ok"] - w["met"] - w["unknown"]
            misses["unmeasured"] = w["unknown"]
            print("  misses: " + ", ".join(f"{k}={v}" for k, v in misses.items() if v))
    if (worst := report["n_minus_one"]) is not None:
        ratio = worst["retained_fraction"]
        retained = "no positive baseline" if ratio is None else f"{ratio:.1%} of healthy"
        print(
            f"Worst observed goodput: {worst['goodput_rps']:.2f}/s"
            f" without {worst['goodput_without']} ({retained})"
        )
    else:
        print("Unknown: " + ", ".join(report["issues"]))
    print("Inference gate: unknown (simulated responses)")


def _sweep_table(report):
    source = report["source"]
    bound = report["min_goodput_fraction"]
    extra = "" if bound is None else f" | goodput floor {bound:.1%} of offered share"
    print(f"{source} | {report['gateway_scope']} | {report['status']}{extra}")
    check = report.get("maintenance_check")
    if check and check.get("pool") is not None:
        print("All withdrawals | each rate includes healthy and every pool withdrawal")
    print("rate/s  result    met/planned   worst goodput/s   worst attainment   failed phases")
    for level in report["levels"]:
        worst = level["worst"]
        throughput = attainment = "-"
        if worst:
            throughput = f"{worst['goodput_rps']:.2f} (-{worst['goodput_without']})"
            attainment = f"{worst['attainment']:.2%} (-{worst['attainment_without']})"
        count = f"{level['met']}/{level['planned'] or '?'}"
        print(
            f"{level['rate']:>6g}  {level['status']:<8}  {count:>10}   "
            f"{throughput:>16}   {attainment:>16}   {', '.join(level['failed_phases']) or '-'}"
        )
        for trial in level["trials"]:
            if trial["issues"]:
                print(f"  seed {trial['seed']}: {', '.join(trial['issues'])}")
    for issue in report["issues"]:
        print(f"  input {issue['file_index'] + 1}: {issue['reason']}")
    label = "verified" if source == "inference" else "simulated"
    rate = report[f"highest_{label}_rate"]
    value = f"{rate:g}/s" if rate is not None else "none"
    print(f"Highest {label} rate in consecutive tested levels: {value} (no extrapolation)")
    for pool, result in report["by_pool"].items():
        rate = result[f"highest_{label}_rate"]
        ceiling = f"{rate:g}/s" if rate is not None else "none"
        print(f"  maintenance of {pool}: {ceiling} (healthy and without-{pool})")
    if check:
        if "reason" in check:
            print(f"Maintenance check: unknown ({check['reason']})")
        else:
            target = check["pool"] or "any one pool"
            if check["pool"] is not None:
                from .sweep import maintenance_check

                rate = check["rate"]
                overall = maintenance_check(report, rate)
                blocked = ", ".join(overall["blocked_pools"]) or "none"
                print(
                    f"Any one pool at {rate:g}/s offered | {overall['status']} | blocked pools {blocked}"
                )
                policy = report["conditions"]["policy"]
                floor = "no goodput floor" if bound is None else f"goodput floor {bound:.1%}"
                print(
                    f"Selected pool {target} | each group >= {policy['min_attainment']:.1%}"
                    f" | {floor} | lower tested rates also required"
                )
                trials = next(
                    level["trials"] for level in report["levels"] if level["rate"] == rate
                )
                for name in ("healthy", f"without-{target}"):
                    stages = [trial["phases"][name] for trial in trials]
                    met = sum(s["met"] for s in stages)
                    attempted = sum(s["planned"] for s in stages)
                    rejected = sum(s["counts"]["rejected"] for s in stages)
                    minimum = min(s["goodput_rps"] for s in stages)
                    print(
                        f"  {name} | met {met}/{attempted} | rejected {rejected}"
                        f" | worst trial goodput {minimum:.2f}/s"
                    )
                if check["status"] == "block":
                    plan = report["by_pool"][target]
                    first = plan["first_failures"][0]
                    print(
                        f"  first stop {plan['first_stop']:g}/s | seed {first['seed']}"
                        f" | {first['phase']} | {first['failed'][0]}"
                    )
            print(f"Maintenance of {target} at {check['rate']:g}/s: {check['status']}")


def _execute(args):
    from benchmarks.capacity.report import number

    if args.action in ("sweep", "fleet-sweep"):
        if args.rates is not None:
            args.rates = [float(s) for s in args.rates.split(",")]
        if args.seeds is not None:
            args.seeds = [int(s) for s in args.seeds.split(",")]
    if args.action == "sweep":
        from .sweep import maintenance_check, sweep

        if args.check_pool is not None and args.check_rate is None:
            raise ValueError("--check-pool requires --check-rate")

        report = sweep(
            args.inputs,
            plan=args.plan,
            rates=args.rates,
            seeds=args.seeds,
            scope=args.scope,
            source=args.source,
            min_goodput_fraction=args.min_goodput_fraction,
        )
        if args.check_rate is not None:
            report["maintenance_check"] = maintenance_check(
                report, args.check_rate, args.check_pool
            )
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                _write(stream, report)
            _sweep_table(report)
        else:
            _write(sys.stdout, report)
        if args.check_rate is not None:
            return int(report["maintenance_check"]["status"] != "pass")
        return 0 if report["matrix_complete"] and report["contiguous_passed_rates"] else 1

    policy = {name: getattr(args, name) for name in DEFAULTS if getattr(args, name) is not None}
    if args.action == "analyze":
        bundle = _load(args)
        bundle["policy"] = {**bundle.get("policy", {}), **policy}
        report = (
            analyze_fleet(bundle) if bundle.get("schema") == FLEET_SCHEMA else analyze(bundle)
        )
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                _write(stream, report)
    else:
        if args.action == "run":
            origin = gateway_origin(args.admin_url, args.allow_remote)
            targets = [(origin, *_credentials(args.key_env))]
        number(args.settle_s, "settle_s", 0.01, 600)
        policy = checked_policy(policy)
        bundle = dict(
            schema=SCHEMA,
            pools=args.pools,
            source=args.source,
            policy=policy,
            rows=[],
            stages=[],
        )
        if args.action in ("fleet", "fleet-sweep"):
            targets = _fleet_targets(args, bundle)
        if args.action == "fleet-sweep":
            from .batch import FleetSweep

            batch = FleetSweep(args, bundle)
            if not args.execute:
                _write(sys.stdout, batch.plan)
                return 0
            batch.start()
            try:
                asyncio.run(_run(args, bundle, targets, batch=batch))
            finally:
                report = batch.summarize()
            _sweep_table(report)
            return 0 if report["matrix_complete"] and report["contiguous_passed_rates"] else 1
        with args.output.open("x", encoding="utf-8") if args.output else nullcontext() as stream:
            try:
                if args.action == "demo":
                    _demo(args, bundle)
                else:
                    asyncio.run(_run(args, bundle, targets))
            finally:
                if stream:
                    _write(stream, bundle)
        report = (
            analyze_fleet(bundle) if bundle.get("schema") == FLEET_SCHEMA else analyze(bundle)
        )
    if args.action == "demo" and not args.json:
        _table(report)
    else:
        _write(sys.stdout, report)
    complete = report["status"] == "measured"
    if args.require_slo:
        complete = report["inference_gate"] == "pass"
    return 0 if complete else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "precheck":
        try:
            from .precheck import main as precheck
        except ImportError:
            print("precheck requires the platform environment", file=sys.stderr)
            return 2
        return precheck(argv[1:])
    args = _parser().parse_args(argv)
    try:
        return _execute(args)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Exercise interrupted. Verify pool status before retrying.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"resilience: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, AttributeError, OverflowError):
        print("resilience: invalid measurement format", file=sys.stderr)
        return 2
