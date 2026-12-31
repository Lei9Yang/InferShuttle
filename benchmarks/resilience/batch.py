"""Bounded fleet sampling. Use one fenced controller for the entire matrix."""

import json
import math
import time
from collections import Counter
from functools import partial
from types import SimpleNamespace

from benchmarks.capacity.gateways import gateway_layout
from benchmarks.capacity.probe import workload_order
from benchmarks.capacity.report import PREFIX_MODES, label, number

from .fleet_report import analyze_fleet, identifier, tag
from .report import checked_policy, phase, validate_pools
from .sweep import _plan, sweep

MAX_TRIALS = 100
MAX_PHASES = 500
MAX_ATTEMPTS = 100_000


def _preview(args, bundle, *, initial_revision_id=None):
    _plan(args.rates, args.seeds, "fleet", args.source, args.min_goodput_fraction)
    trials = len(args.rates) * len(args.seeds)
    phases = trials * (len(args.pools) + 1)
    number(trials, "trials", 1, MAX_TRIALS, integer=True)
    number(phases, "total phases", 1, MAX_PHASES, integer=True)
    number(args.requests, "requests", bundle["policy"]["min_requests"], integer=True)
    number(phases * args.requests, "total attempts", 1, MAX_ATTEMPTS, integer=True)
    number(args.max_inflight, "max_inflight", 1, 1024, integer=True)
    number(args.timeout_s, "timeout_s", 0.001, 600)
    number(args.max_tokens, "max_tokens", 2, 4096, integer=True)
    number(args.short_input, "short_input", 0, 65_536, integer=True)
    number(args.long_input, "long_input", 0, 65_536, integer=True)
    if args.profile == "mixed" and args.short_input >= args.long_input:
        raise ValueError("mixed load requires short_input < long_input")
    for field in ("model", "hardware", "config_id"):
        label(getattr(args, field), field)

    # A large global count can still starve one gateway's long-request class.
    entries = bundle["gateways"]
    coverage = {}
    for seed in args.seeds:
        order = workload_order(args.profile, args.requests, seed)
        coverage[str(seed)] = {}
        for i, entry in enumerate(entries):
            counts = Counter(order[i :: len(entries)])
            if any(counts[k] < bundle["policy"]["min_per_workload"] for k in set(order)):
                raise ValueError(f"seed {seed}: insufficient class coverage on {entry}")
            coverage[str(seed)][entry] = dict(counts)
    return dict(
        schema="infershuttle.resilience.fleet-sweep/v1",
        source=args.source,
        topology_id=args.topology_id,
        gateways=entries,
        initial_revision_id=initial_revision_id or tag(args.fleet_revision),
        pools=args.pools,
        model=args.model,
        hardware=args.hardware,
        config_id=args.config_id,
        rates=args.rates,
        seeds=args.seeds,
        requests_per_phase=args.requests,
        phase_order=[phase(p) for p in (None, *args.pools)],
        total_trials=trials,
        total_phases=phases,
        total_attempts=phases * args.requests,
        planned_arrival_seconds=sum(args.requests / rate for rate in args.rates)
        * len(args.seeds)
        * (len(args.pools) + 1),
        profile=args.profile,
        prefix_mode=args.prefix_mode,
        short_input=args.short_input,
        long_input=args.long_input,
        max_tokens=args.max_tokens,
        max_inflight=args.max_inflight,
        timeout_s=args.timeout_s,
        settle_s=args.settle_s,
        policy=bundle["policy"],
        min_goodput_fraction=args.min_goodput_fraction,
        per_phase_by_seed=coverage,
    )


def validate_plan(plan):
    """Rebuild a saved preview with the collector's limits and coverage rules, offline."""
    args = SimpleNamespace(**plan, requests=plan["requests_per_phase"])
    count = len(args.gateways)
    gateway_layout(count, args.topology_id)
    validate_pools(args.pools)
    number(args.settle_s, "settle_s", 0.01, 600)
    number(args.planned_arrival_seconds, "planned_arrival_seconds")
    if (
        count < 2
        or args.gateways != [f"g{i}" for i in range(count)]
        or not identifier(args.initial_revision_id)
        or not isinstance(args.rates, list)
        or not isinstance(args.seeds, list)
        or args.prefix_mode not in PREFIX_MODES
    ):
        raise ValueError("invalid fleet-sweep plan")
    bundle = dict(gateways=args.gateways, policy=checked_policy(args.policy))
    expected = _preview(args, bundle, initial_revision_id=args.initial_revision_id)
    # Python versions can differ by a rounding unit when summing durations.
    if math.isclose(
        args.planned_arrival_seconds, expected["planned_arrival_seconds"], rel_tol=1e-12
    ):
        expected["planned_arrival_seconds"] = args.planned_arrival_seconds
    if json.dumps(plan, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError("inconsistent fleet-sweep plan")


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


class FleetSweep:
    def __init__(self, args, bundle):
        self.plan = _preview(args, bundle)
        self.output = args.output
        if self.output.exists() or self.output.is_symlink():
            raise ValueError("fleet-sweep requires a new output directory")
        self.paths = []

    def start(self):
        self.output.mkdir(mode=0o700)
        (self.output / "runs").mkdir()
        (self.output / "reports").mkdir()
        _save(self.output / "plan.json", self.plan)

    async def collect(self, fleet, measure):
        # Only the evidence container changes. Never adopt a fresh fleet
        # revision, process fingerprint or manifest between scheduled runs.
        template = fleet.bundle
        for rate in self.plan["rates"]:
            for seed in self.plan["seeds"]:
                fleet.bundle = dict(
                    template, rows=[], stages=[], started_utc_ms=time.time_ns() // 1_000_000
                )
                try:
                    await fleet.run(partial(measure, rate=rate, seed=seed))
                except BaseException:
                    # Fleet.run has attempted fenced cleanup in its finally block.
                    # An aborted round must never enter the set of complete runs.
                    _save(self.output / "partial.json", fleet.bundle)
                    raise
                fleet.bundle["finished_utc_ms"] = time.time_ns() // 1_000_000
                name = f"{len(self.paths) + 1:03}.json"
                raw = self.output / "runs" / name
                _save(raw, fleet.bundle)
                self.paths.append(raw)
                report = analyze_fleet(fleet.bundle)
                _save(self.output / "reports" / name, report)
                if report["status"] != "measured":
                    return

    def summarize(self):
        report = sweep(self.paths, plan=self.output / "plan.json")
        _save(self.output / "summary.json", report)
        return report
