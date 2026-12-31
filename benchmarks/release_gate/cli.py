"""Evaluate paired service reports offline. This command never deploys a candidate."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .gate import EXIT, REFERENCE, Policy, evaluate


def display(report):
    print(f"release-gate {report['status'].upper()} (offline, scope={report['suite']})")
    for name, study in report["studies"].items():
        print(f"{name}  {study['control']} -> {study['candidate']}  {study['context']}")
    for row in report["cases"]:
        print(f"  [{row['status']}] {row['suite']} {row['case']}")
        metrics = row["metrics"]
        n = metrics.get("rounds", metrics.get("pairs"))
        if "control_slo" in metrics:
            print(
                f"    SLO hits  {metrics['control_slo']} -> {metrics['candidate_slo']}"
                f"  ({metrics['requests_per_arm']} requests per arm)"
            )
        if "native_computed" in metrics:
            print(
                f"    recomputed tokens  {metrics['native_computed']:g} ->"
                f" {metrics['agent_computed']:g}  ({n} task pairs)"
            )
        for key, value in metrics.items():
            if isinstance(value, dict):
                print(
                    f"    {key}  {value['control']:.3f} -> {value['candidate']:.3f}"
                    f"  {value['change_pct']:+.2f}%  wins {value['wins']}/{n}"
                )
        for block in row["blockers"]:
            print(f"    block: {block}")
        for issue in row["missing"]:
            print(f"    inconclusive: {issue}")
    for issue in report["missing"]:
        print(f"  inconclusive: {issue}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "preflight":
        from .preflight import main as preflight

        return preflight(argv[1:])
    parser = argparse.ArgumentParser(
        prog="./di release-gate",
        description=__doc__,
        epilog="Exit 0 pass, 1 block, 2 inconclusive or usage error. "
        "For release-specific capacity and N-1 evidence use ./di release-gate preflight --help.",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=REFERENCE,
        help="TOML evidence plan (default: bundled historical results)",
    )
    parser.add_argument("--suite", choices=("all", "pd", "agent"), default="all")
    parser.add_argument("--json", action="store_true", help="emit the machine-readable report")
    names = asdict(Policy())
    descriptions = {
        "min_rounds": "minimum paired PD rounds per workload",
        "min_pairs": "minimum matched Agent tasks per workload",
        "max_regression_pct": "relative loss allowed for PD metrics and Agent resume TTFT",
        "max_task_regression_pct": "relative loss allowed for full Agent task latency",
        "ttft_budget_ms": "absolute ceiling for median PD round TTFT P95 (ms)",
        "tpot_budget_ms": "absolute ceiling for median PD round TPOT P95 (ms)",
    }
    for name, default in names.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=type(default),
            default=default,
            help=f"{descriptions[name]} (default: {default:g})",
        )
    args = parser.parse_args(argv)
    try:
        policy = Policy(**{name: getattr(args, name) for name in names})
    except ValueError as exc:
        parser.error(str(exc))
    report = evaluate(args.plan, args.suite, policy)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)
    return EXIT[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
