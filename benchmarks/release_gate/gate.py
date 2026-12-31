"""Check a predeclared set of paired trials without pooling workloads or backends."""

import csv
import hashlib
import io
import json
import math
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median

REFERENCE = Path(__file__).with_name("reference.toml")
EXIT = {"pass": 0, "block": 1, "inconclusive": 2}
INPUT_ERRORS = (KeyError, TypeError, ValueError, OSError, csv.Error, OverflowError)


@dataclass(frozen=True)
class Policy:
    min_rounds: int = 4
    min_pairs: int = 12
    max_regression_pct: float = 5.0
    max_task_regression_pct: float = 1.0
    ttft_budget_ms: float = 500.0
    tpot_budget_ms: float = 15.0

    def __post_init__(self):
        for k, v in asdict(self).items():
            require(type(v) in (int, float), f"{k} must be numeric")
            if k.startswith("min_"):
                require(count(v) > 0, f"{k} must be positive")
            elif k.endswith("_pct"):
                require(0 <= number(v) < 100, f"{k} must be in [0, 100)")
            else:
                require(number(v) > 0, f"{k} must be positive")


@dataclass
class Check:
    suite: str
    case: str
    metrics: dict = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def result(self):
        status = "block" if self.blockers else "inconclusive" if self.missing else "pass"
        return dict(status=status, **asdict(self))


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def number(value):
    require(type(value) in (str, int, float), "expected number")
    x = float(value)
    require(math.isfinite(x), "non-finite metric")
    return x


def count(value):
    require(type(value) is int or (type(value) is str and value.isdecimal()), "invalid count")
    require(int(value) >= 0, "negative count")
    return int(value)


def match(actual, expected, name):
    require(math.isclose(number(actual), expected, abs_tol=2e-5), f"inconsistent {name}")


def unique(rows, **fields):
    matches = [r for r in rows if all(r[k] == v for k, v in fields.items())]
    require(len(matches) == 1, f"expected one record for {fields}, found {len(matches)}")
    return matches[0]


def read_tables(root, config, suite):
    common = {"directory", "control_context", "candidate_context", "cases", "sha256"}
    directory = root / config["directory"]
    if suite == "pd":
        fields = {"control", "candidate", "rounds", "requests_per_round"}
        files = ("pool-service-rounds.csv", "pool-paired-rounds.csv")
    else:
        fields = {"profile", "gateway", "extra_probe", "gpu_tokens_per_rank", "pairs"}
        profile = config["profile"]
        require(profile not in ("", ".", "..") and Path(profile).name == profile, "bad profile")
        files = ("overview.csv", f"{profile}/summary.csv", f"{profile}/totals.json")
    require(set(config) == common | fields, f"unexpected or missing fields for {suite}")
    require(set(config["sha256"]) == set(files), f"unexpected or missing files for {suite}")
    tables = {}
    for name in files:
        data = (directory / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == config["sha256"][name], f"changed {name}")
        if name.endswith(".json"):
            tables["totals"] = json.loads(data)
            continue
        reader = csv.DictReader(io.StringIO(data.decode("utf-8")), strict=True)
        columns = reader.fieldnames
        require(columns and len(columns) == len(set(columns)), f"invalid {name} header")
        rows = list(reader)
        require(
            rows and all(None not in r and None not in r.values() for r in rows),
            f"empty or ragged {name}",
        )
        tables[Path(name).stem] = rows
    return tables


def pd_case(config, tables, case, policy, check):
    control, candidate = config["control"], config["candidate"]
    require(set(case) == {"input_tokens", "max_output", "rate"}, "unexpected PD workload fields")
    require(type(config["rounds"]) is list, "expected round IDs")
    rounds = [count(r) for r in config["rounds"]]
    require(rounds and len(set(rounds)) == len(rounds), "missing or duplicate planned rounds")
    n = count(config["requests_per_round"])
    tokens, output = count(case["input_tokens"]), count(case["max_output"])
    rate = number(case["rate"])
    require(min(tokens, output, rate, n) > 0, "invalid PD workload")
    check.case = f"{tokens}/{output} @ {rate} rps"

    def select(table, paired=False):
        return [
            r
            for r in tables[table]
            if count(r["input_tokens"]) == tokens
            and number(r["rate"]) == rate
            and (not paired or (r["arm"], r["control"]) == (candidate, control))
        ]

    service = [r for r in select("pool-service-rounds") if r["arm"] in (control, candidate)]
    pairs = select("pool-paired-rounds", paired=True)
    require(
        len(pairs) == len(rounds) and {count(r["round"]) for r in pairs} == set(rounds),
        "unmatched paired rounds",
    )
    require(
        len(service) == len(rounds) * 2 and {count(r["round"]) for r in service} == set(rounds),
        "unmatched service rounds",
    )
    names = ("ttft_p95_ms", "tpot_p95_ms", "goodput")
    values = {key: [] for key in names}
    for rnd in rounds:
        pair = unique(pairs, round=str(rnd))
        rows = [unique(service, round=str(rnd), arm=arm) for arm in (control, candidate)]
        before, after = rows
        for row in rows:
            require(
                count(row["max_output"]) == output and count(row["n"]) == n,
                f"round {rnd}: workload changed",
            )
        require(count(before["failed"]) == 0, f"round {rnd}: failed control requests")
        if (
            count(after["failed"])
            or count(pair["length_mismatch"])
            or count(pair["hash_mismatch"])
        ):
            check.blockers.append(f"round {rnd}: failed requests or mismatched outputs")
            return
        require(count(pair["pairs"]) == n, f"round {rnd}: incomplete response pairs")
        require(
            0
            < count(before["generated_tokens"])
            == count(after["generated_tokens"])
            <= n * output,
            f"round {rnd}: token counts differ",
        )
        for row in rows:
            seconds, slo = number(row["seconds"]), count(row["slo"])
            require(seconds > 0 and slo <= n, "invalid time or SLO count")
            match(row["goodput"], slo / seconds, "goodput")
        for key in names:
            a, b = number(before[key]), number(after[key])
            require(a > 0 and (b > 0 or (key == "goodput" and b == 0)), f"undefined {key} ratio")
            pct = number(100 * (b / a - 1))
            match(pair[key + "_pct"], pct, key + " change")
            values[key].append((a, b, pct))

    check.metrics.update(
        rounds=len(rounds),
        requests_per_arm=len(rounds) * n,
        control_slo=sum(count(r["slo"]) for r in service if r["arm"] == control),
        candidate_slo=sum(count(r["slo"]) for r in service if r["arm"] == candidate),
    )
    for key, entries in values.items():
        left, right, changes = zip(*entries, strict=True)
        shift = number(median(changes))
        smaller = key != "goodput"
        check.metrics[key] = dict(
            control=number(median(left)),
            candidate=number(median(right)),
            change_pct=shift,
            range_pct=[min(changes), max(changes)],
            wins=sum(x < 0 if smaller else x > 0 for x in changes),
        )
    if len(rounds) < policy.min_rounds:
        check.missing.append(f"need {policy.min_rounds} independent PD rounds")
        return
    for key in names:
        shift = check.metrics[key]["change_pct"]
        loss = -shift if key == "goodput" else shift
        if loss > policy.max_regression_pct:
            check.blockers.append(f"{key} regression exceeds {policy.max_regression_pct:g}%")
    for key, budget in (
        ("ttft_p95_ms", policy.ttft_budget_ms),
        ("tpot_p95_ms", policy.tpot_budget_ms),
    ):
        if check.metrics[key]["candidate"] > budget:
            check.blockers.append(f"median {key} exceeds {budget:g} ms")


def agent_case(config, tables, case, policy, check):
    require(type(case) is str and case, "expected Agent workload name")
    check.case = case
    row = unique(tables["overview"], profile=config["profile"], case=case)
    for key in ("gateway", "extra_probe"):
        require(type(config[key]) is bool and row[key] == str(config[key]), f"{key} changed")
    require(
        count(row["gpu_tokens_per_rank"]) == count(config["gpu_tokens_per_rank"]) > 0,
        "GPU KV budget changed",
    )
    size = count(config["pairs"])
    require(size > 0, "invalid planned pairs")
    arms = {arm: unique(tables["summary"], case=case, arm=arm) for arm in ("native", "agent")}
    require(all(count(r["attempts"]) == size for r in arms.values()), "incomplete attempts")
    if count(arms["agent"]["n"]) < size:
        check.blockers.append("failed Agent tasks")
        return
    for arm, stats in arms.items():
        require(count(stats["n"]) == size == count(row["pairs"]), "incomplete task pairs")
        for field_name, suffix in (
            ("mean_ms", "_ms"),
            ("task_ms", "_task_ms"),
            ("computed", "_computed"),
        ):
            match(stats[field_name], number(row[arm + suffix]), arm + suffix)
        require(number(stats["task_ms"]) >= number(stats["mean_ms"]) > 0, "invalid task timing")
        require(number(stats["computed"]) >= 0, "invalid computed tokens")
        require(count(stats["cross"]) == count(row[arm + "_cross"]) <= size, "placement mismatch")
        if arm == "agent":
            verified = count(stats["verified_lease"])
            aligned = count(stats["aligned_lease"])
            hints = count(stats["lease_hints"])
            require(
                verified == count(row["agent_strict"])
                and aligned == count(row["agent_aligned"])
                and verified <= aligned <= hints <= count(stats["cross"]),
                "lease mismatch",
            )
            if hints != verified:
                check.blockers.append("lease hints lack strict delivery verification")
    check.metrics.update(
        pairs=size,
        native_computed=number(row["native_computed"]),
        agent_computed=number(row["agent_computed"]),
    )
    if size < policy.min_pairs:
        check.missing.append(f"need {policy.min_pairs} matched tasks")
        return
    for key, suffix, limit in (
        ("ttft", "_ms", policy.max_regression_pct),
        ("task", "_task_ms", policy.max_task_regression_pct),
    ):
        a, b = number(row["native" + suffix]), number(row["agent" + suffix])
        require(min(a, b) > 0, "invalid mean timing")
        lo, hi = number(row[key + "_low_ms"]), number(row[key + "_high_ms"])
        wins = count(row[key + "_wins"])
        require(
            lo <= number(row[key + "_saved_ms"]) <= hi and wins <= size,
            "invalid paired interval or wins",
        )
        match(row[key + "_saved_ms"], a - b, key + " savings")
        pct = number(100 * (b / a - 1))
        match(row[key + "_saved_pct"], -pct, key + " change")
        check.metrics[key + "_ms"] = dict(
            control=a, candidate=b, change_pct=pct, wins=wins, saved_interval_ms=[lo, hi]
        )
        # Published 95% intervals use control - candidate, in milliseconds.
        floor = -a * limit / 100
        if hi < floor:
            check.blockers.append(f"{key} regression exceeds {limit:g}%")
        elif lo < floor:
            check.missing.append(f"{key} interval crosses {limit:g}% regression limit")


def check_agent_profile(tables, missing):
    """Whole-profile safety evidence must remain visible even when a subset wins."""
    totals = tables["totals"]
    for key, field_name in (
        ("episodes", "attempts"),
        ("ok", "n"),
        ("supplement", "lease_hints"),
        ("verified_supplement", "verified_lease"),
    ):
        require(
            count(totals[key]) == sum(count(r[field_name]) for r in tables["summary"]),
            f"agent replay totals differ: {key}",
        )
    require(0 < count(totals["ok"]) <= count(totals["episodes"]), "invalid replay success count")
    if totals["ok"] != totals["episodes"]:
        missing.append("agent: profile includes failed tasks")
    if totals["transport_reconciled"] is not True:
        missing.append("agent: profile-wide transport not reconciled; check all scenarios")
    final = totals["final"]
    require(
        final["leases"] == [0, 0]
        and all(count(final[k]) == 0 for k in ("pending", "revoking", "sessions")),
        "replay did not drain sessions and leases",
    )


def verdict(results, missing=()):
    states = {r["status"] for r in results}
    if "block" in states:
        return "block"
    return "pass" if states == {"pass"} and not missing else "inconclusive"


def evaluate(plan=REFERENCE, suite="all", policy=Policy(), *, release=None):
    results, studies, missing = [], {}, []
    try:
        config = tomllib.loads(plan.read_text(encoding="utf-8"))
        require(
            type(config["schema"]) is int
            and config["schema"] == 1
            and set(config) <= {"schema", "pd", "agent", "release"},
            "unknown plan schema",
        )
        if release is not None:
            require(
                config.get("release") == release, "operator plan is not bound to this release"
            )
            historical = tomllib.loads(REFERENCE.read_text(encoding="utf-8"))
    except INPUT_ERRORS as exc:
        config = {}
        missing.append(f"plan: {exc}")
    for name, compare in (("pd", pd_case), ("agent", agent_case)):
        if not config or suite not in ("all", name):
            continue
        try:
            spec = config[name]
            context = spec["control_context"]
            require(
                type(context) is str and context.strip() and context == spec["candidate_context"],
                "control/candidate context missing or changed",
            )
            cases = spec["cases"]
            require(type(cases) is list and cases, "no workloads specified")
            tables = read_tables(plan.parent, spec, name)
            if release is not None:
                old = {v for k, v in historical[name]["sha256"].items() if k.endswith(".csv")}
                require(
                    old.isdisjoint(spec["sha256"].values()),
                    "bundled historical results cannot qualify a new release",
                )
            evidence = dict(context=context, sha256=spec["sha256"])
            if name == "pd":
                a, b = spec["control"], spec["candidate"]
                require(
                    type(a) is str and type(b) is str and a and b and a != b,
                    "distinct PD arms required",
                )
                evidence.update(control=a, candidate=b)
            else:
                evidence.update(control="native", candidate="agent", profile=spec["profile"])
                check_agent_profile(tables, missing)
            studies[name] = evidence
        except INPUT_ERRORS as exc:
            missing.append(f"{name}: {exc}")
            continue
        seen = set()
        for index, case in enumerate(cases, 1):
            check = Check(name, f"#{index}")
            try:
                compare(spec, tables, case, policy, check)
                require(check.case not in seen, "duplicate workload")
                seen.add(check.case)
            except INPUT_ERRORS as exc:
                check.missing.append(str(exc))
            results.append(check.result())
    return dict(
        schema=1,
        suite=suite,
        status=verdict(results, missing),
        policy=asdict(policy),
        studies=studies,
        cases=results,
        missing=missing,
    )
