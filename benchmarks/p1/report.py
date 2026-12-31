"""Build or verify the P1 offline package using unmodified raw measurement files."""

import argparse
import csv
import hashlib
import html
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_right
from pathlib import Path
from statistics import median

from . import (
    accuracy,
    charts,
    control_results,
    crossover,
    plan,
    profiles,
    recheck,
    serving,
    streaming,
)
from .stats import RAW, ROOT, blocks, grouped, max_gap_ms, read, require

STUDIES = ("joint", "boundary", "controls", "confirm", "recheck", "crossover")


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def series(raw, tables):
    result = {task: [] for task in STUDIES}
    for task in STUDIES:
        lookup = {}
        for r in tables.get(task + "-runs", []):
            gateway = task in ("joint", "confirm", "recheck", "crossover")
            if gateway:
                if task == "crossover":
                    folders = [
                        (raw if i == 0 else raw / "crossover")
                        / "gateway"
                        / r[f"source{i}"]
                        / r["strategy"]
                        for i in range(3)
                    ]
                else:
                    base = raw / "recheck" if task == "recheck" else raw
                    folders = [base / "gateway" / r["run"] / r["strategy"]]
                fields = ("case", "strategy", "pair")
                case = (r["case"], r["rate"])
            else:
                base = raw / "controls" if task == "controls" else raw
                folders = [base / "services/decode" / r["run"]]
                fields = ("level", "arm")
                case = (r["profile"], r["rate"])
            rows = []
            for folder in folders:
                if folder not in lookup:
                    lookup[folder] = {
                        (
                            (
                                h["profile"]
                                if not gateway or h["rate"]
                                else "C" + str(h["clients"])
                            ),
                            h["rate"],
                        ): batch
                        for h, batch in blocks(folder)
                    }
                rows.extend(lookup[folder][case])
            require(len(rows) == r["n"], "dashboard request count")
            vals = [v for x in rows if x["ok"] for v in (x["ttft_ms"], x["tpot_ms"])]
            gaps = [max_gap_ms(x) for x in rows if x["ok"]]
            require(len(vals) == len(gaps) * 2 == r["ok"] * 2, "dashboard event count")
            require(
                sum(
                    t <= 500 and p <= 15 and g <= 100
                    for t, p, g in zip(vals[::2], vals[1::2], gaps, strict=True)
                )
                == r["slo_gap100"],
                "SSE pause audit",
            )

            def pass_count(ttft, tpot, vals=vals):
                return sum(
                    t <= ttft and p <= tpot for t, p in zip(vals[::2], vals[1::2], strict=True)
                )

            require(
                pass_count(500, 15) == r["slo"]
                and pass_count(250, 10) / r["seconds"] == r["goodput_strict"]
                and pass_count(1000, 25) / r["seconds"] == r["goodput_loose"],
                "SLO audit",
            )
            result[task].append(
                {
                    "case": case[0],
                    "limits": vals,
                    "gaps": gaps,
                    **{
                        k: r[k]
                        for k in (
                            *fields,
                            "round",
                            "n",
                            "ok",
                            "seconds",
                            "rate",
                            "routed_pd",
                            "generated_tokens",
                            "short_outputs",
                            "out_tok_s",
                            "ttft_p50_ms",
                            "ttft_p95_ms",
                            "tpot_p95_ms",
                            "ttft_p99_ms",
                            "gap_p95_ms",
                            "max_gap_p95_ms",
                            "e2e_p95_ms",
                        )
                    },
                }
            )
    return result


def pause_curves(rows):
    """Conditional checks applied to every request, including failures in N."""
    out = []
    for (arm, shape, level, rate), group in grouped(rows, "arm", "case", "level", "rate").items():
        ordered = sorted(group, key=lambda x: x["round"])
        require([x["round"] for x in ordered] == [1, 2, 3], "incomplete pause group")
        eligible = [
            sorted(
                g
                for t, p, g in zip(r["limits"][::2], r["limits"][1::2], r["gaps"], strict=True)
                if t <= 500 and p <= 15
            )
            for r in ordered
        ]
        for limit in [*range(0, 251, 5), 300, 500, 1000, None]:
            vals = [
                100 * (len(ts) if limit is None else bisect_right(ts, limit)) / r["n"]
                for ts, r in zip(eligible, ordered, strict=True)
            ]
            out.append(
                dict(
                    arm=arm,
                    profile=shape,
                    level=level,
                    rate=rate,
                    max_pause_ms=limit,
                    round1_pct=vals[0],
                    round2_pct=vals[1],
                    round3_pct=vals[2],
                    median_pct=median(vals),
                )
            )
    return out


def dashboard(db, plots):
    template = Path(__file__).with_name("explore.html").read_text(encoding="utf8")
    figures = []
    for key, svg in plots.items():
        title = ET.fromstring(svg).findtext("{http://www.w3.org/2000/svg}title")
        figures.append(
            f'<details><summary>{key[:2]}　{html.escape(title)}</summary><div class="art">{svg}</div></details>'
        )
    payload = json.dumps(db, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    require("<" not in payload, "unsafe dashboard data")
    return template.replace("@@DATA@@", payload).replace("@@FIGURES@@", "\n".join(figures))


def source_digests():
    root = RAW.parents[2]
    first = root / "docs/p0/raw/micro/decode/ranks.jsonl"
    files = sorted(
        x for x in (root / "benchmarks/p1").iterdir() if x.suffix in (".py", ".html", ".json")
    )
    files.extend([first, root / "tests/test_p1.py"])
    files.extend(sorted((root / "benchmarks").glob("*.py")))
    files.extend(sorted(f for f in (root / "infer").rglob("*") if f.suffix in (".py", ".cu")))
    files.append(root / "configs/lab.toml")
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def measured_sources(raw):
    """Keep the P1 receipt reproducible after changing the serving tree.

    Only the original ledger selects the immutable measured sources.
    New measurements still use the current working tree.
    """
    ledger = raw / "runtime.json"
    if (
        not ledger.is_file()
        or hashlib.sha256(ledger.read_bytes()).hexdigest()
        != "3d007d62b756bcb1d224b67b3310d39e56e581e5188c47880452fec36cfec719"
    ):
        return source_digests()
    blob = (Path(__file__).parent / "archive/measured.zip").read_bytes()
    require(
        hashlib.sha256(blob).hexdigest()
        == "1baaa794fb498e147cb9c05700435102b1594243317f0a275692b3bf0cb81f96",
        "P1 measured source archive changed",
    )
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        return {
            name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()
        }


def verify_runtime(raw):
    """Check the measured program fingerprints and profile re-extraction receipts."""
    ledger = read(raw / "runtime.json")
    src = measured_sources(raw)
    require(set(ledger["roles"]) == {"tp", "prefill", "decode"}, "missing source role")
    for group in (ledger["common"], *ledger["specific"].values()):
        for name, value in group.items():
            require(src.get(name) == value, ("measurement source changed", name))
    exports = {
        str(f.relative_to(raw))
        for name in ("profile", "profileTP")
        for f in (raw / name).glob("*.jsonl")
    }
    require(exports == {r["export"] for r in ledger["profiles"]}, "profile export coverage")
    for r in ledger["profiles"]:
        f = raw / r["export"]
        blob = f.read_bytes()
        require(
            len(blob.splitlines()) == r["records"]
            and hashlib.sha256(blob).hexdigest() == r["export_sha256"],
            ("profile mismatch", f.name),
        )


def digest_folder(root):
    lines = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() or rel.as_posix() == "SHA256SUMS" or p.name == ".DS_Store":
            continue
        require(not p.is_symlink() and p.resolve().is_relative_to(root.resolve()), p)
        require(p.suffix in {".csv", ".jsonl", ".json", ".svg", ".png", ".html", ".md"}, p)
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel.as_posix()}\n")
    return "".join(lines)


def verify_markdown(root):
    for doc in root.glob("*.md"):
        for dest in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if dest.startswith(("https://", "http://", "#")):
                continue
            check = doc.parent / dest.split("#")[0]
            if dest.startswith("../../"):
                check = ROOT / dest
            if dest.startswith("../p0"):
                check = ROOT / dest
            require(check.exists(), (doc.name, "broken link", dest))


def validate_design(tables, root):
    """Reject incomplete, duplicated or relabeled arms, even if counts agree."""
    from itertools import product

    from .joint import PAIRS
    from .load import LEVELS, PROFILES, STRATEGIES
    from .node import MODES

    plan_data = read(root / "plan.json")
    confirm = read(root / "confirmation.json")
    cases = [(r["profile"], r["rate"]) for r in confirm]

    def full(rows, fields, expect, n):
        found = [tuple(r[f] for f in fields) for r in rows]
        require(
            len(found) == len(set(found)) and set(found) == set(expect),
            "experiment matrix mismatch " + str(fields),
        )
        require(all(x["n"] == n for x in rows), "block size mismatch")

    full(
        tables["joint-runs"],
        ("pair", "strategy", "round", "case"),
        product(PAIRS, STRATEGIES, (1, 2, 3), ("C4", "C16")),
        96,
    )
    full(
        tables["confirm-runs"],
        ("pair", "strategy", "round", "case", "rate"),
        (
            (pair, s, r, c, v)
            for pair, s, r in product(("ref", "both", "fi-fused"), STRATEGIES, (4, 5, 6))
            for c, v in cases
        ),
        96,
    )
    full(
        tables["boundary-runs"],
        ("arm", "profile", "round", "level"),
        product(MODES, PROFILES, (1, 2, 3), LEVELS),
        40,
    )
    full(
        tables["calibration"], ("arm", "profile", "round"), product(("dp2",), PROFILES, (1,)), 48
    )
    for r in tables["boundary-runs"]:
        require(r["rate"] == plan_data[r["profile"]][LEVELS.index(r["level"])], "changed rate")
    require(len(tables["deployments"]) == 5 + 18 + 1 + 18 + 9, "missing deployment")


def campaign(tables):
    """One row per actual deployment. Include original reference traffic once."""
    ledger = []
    pilot = {r["run"] for r in tables["calibration"]}
    for group in ("", "controls", "recheck", "crossover"):
        key = group + "-deployments" if group else "deployments"
        for row in tables[key]:
            stage = group or ("calibration" if row["run"] in pilot else row["purpose"])
            ledger.append(dict(stage=stage, **row))
    require(len(ledger) == len({r["run"] for r in ledger}), "duplicate deployment")
    expected = {
        "gsm": 5,
        "joint": 18,
        "calibration": 1,
        "boundary": 18,
        "controls": 18,
        "confirm": 9,
        "recheck": 3,
        "crossover": 6,
    }
    by_stage = grouped(ledger, "stage")
    require({stage: len(g) for (stage,), g in by_stage.items()} == expected, "campaign matrix")

    def totals(stage, group):
        return dict(
            stage=stage,
            deployments=len(group),
            **{
                k: sum(r[k] for r in group)
                for k in (
                    "n",
                    "failures",
                    "warm",
                    "warm_errors",
                    "successes_incl_warm",
                    "tp_success",
                    "nixl_bytes",
                    "expected_incl_warm",
                    "exact_match",
                    "validated_all",
                )
            },
        )

    summary = [totals(stage, by_stage[stage,]) for stage in expected]
    summary.append(totals("all", ledger))
    for stage in expected:
        if stage == "gsm":
            continue
        key = (
            "calibration"
            if stage == "calibration"
            else "crossover-windows"
            if stage == "crossover"
            else stage + "-runs"
        )
        n = sum(r["n"] for r in tables[key] if stage != "crossover" or r["rotation"] != 0)
        require(n == sum(r["n"] for r in by_stage[stage,]), "miscounted requests " + stage)
    return {"campaign": ledger, "totals": summary}


def analyze(root):
    raw = root / "raw"
    if (raw / "runtime.json").is_file():
        verify_runtime(raw)
    tables = {**accuracy.tables(raw), **profiles.tables(raw), **serving.tables(raw)}
    require(
        plan.rates(raw / "services/decode/pilot-dp2-1") == read(root / "plan.json"), "pilot drift"
    )
    require(
        plan.select(raw / "services/decode") == read(root / "confirmation.json"),
        "selection drift",
    )
    validate_design(tables, root)
    tables["stream-alignment"] = streaming.alignment(tables["boundary-runs"], raw)
    tables.update(control_results.tables(raw))
    tables.update(recheck.tables(raw))
    tables.update(crossover.tables(raw))
    tables.update(campaign(tables))
    p = serving.tables(root / "preflight", False)
    tables["preflight-runs"] = p["joint-runs"]
    tables["preflight-ledger"] = p["deployments"]
    return tables


def publish(root, check=False, png=False):
    if check:
        require(
            digest_folder(root) == (root / "SHA256SUMS").read_text(), "artifact digest mismatch"
        )
    tables = analyze(root)
    db = series(root / "raw", tables)
    tables["boundary-pauses"] = pause_curves(db["boundary"])
    plots = charts.all_figures(tables, root / "raw")
    data = {f"summary/{name}.csv": csv_bytes(rows) for name, rows in tables.items()}
    data["index.html"] = dashboard(db, plots).encode()
    data["sources.json"] = (json.dumps(measured_sources(root / "raw"), indent=2) + "\n").encode()
    if png:
        import resvg_py
    for key, svg in plots.items():
        data[f"figures/{key}.svg"] = svg.encode()
        raster = f"figures/{key}.png"
        if png:
            data[raster] = resvg_py.svg_to_bytes(svg_string=svg, width=2160)
        elif (root / raster).exists():
            require(
                (root / "figures" / (key + ".svg")).read_text() == svg,
                "stale PNG, rebuild with --png",
            )
    for name, content in data.items():
        path = root / name
        if check:
            require(path.read_bytes() == content, "changed artifact " + name)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
    verify_markdown(root)
    if not check:
        (root / "SHA256SUMS").write_text(digest_folder(root))
    for task in STUDIES:
        print(
            task
            if task != "crossover"
            else "crossover (including three existing reference deployments)",
            len(db[task]),
            "blocks",
            sum(x["ok"] for x in db[task]),
            "successes",
            sum(x["n"] for x in db[task]),
            "requests",
        )
    print(
        "VERIFIED",
        len(tables),
        "tables",
        len(plots),
        "figures",
        len(tables["campaign"]),
        "deployments",
        tables["totals"][-1]["n"],
        "non-warmup requests",
        tables["totals"][-1]["failures"],
        "failed",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--png", action="store_true")
    args = p.parse_args()
    publish(args.root, args.check, args.png)


if __name__ == "__main__":
    main()
