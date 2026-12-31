"""Build a standalone, read-only trace viewer from verified replay archives."""

import argparse
import csv
import io
import json
from pathlib import Path

from benchmarks.agent_kv.audit import require, restore

from .compare import matched, summarize
from .duplex import evaluate as duplex_report
from .measure import diff
from .report import audit, build, verified_switch


def compact(data):
    stats, totals = audit(data)
    cfg = data["config"]
    sessions = []
    for ep in data["episodes"]:
        if not ep["repeat"]:
            continue
        delta = diff(ep["before"], ep["after"])
        rows = []
        for r in ep["rows"]:
            p = stats[r["ref"]]
            rows.append(
                dict(
                    **{
                        k: r[k]
                        for k in (
                            "index",
                            "rank",
                            "role",
                            "source",
                            "owner",
                            "usable",
                            "promoted",
                            "skipped",
                            "prompt",
                            "fetch",
                            "output",
                            "acquired",
                            "ok",
                            "ref",
                        )
                    },
                    leases=r["state"]["leases"],
                    lease_fetch=r.get("lease_fetch", 0),
                    gpu=p["gpu"],
                    cpu=p["cpu"],
                    computed=p["computed"],
                    ms=round(r["return_ttft_ms"], 2),
                    first=round(r["ttft_ms"], 2),
                    commit=round(r["commit_ms"], 2),
                    rejected=r.get("rejected"),
                    renewed=r.get("renewed", False),
                    cancelled=r.get("cancelled", False),
                    expired=bool(r.get("expired")),
                    kept=r.get("after_noise", {}).get("usable"),
                )
            )
        sessions.append(
            dict(
                case=ep["case"],
                mode=ep["mode"],
                run=ep["repeat"],
                ok=ep["ok"],
                start=ep["start"],
                rows=rows,
                writes=[d["source_write"] for d in delta],
                confirmed=verified_switch(ep, stats),
                closed=ep["final"]["leases"],
            )
        )
    return dict(
        proxy=cfg["proxy"],
        fallback=cfg.get("lease_fetch", False),
        slots=cfg["pool_slots"],
        quota=cfg["engines"][0]["quota"],
        capacity=cfg["engines"][0]["slots"],
        noise=cfg["noise"],
        block=cfg["block"],
        rounds=cfg["rounds"],
        cases=cfg["cases"],
        sessions=sessions,
        delivered=sum(d["remote_deliver"] for d in totals),
    )


def render(root, verify=False):
    inputs = sorted(root.glob("*/evidence.json.gz"))
    require(inputs, "No published experiment")
    studies = {}
    for item in inputs:
        build(item.parent, verify=True)
        studies[item.parent.name] = compact(restore(item))
    for name in studies:
        if not name.endswith("-on"):
            continue
        other = name.removesuffix("-on") + "-off"
        if other not in studies:
            continue
        off = restore(root / other / "evidence.json.gz")
        on = restore(root / name / "evidence.json.gz")
        comparison = summarize(matched(name.removesuffix("-on"), off, on))
        for source, target in ((name, other), (other, name)):
            studies[source].update(peer=target, comparison=comparison)
    duplex = []
    archive = root / "duplex.json.gz"
    if archive.exists():
        rows = duplex_report(restore(archive))
        require(rows == (root / "duplex.csv").read_text(), "duplex report differs")
        duplex = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(io.StringIO(rows))
        ]
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__CAPTURE__") == 1, "missing report data slot")
    data = json.dumps(studies, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    out = root / "index.html"
    require(template.count("__DUPLEX__") == 1, "missing duplex slot")
    result = template.replace("__DUPLEX__", json.dumps(duplex, allow_nan=False)).replace(
        "__CAPTURE__", data
    )
    if verify:
        require(out.read_text() == result, "out-of-date trace viewer")
    else:
        out.write_text(result)
    print(
        "Verified",
        len(studies),
        "studies,",
        sum(len(t["sessions"]) for t in studies.values()),
        "measured sessions,",
        out.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("docs/cluster-kv"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    render(args.root, args.verify)
