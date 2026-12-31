"""Verify all P0 measurements and build the offline report from raw JSON/JSONL."""

import argparse
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .figures import DISPLAY, color, figures
from .summary import ARMS, PD, analyze, hash_manifest, read_dir, require, save_tables


def dashboard(tables, plots):
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    require(template.count("__P0_DATA__") == 1, "Dashboard placeholder")
    payload = dict(
        arms=len(ARMS) + len(PD),
        names=DISPLAY,
        colors={key: color(key) for key in DISPLAY},
        pd=PD,
        serving=tables["serving"],
        runs=[
            {k: r[k] for k in ("arm", "clients", "prompt", "round", "output_tps")}
            for r in tables["runs"]
        ],
        sla=[
            [
                row[k]
                for k in (
                    "arm",
                    "clients",
                    "prompt",
                    "ttft_limit_ms",
                    "tpot_limit_ms",
                    "pass_pct",
                    "goodput_rps",
                )
            ]
            for row in tables["goodput"]
        ],
        plots=list(plots.values()),
    )
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__P0_DATA__", encoded.replace("<", r"\u003c"))


def artifact_paths(root):
    files = [root / "index.html"]
    for name in ("raw", "preflight", "summary", "figures"):
        files.extend(read_dir(root / name))
    return files


def check_manifest(root):
    expected = (root / "SHA256SUMS").read_text().splitlines()
    actual = {p.relative_to(root).as_posix(): p for p in artifact_paths(root)}
    for row in expected:
        digest, name = row.split("  ", 1)
        require(name in actual, ("Missing or duplicate artifact", name))
        require(
            hashlib.sha256(actual.pop(name).read_bytes()).hexdigest() == digest,
            ("Checksum", name),
        )
    require(not actual, ("Untracked artifacts", list(actual.keys())))


def build(root, tables, png):
    rendered = figures(tables)
    dest = root / "figures"
    dest.mkdir(exist_ok=True)
    if png:
        import resvg_py
    for name, svg in rendered.items():
        xml = ET.fromstring(svg)
        require(xml.tag.endswith("svg"), "Malformed figure")
        vector = dest / (name + ".svg")
        if not png and (dest / (name + ".png")).exists():
            require(
                vector.is_file() and vector.read_text() == svg,
                "SVG differs from prior render. Regenerate PNG with --png.",
            )
        vector.write_text(svg, encoding="utf8")
        if png:
            (dest / (name + ".png")).write_bytes(
                resvg_py.svg_to_bytes(svg_string=svg, width=2160)
            )
    save_tables(root, tables)
    (root / "index.html").write_text(dashboard(tables, rendered), encoding="utf8")
    (root / "SHA256SUMS").write_text(hash_manifest(root, artifact_paths(root)), encoding="utf8")
    check_manifest(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("docs/p0"), type=Path, help="directory containing raw/")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read-only checks and reanalysis")
    mode.add_argument("--png", action="store_true", help="also rasterize SVG with resvg-py")
    args = p.parse_args()
    if args.check:
        check_manifest(args.root)
    tables = analyze(args.root)
    if not args.check:
        build(args.root, tables, args.png)
    else:
        rendered = figures(tables)
        for key, svg in rendered.items():
            require(
                (args.root / "figures" / (key + ".svg")).read_text() == svg,
                ("Figure differs", key),
            )
        with tempfile.TemporaryDirectory(prefix="di-check-") as tmp:
            folder = save_tables(Path(tmp), tables)
            for csv in folder.glob("*.csv"):
                require(
                    csv.read_bytes() == (args.root / "summary" / csv.name).read_bytes(),
                    ("Table differs", csv.name),
                )
        require(
            (args.root / "index.html").read_text() == dashboard(tables, rendered),
            "Outdated report",
        )
    print(
        "Verified",
        sum(r["requests"] for r in tables["serving"]),
        "timed requests,",
        len(tables["evidence"]),
        "deployments,",
        len(tables["runs"]),
        "timed blocks",
    )
    print("Rows", {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
