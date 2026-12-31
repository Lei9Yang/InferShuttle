"""Optional private Nsight audit. The public report needs no binary traces."""

import argparse
import hashlib
import json
from pathlib import Path

from .extract import read_ncu, read_sql
from .stats import RAW, read, require

INPUTS = {
    "decode/stage.sqlite": ("stage", "decode/stage.nsys-rep"),
    "decode/peerfinal.sqlite": ("stage", "decode/peerfinal.nsys-rep"),
    "decode/kv-counter.csv": ("stage", "decode/kv-counter.ncu-rep"),
    "tp/tp1.sqlite": ("range", "tp/tp1.nsys-rep"),
    "tp/RangeTP_raw.csv": ("range", "tp/FgraphRange7.ncu-repz"),
    "tp/FgraphGrid8.csv": ("grid8", "tp/FgraphGrid8.ncu-repz"),
}


def verify(root, raw=RAW):
    require(not root.is_symlink() and root.is_dir(), "missing private profile directory")
    manifest = (root / "SHA256SUMS").read_text().splitlines()
    entries = {line[66:]: line[:64] for line in manifest}
    allowed = set(INPUTS) | {report for _, report in INPUTS.values()}
    require(
        len(manifest) == len(entries) and set(entries) == allowed,
        "unexpected private profile manifest",
    )
    for name, digest in entries.items():
        src = root / name
        require(
            src.is_file() and not src.is_symlink() and root.resolve() in src.resolve().parents,
            "unexpected private profile path",
        )
        require(
            hashlib.sha256(src.read_bytes()).hexdigest() == digest, ("profile checksum", name)
        )
    ledger = read(raw / "runtime.json")["profiles"]
    sources = {x["source_sha256"]: x for x in ledger}
    require(
        len(ledger) == len(INPUTS) and {entries[k] for k in INPUTS} == set(sources),
        "missing profiler sources",
    )
    count = 0
    for name, (kind, _) in INPUTS.items():
        record = sources[entries[name]]
        p = root / name
        rows = list(read_sql(p) if p.suffix == ".sqlite" else read_ncu(p, kind))
        events = "".join(
            json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n" for x in rows
        ).encode()
        require(
            len(rows) == record["records"] and events == (raw / record["export"]).read_bytes(),
            ("profile export drift", name),
        )
        count += len(rows)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, default=Path(".run/p1-nsight"))
    args = p.parse_args()
    print("VERIFIED", verify(args.private), "records from", len(INPUTS), "profiler exports")


if __name__ == "__main__":
    main()
