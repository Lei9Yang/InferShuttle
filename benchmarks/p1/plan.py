"""Freeze the load grid from a DP2-only pilot. Derive an independent test later."""

import argparse
import json
from pathlib import Path

from .load import LEVELS, PROFILES
from .stats import RAW, ROOT, aggregate, blocks, read, reduce_requests, require


def rates(folder):
    out = {}
    for h, rows in blocks(folder):
        name = h["profile"]
        require(
            h["clients"] == 16 and len(rows) == h["successful"] == 48, ("invalid pilot", name)
        )
        require(name not in out, "duplicate pilot block")
        out[name] = [round(len(rows) / h["seconds"] * x, 6) for x in LEVELS]
    require(set(out) == set(PROFILES), "incomplete pilot")
    return {k: out[k] for k in PROFILES}


def pick(rows):
    """Strongest and weakest Fused vs. DP2 gaps, plus mixed traffic if absent.

    Selection uses only the two-GPU sweep. Keep absolute arrivals unchanged
    when replaying new prompts and new random draws through the six-GPU stack.
    """
    keys = ("arm", "profile", "rate")
    med = aggregate(rows, keys)
    require(all(x["rounds"] == 3 for x in med), "three sweep rounds required")
    val = {(r["arm"], r["profile"], r["rate"]): r["attain_pct"] for r in med}
    gaps = []
    for name in PROFILES:
        levels = sorted(rate for a, q, rate in val if a == "dp2" and q == name)
        require(len(levels) == 3, "each shape needs three rates")
        for i, rate in enumerate(levels):
            # Ignore lightest load when choosing stress contrasts.
            if i > 0:
                delta = val["fused", name, rate] - val["dp2", name, rate]
                gaps.append((delta, name, rate))
    high = max(gaps)
    low = min(x for x in gaps if x[1] != high[1])
    picked = [high, low]
    if "mixed" not in (high[1], low[1]):
        picked.append(min((x for x in gaps if x[1] == "mixed"), key=lambda x: x[2]))
    return [{"profile": name, "rate": rate} for delta, name, rate in picked]


def select(folder):
    rows = []
    for run in sorted(folder.iterdir()):
        if not (run / "metrics.json").is_file():
            continue
        cfg = read(run / "config.json")
        if cfg["purpose"] != "boundary" or cfg["arm"] not in ("fused", "dp2"):
            continue
        for h, b in blocks(run):
            if h["rate"] is not None:
                rows.append(
                    dict(
                        arm=cfg["arm"],
                        profile=h["profile"],
                        rate=h["rate"],
                        **reduce_requests(h, b),
                    )
                )
    return pick(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("rates", "select"))
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    directory = RAW / "services/decode"
    result = (
        rates(args.input or directory / "pilot-dp2-1")
        if args.mode == "rates"
        else select(args.input or directory)
    )
    path = args.out or ROOT / ("plan.json" if args.mode == "rates" else "confirmation.json")
    text = json.dumps(result, indent=2) + "\n"
    if path.exists():
        require(text == path.read_text(), "plan changed. Use a distinct experiment directory.")
    else:
        with path.open("x") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
