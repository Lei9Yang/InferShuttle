"""Match fixed-route histories across two independent deployments with identical profiles."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.agent_kv.audit import require, restore
from benchmarks.pressure.report import table

from .report import audit, build, key, verified_switch


def matched(label, off, on):
    original = dict(off["config"])
    enabled = dict(on["config"])
    require(
        original.pop("lease_fetch", False) is False and enabled.pop("lease_fetch", None) is True,
        "expected disabled / enabled pair",
    )
    require(original == enabled, "different serving profiles")
    a, _ = audit(off)
    b, _ = audit(on)
    rows = []
    for x, y in zip(off["episodes"], on["episodes"], strict=True):
        case, repeat, mode = key(x)
        require(key(x) == key(y), "different episode order")
        if not repeat or case == "auto":
            continue  # The second rank is not controlled in auto mode.
        require(x["ok"] and y["ok"], "report failures before comparing latency")
        for before, after in zip(x["rows"], y["rows"], strict=True):
            require(
                all(
                    before[k] == after[k]
                    for k in (
                        "messages_hash",
                        "prompt",
                        "role",
                        "stage",
                        "requested",
                        "rank",
                        "committed",
                    )
                ),
                "different prompts or routes",
            )
            if before["role"] != "main" or not before["stage"] or not before["committed"]:
                continue
            # Both windows include the executor's begin RPC and any private offer lookup.
            left, right = before["return_ttft_ms"], after["return_ttft_ms"]
            rows.append(
                dict(
                    study=label,
                    case=case,
                    mode=mode,
                    stage=before["stage"],
                    repeat=repeat,
                    rank=before["rank"],
                    off_ref=before["ref"],
                    on_ref=after["ref"],
                    prompt=before["prompt"],
                    off_ms=left,
                    on_ms=right,
                    saved_ms=left - right,
                    reduction_pct=100 * (left - right) / left,
                    off_compute=a[before["ref"]]["computed"],
                    on_compute=b[after["ref"]]["computed"],
                    saved_tokens=a[before["ref"]]["computed"] - b[after["ref"]]["computed"],
                    off_verified=verified_switch(x, a),
                    on_verified=verified_switch(y, b),
                    on_native=after["fetch"] - after["lease_fetch"],
                    on_offer=after["lease_fetch"],
                )
            )
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["study"], r["case"], r["mode"], r["stage"]].append(r)
    out = []
    for (label, case, mode, stage), trials in sorted(groups.items()):
        out.append(
            dict(
                study=label,
                case=case,
                mode=mode,
                stage=stage,
                n=len(trials),
                faster=sum(r["saved_ms"] > 0 for r in trials),
                **{
                    col: median(r[col] for r in trials)
                    for col in (
                        "off_ms",
                        "on_ms",
                        "saved_ms",
                        "reduction_pct",
                        "off_compute",
                        "on_compute",
                        "saved_tokens",
                    )
                },
                off_verified_pages=sum(r["off_verified"] for r in trials),
                on_verified_pages=sum(r["on_verified"] for r in trials),
                on_offer_pages=sum(r["on_offer"] for r in trials),
                on_native_pages=sum(r["on_native"] for r in trials),
            )
        )
    return out


def compare(root, verify=False):
    pairs = []
    disabled = {d.parent.name[:-4] for d in root.glob("*-off/evidence.json.gz")}
    enabled = {d.parent.name[:-3] for d in root.glob("*-on/evidence.json.gz")}
    require(disabled and disabled == enabled, "missing experiment pair")
    for label in sorted(disabled):
        folders = [root / f"{label}-{suffix}" for suffix in ("off", "on")]
        for folder in folders:
            build(folder, verify=True)
        pairs.extend(
            matched(label, *(restore(folder / "evidence.json.gz") for folder in folders))
        )
    require(pairs, "no fixed-route tool returns")
    for name, rows in (("ab-requests.csv", pairs), ("ab.csv", summarize(pairs))):
        path = root / name
        text = table(rows)
        if verify:
            require(path.read_text() == text, f"comparison differs: {name}")
        else:
            path.write_text(text)
    print(f"Verified {len(pairs)} matched tool returns across {len(enabled)} profiles")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=Path("docs/cluster-kv"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    compare(args.root, args.verify)
