"""Compare a targeted second-host precision replay with the original single-GPU trials."""

import argparse
from pathlib import Path

from benchmarks.pressure.report import table

from .audit import audit, require, restore
from .report import MODES


def signatures(requests, key):
    return [q[key] for q in requests]


def recheck(root, verify=False):
    results = []
    observed = {}
    for backend in ("native", "int8"):
        original = restore(root / "raw" / f"{backend}-01.json.gz")
        replay = restore(root / "recheck" / "raw" / f"{backend}-08.json.gz")
        for field, value in original["config"].items():
            if field not in {"cases", "first", "repeats"}:
                require(replay["config"][field] == value, "recheck profile")
        reference = {(r["repeat"], r["case"], r["mode"]): r for r in audit(original)}
        selected = {(i, c, m) for i in (8, 9) for c in ("pressure", "burst") for m in MODES}
        for r in audit(replay):
            key = (r["repeat"], r["case"], r["mode"])
            require(key in selected, "unexpected recheck")
            selected.remove(key)
            first = reference[key]["requests"]
            again = r["requests"]
            require(
                signatures(first, "prompt_hash") == signatures(again, "prompt_hash"),
                "prompt changed",
            )
            f, q = first[-1], again[-1]
            observed[backend, key] = q
            results.append(
                dict(
                    backend=backend,
                    repeat=r["repeat"],
                    case=r["case"],
                    mode=r["mode"],
                    seed=r["seed"],
                    input_hash=q["prompt_hash"],
                    expected=q["expected"],
                    first_answer=f["text"],
                    second_answer=q["text"],
                    first_cpu=f["cpu"],
                    second_cpu=q["cpu"],
                    first_ok=int(f["answer_ok"]),
                    second_ok=int(q["answer_ok"]),
                    valid_call=int(again[0]["valid_call"]),
                    all_output_ids_match=int(
                        signatures(first, "output_hash") == signatures(again, "output_hash")
                    ),
                )
            )
        require(not selected, "missing rechecks")
    for (backend, key), q in observed.items():
        if backend == "int8":
            ref = observed["native", key]
            require(q["prompt_hash"] == ref["prompt_hash"], "different cross-format input")
            if key[-1] == "reserve":
                require(q["cpu"] == ref["cpu"] == 8064, "unmatched restored prefix")
    body = table(results)
    path = root / "recheck" / "comparison.csv"
    if verify:
        require(body == path.read_text(), "stale recheck")
    else:
        path.write_text(body)
    print(
        len(results),
        "targeted replays,",
        sum(r["all_output_ids_match"] for r in results),
        "identical generations,",
        sum(r["second_ok"] for r in results),
        "correct answers",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/agent-kv"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    recheck(args.root, args.verify)
