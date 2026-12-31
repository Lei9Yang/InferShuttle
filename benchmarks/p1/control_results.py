"""Analyze the two additional controls separately from the selection matrix."""

from itertools import product
from statistics import median

from . import controls
from .audit import account, check_request, expected_nixl
from .load import LEVELS
from .serving import output_pairs, transfer_gains
from .stats import RAW, aggregate, blocks, read, records, reduce_requests, require


def originals(raw):
    out = {}
    for f in sorted((raw / "services/decode").glob("*/blocks.jsonl")):
        cfg = read(f.parent / "config.json")
        for h, rows in blocks(f.parent):
            if h["rate"] is not None and h["profile"] in controls.REPLAY:
                key = cfg["arm"], h["round"], h["profile"], h["rate"]
                require(key not in out, ("duplicate original", key))
                out[key] = (h, rows)
    return out


def compare(source, h, b, result):
    old_header, old_rows = source
    before = reduce_requests(old_header, old_rows)
    altered = 0
    for x, y in zip(old_rows, b, strict=True):
        require(
            all(x[k] == y[k] for k in ("seq", "prompt", "planned_us", "position")),
            "control replay changed",
        )
        require(
            (controls.REPLAY_OUTPUT if x["limit"] == 1024 else x["limit"]) == y["limit"],
            "wrong output cap",
        )
        altered += x["limit"] != y["limit"]
    require(old_header["overhead"] == h["overhead"], "different template")
    return dict(
        paired_inputs=len(b),
        changed_caps=altered,
        original_generated=before["generated_tokens"],
        controlled_generated=result["generated_tokens"],
        original_short=before["short_outputs"],
        controlled_short=result["short_outputs"],
        original_slo=before["slo"],
        controlled_slo=result["slo"],
        original_goodput=before["goodput"],
        controlled_goodput=result["goodput"],
        original_ttft_p95_ms=before["ttft_p95_ms"],
        controlled_ttft_p95_ms=result["ttft_p95_ms"],
    )


def study(folder, plan, source):
    name = folder.name
    cfg = read(folder / "config.json")
    arm = cfg["arm"]
    require(cfg["purpose"] == "boundary" and arm in controls.ORDER, "invalid control engine")
    events = list(blocks(folder))
    rnd = events[0][0]["round"]
    warm = records(folder / "warmup.jsonl")
    formal, runs, matches = [], [], []
    for (profile, base, rate, n), (h, b) in zip(controls.design(rnd, plan), events, strict=True):
        require(
            (h["profile"], h["base"], h["rate"], h["count"], h["round"])
            == (profile, base, rate, n, rnd),
            "control design",
        )
        require(h["clients"] == (1 if rate is None else None), "arrival mode")
        check_request(h, b, expected_shapes=controls.expected_shapes(profile, n, rnd, rate))
        if rate is None:
            require(all(r["planned_us"] is None for r in b), "unexpected schedule")
            require(
                all(
                    x["offset_us"] + x["latency_ms"] * 1000 <= y["offset_us"] + 2
                    for x, y in zip(b, b[1:], strict=False)
                ),
                "C1 requests overlap",
            )
        level = None if rate is None else LEVELS[plan[profile].index(rate)]
        tags = dict(run=name, arm=arm, round=rnd, profile=profile, level=level, rate=rate)
        metrics = reduce_requests(h, b)
        formal.extend(b)
        good = [r for r in b if r["ok"]]
        runs.append(
            {
                **tags,
                "payload_mib_per_request": expected_nixl(arm, good) / len(good) / 2**20,
                **metrics,
            }
        )
        if rate is not None:
            matches.append({**tags, **compare(source[arm, rnd, profile, rate], h, b, metrics)})
    require(
        len({x["seq"] for x in formal + warm}) == len(formal) + len(warm), "duplicate control ID"
    )
    proof = account(folder.parents[1], name, arm, "boundary", warm, formal)
    proof["purpose"] = "controls"
    return runs, matches, proof


def tables(raw=RAW):
    root = raw / "controls/services"
    plan = read(raw.parent / "plan.json")
    source = originals(raw)
    runs, pairs, proofs = [], [], []
    for f in sorted((root / "decode").glob("*/blocks.jsonl")):
        rows, paired, proof = study(f.parent, plan, source)
        runs.extend(rows)
        pairs.extend(paired)
        proofs.append(proof)
    keys = [(r["arm"], r["round"], r["profile"], r["level"]) for r in runs]
    base = list(product(controls.ORDER, (1, 2, 3)))
    expect = {(a, n, k, None) for a, n in base for k in controls.ISOLATED}
    expect.update(
        (a, n, k, level) for a, n in base for k, level in product(controls.REPLAY, LEVELS)
    )
    require(set(keys) == expect and len(keys) == len(expect), "controls matrix")
    require(len(proofs) == 18 and len(pairs) == 108, "controls deployments")
    names = {x["run"] for x in proofs}
    for role in ("decode", "prefill"):
        require(
            names == {d.name for d in (root / role).iterdir() if d.is_dir()},
            "control service mismatch",
        )
    key = ("arm", "profile", "level", "rate")
    summary = aggregate(runs, key)
    for line in summary:
        pts = [x for x in runs if all(x[k] == line[k] for k in key)]
        line["payload_mib_per_request"] = median(x["payload_mib_per_request"] for x in pts)
        line["ttft_p50_low_ms"] = min(x["ttft_p50_ms"] for x in pts)
        line["ttft_p50_high_ms"] = max(x["ttft_p50_ms"] for x in pts)
    return {
        "controls": summary,
        "controls-runs": runs,
        "controls-paired": pairs,
        "controls-deployments": proofs,
        "controls-outputs": output_pairs(raw / "controls", runs),
        "controls-transfer": transfer_gains(raw / "controls", runs),
    }
