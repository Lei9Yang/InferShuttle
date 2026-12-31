"""Pack only aggregate metrics and anonymous latency pairs into the offline HTML."""

import json
from pathlib import Path

from benchmarks.p1.stats import blocks, records, require

from .metrics import cohorts
from .serving import DECODE, pd_target


def service_data(raw, study, table, pairs):
    result = []
    cache = {}
    tp = study in DECODE
    key = "clients" if tp else "rate"
    size = "cohort" if study == "mixed" else "input_tokens"
    comparison = {}
    for row in pairs:
        group = row["arm"], row["round"], row[size], row[key]
        refs = comparison.setdefault(group, {})
        require(row["control"] not in refs, "duplicate response comparison")
        refs[row["control"]] = [row["pairs"], row["length_mismatch"], row["hash_mismatch"]]
    for item in table:
        arm = item["arm"]
        rnd = item["round"]
        if (arm, rnd) not in cache:
            if tp:
                folder = raw / f"graph-{arm}-{rnd}"
                values = records(folder / "requests.jsonl")
                data = {}
                for row in values:
                    data.setdefault((row["prompt"], row["clients"]), []).append(row)
            else:
                prefix, actual = pd_target(study, arm)
                folder = raw / "decode" / f"{prefix}-{actual}-{rnd}"
                data = {
                    (tag, h["rate"]): subset
                    for h, rows in blocks(folder)
                    for tag, subset in cohorts(h["profile"], rows, mixed=study == "mixed")
                }
            cache[arm, rnd] = data
        n = item[size]
        rows = cache[arm, rnd][n, item[key]]
        require(len(rows) == item["n"], "dashboard sample count")
        result.append(
            dict(
                arm=arm,
                r=rnd,
                n=n,
                load=item[key],
                seconds=item["seconds"],
                ttft=item["ttft_p95_ms"],
                tpot=item["tpot_p95_ms"],
                tps=item["out_tok_s"],
                slo=item["goodput"],
                responses=comparison.get((arm, rnd, n, item[key]), {}),
                lat=[[x["ttft_ms"], x["tpot_ms"]] if x["ok"] else None for x in rows],
            )
        )
    return result


def dashboard(raw, tables):
    data = dict(
        micro=tables["tp-micro"],
        serial=tables["tp-serial"],
        rsag=tables["tp-rsag-rounds"],
        serialRounds=tables["tp-serial-rounds"],
        rounds=tables["tp-holdout"],
        wire=tables["pd-network"],
        engine=tables["pd-engine"],
        ratios=tables["pd-tail"],
        **{
            f"ucx{x}": [v for v in tables["pd-ucx"] if v["split_batch_size"] == x]
            for x in (1024, 224, 112)
        },
    )
    for study in ("tp", "long", "pd", "confirm", "tail", "pool", "mixed"):
        data[study] = service_data(
            raw, study, tables[study + "-service-rounds"], tables[study + "-paired-rounds"]
        )
    template = Path(__file__).with_name("dashboard.html").read_text()
    require(template.count("<!--MEASUREMENTS-->") == 1, "data tag")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("<!--MEASUREMENTS-->", payload).encode()
