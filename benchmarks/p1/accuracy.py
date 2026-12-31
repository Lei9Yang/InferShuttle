"""Reduce the raw per-rank, per-page and per-example numerical checks."""

import math
from statistics import mean

from .stats import RAW, grouped, interval, paired, read, records, require


def tp(folder):
    ranks = [records(folder / f"rank{r}.jsonl") for r in range(4)]
    mode_rows = []
    for mode in ("push", "hierarchical"):
        per_rank = [
            [x for x in data if x["backend"] == mode and x["test"] == "random"] for data in ranks
        ]
        first = per_rank[0]
        require(len(first) == 390, "incomplete reference set")
        for r, items in enumerate(per_rank):
            require(
                all(x["guard"] and not x["pair_errors"] and x["rank"] == r for x in items), mode
            )
            fields = (
                "shape",
                "trial",
                "bytes",
                "masks",
                "elements",
                "fp64_round_differences",
                "max_abs",
                "sq_error",
            )
            require(
                all(all(x[k] == y[k] for k in fields) for x, y in zip(first, items, strict=True)),
                mode + " rank differences",
            )
        end = []
        for r, data in enumerate(ranks):
            stress = [x for x in data if x["backend"] == mode and x["test"] == "stress"]
            require(all(x["exact"] and x["rank"] == r for x in stress), mode + " stress")
            require(stress[-1]["calls"] == 2**20, mode + " stress count")
            end.append(stress[-1])
        mode_rows.append(
            dict(
                backend=mode,
                ranks=4,
                checks_per_rank=len(first),
                elements_per_rank=sum(x["elements"] for x in first),
                mismatches_per_rank=sum(x["pair_errors"] for x in first),
                different_vs_fp64_bf16=sum(x["fp64_round_differences"] for x in first),
                max_abs_vs_fp64=max(x["max_abs"] for x in first),
                relative_l2=math.sqrt(
                    sum(x["sq_error"] for x in first) / sum(x["sq_reference"] for x in first)
                ),
                stress_collectives=end[0]["calls"],
                stress_elements_per_rank=end[0]["checked_elements"],
                eager_blocks=end[0]["eager_blocks"],
            )
        )
    return mode_rows


def kv(path):
    rows = records(path)
    require(
        len(rows) == 1024 and all(x["untouched"] and x["mismatches"] == 0 for x in rows),
        "KV reference failure",
    )
    out = []
    for (mode, dist), g in grouped(rows, "mode", "distribution").items():
        n = sum(x["elements"] for x in g)
        out.append(
            dict(
                mode=mode,
                distribution=dist,
                cases=len(g),
                elements=n,
                mismatches=sum(x["mismatches"] for x in g),
                max_abs_vs_bf16=max(x["max_abs_bf16"] for x in g),
                rmse_vs_bf16=math.sqrt(sum(x["rmse_bf16"] ** 2 * x["elements"] for x in g) / n),
            )
        )
    return out


def quality(rows):
    wiki = [x for x in rows if x["dataset"] == "wikitext"]
    mmlu = [x for x in rows if x["dataset"] == "mmlu"]
    require(len(wiki) == 96 and len(mmlu) == 456, "incomplete result")
    require(
        all(
            x["paths"]["fused"]["max_abs_logit"] == 0 and x["paths"]["fused"]["rms_kv"] == 0
            for x in rows
        ),
        "Fused path changed logits",
    )
    require(
        len(set(x["i"] for x in mmlu)) == 456
        and all(len(g) == 8 for g in grouped(mmlu, "subject").values()),
        "MMLU sample",
    )
    wiki_table = []
    for prefix in (255, 1023, 2047, None):
        samples = [x for x in wiki if prefix is None or x["prefix"] == prefix]
        # The same 128 target positions appear at all three context lengths.
        # Only resample distinct text windows, preserving the matched triples.
        groups = list(grouped(samples, "i").values())
        require(
            len(groups) == 32 and all(len(g) == (3 if prefix is None else 1) for g in groups),
            "WikiText sample",
        )
        n = sum(x["targets"] for x in samples)
        for mode in ("bf16", "fused", "int8"):

            def avg_log(g, path):
                return sum(x["paths"][path]["nll_sum"] for x in g) / sum(x["targets"] for x in g)

            diff = [avg_log(g, mode) - avg_log(g, "bf16") for g in groups]
            ci = (
                interval(diff, lambda v: 100 * math.expm1(sum(v) / len(v)))
                if mode == "int8"
                else (0, 0)
            )
            wiki_table.append(
                dict(
                    mode=mode,
                    context=prefix + 1 if prefix else "all",
                    windows=len(groups),
                    scored_positions=n,
                    ppl=math.exp(avg_log(samples, mode)),
                    relative_ppl_pct=100 * math.expm1(mean(diff)),
                    ci95_low_pct=ci[0],
                    ci95_high_pct=ci[1],
                    top1_pct=100 * sum(x["paths"][mode]["top1_matches"] for x in samples) / n,
                    mean_kl=sum(x["paths"][mode]["kl_sum"] for x in samples) / n,
                    max_abs_logit=max(x["paths"][mode]["max_abs_logit"] for x in samples),
                )
            )

    def correct(mode):
        return [x["paths"][mode]["prediction"] == x["label"] for x in mmlu]

    base = correct("bf16")
    mmlu_table = []
    for mode in ("bf16", "fused", "int8"):
        res = correct(mode)
        changed = sum(
            x["paths"][mode]["prediction"] != x["paths"]["bf16"]["prediction"] for x in mmlu
        )
        mmlu_table.append(
            dict(
                mode=mode,
                n=len(res),
                correct=sum(res),
                accuracy_pct=100 * mean(res),
                changed=changed,
                **paired(res, base),
            )
        )
    return wiki_table, mmlu_table


def gsm(directory):
    data = {}
    bytes_used = {}
    for path in sorted(directory.glob("*/gsm.jsonl")):
        info = read(path.parent / "config.json")
        mode = info["arm"]
        require(mode not in data and info["purpose"] == "gsm", "duplicate GSM result")
        rows = records(path)
        require(len(rows) == len(set(x["index"] for x in rows)) == 128, "GSM sample")
        require(all(x["correct"] == (x["answer"] == x["target"]) for x in rows), "GSM label")
        data[mode] = rows
        m = read(path.parent / "metrics.json")
        require(
            m["after"]["request_success_total"] - m["before"]["request_success_total"] == 129,
            "service request count",
        )
        bytes_used[mode] = m["after"]["nixl_bytes"] - m["before"]["nixl_bytes"]
    base = data["native"]
    results = []
    for mode in ("native", "fused", "pipeline", "int8-bulk", "int8"):
        rows = data[mode]
        pairs = list(zip(base, rows, strict=True))
        require(
            all(
                x["index"] == y["index"]
                and x["target"] == y["target"]
                and x["prompt_tokens"] == y["prompt_tokens"]
                for x, y in pairs
            ),
            "different GSM samples",
        )
        right = [x["correct"] for x in rows]
        marker = [x for x in rows if x["parser"] == "marker"]
        results.append(
            dict(
                mode=mode,
                n=len(rows),
                correct=sum(right),
                accuracy_pct=100 * mean(right),
                changed_digest=sum(x["digest"] != y["digest"] for x, y in pairs),
                changed_answer=sum(x["answer"] != y["answer"] for x, y in pairs),
                **paired(right, [x["correct"] for x in base]),
                marker=len(marker),
                marker_correct=sum(x["correct"] for x in marker),
                last_number=sum(x["parser"] == "last" for x in rows),
                length_stop=sum(x["finish"] == "length" for x in rows),
                generated=sum(x["completion_tokens"] for x in rows),
                nixl_bytes_with_warmup=bytes_used[mode],
            )
        )
    return results


def tables(root=RAW):
    path = root / "accuracy"
    wiki, m = quality(records(path / "quality/pairs.jsonl"))
    return {
        "numeric-tp": tp(path / "tp"),
        "numeric-kv": kv(path / "kv.jsonl"),
        "wikitext": wiki,
        "mmlu": m,
        "gsm": gsm(root / "services/decode"),
    }
