"""Replay the entire operator study offline. No engine install, SSH or GPU required."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

from benchmarks.p1.audit import expected_read
from benchmarks.p1.stats import read, require
from infer.config import ROOT
from infer.operators.pipeline import MIB
from infer.operators.push import CUSTOM_TP, READY_KIB

from . import archive, counters, metrics, web
from .serving import (
    BYTE_CHECKS,
    CONFIRM_ROUNDS,
    DIAGNOSTICS,
    INSPECT_ROUNDS,
    LONG_ROUNDS,
    POOL_ROUNDS,
    TAIL_ROUNDS,
    TRACE_ROUNDS,
    matched_blocks,
    matched_rounding,
    pd_deployments,
    repeat_control,
    service,
)

OUTPUT = ROOT / "docs/ops"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# sha256sum PATHS | sha256sum matched on the two P/D hosts (or the TP4
# host for serial) and on the local sources in this archive order.
SNAPSHOTS = {
    "initial": "a1dc2c45054ac2be771a2b3a0ad2334da069aad5f075f3d067f8c971b36492ee",
    "selective": "d1b0ce78243ec242ba1aa69704155f80e8dcd038b9a930ef2c04c96f3ece7114",
    "split": "bc65309fe7db5842c36394985076f73be9262b0005574b8daeb32de8c38d7eb6",
    "tail": "88cdf85bfa7a9758918ea7940e12e0d6621de45fc6f0a6268d6e96f34c7d85a5",
    "verify": "7efefce5ebf86406749189edd4cbafdd24c25921658d32a1a4748dc8e803f527",
    "engine": "ae82a04c7de626f84afa42169896267a93ac004561fc0697e0d2e4fa3d78c4e0",
    "batch": "b6c434d70c8c1176a06afe55a36e612cae0b624923cf99bb9290df34f302149a",
    "serial": "46cc1d0c49f065c005ec281ebdfdb61c72420c21746363163af938f738ec3ab6",
}


def sources():
    files = {}
    for variant, answer in SNAPSHOTS.items():
        with zipfile.ZipFile(OUTPUT / (variant + ".zip")) as z:
            names = z.namelist()
            require(
                len(names) == len(set(names))
                and all(
                    p.startswith(("benchmarks/", "infer/", "tests/"))
                    and ".." not in Path(p).parts
                    and Path(p).suffix in {".cu", ".cuh", ".py"}
                    for p in names
                ),
                "invalid source snapshot",
            )
            hashes = {p: hashlib.sha256(z.read(p)).hexdigest() for p in names}
            sums = "".join(f"{value}  {p}\n" for p, value in hashes.items()).encode()
            require(hashlib.sha256(sums).hexdigest() == answer, "worker source snapshot mismatch")
            files[variant] = hashes
    return files


def provenance(raw):
    hw = {
        node: read((raw if node == "tp" else raw / node) / f"env-{node}.json")
        for node in ("tp", "prefill", "decode")
    }
    for node, data in hw.items():
        prior = read(ROOT / "docs/p0/raw/hardware" / f"{node}.json")
        require(
            {k: v for k, v in data.items() if k != "collected_utc"}
            == {k: v for k, v in prior.items() if k != "collected_utc"},
            "P0 environment changed",
        )
        require(
            data["versions"] == hw["tp"]["versions"]
            and data["model_sha256"] == hw["tp"]["model_sha256"],
            "node version mismatch",
        )
    for path in (
        *raw.glob("graph-*/config.json"),
        *raw.glob("prefill/*/config.json"),
        *raw.glob("decode/*/config.json"),
        *raw.glob("holdout-r*/meta.json"),
        *raw.glob("serial-r*/meta.json"),
        *raw.glob("rsag-*/meta.json"),
        *(raw / f"{stage}-r1" / "meta.json" for stage in archive.SWEEPS),
    ):
        cfg = read(path)
        service_config = path.name == "config.json"
        packages = {
            "ai-dynamo",
            "flashinfer-python",
            "torch",
            "vllm",
            "nixl" if service_config else "nvidia-nccl-cu13",
        }
        require(
            cfg["versions"] == {k: hw["tp"]["versions"][k] for k in packages},
            "measured runtime " + path.name,
        )
        if service_config and path.parent.parent.name in ("prefill", "decode"):
            require(cfg["gpus"] == [0] and cfg["graph"] is False, "P/D GPU or graph changed")
    frozen = read(raw / "holdout-r1/meta.json")["sha256"]
    require(
        all(digest(ROOT / k) == v for k, v in frozen.items()),
        "production kernel differs from holdout",
    )
    snapshots = sources()
    controller = "benchmarks/ops/pd.py"
    require(
        digest(ROOT / controller)
        == "32eb6e75aea0c11cb6321c208002c47c180d2b3e82b223a410235565021df33e",
        "PD mixed controller changed",
    )
    for index in range(1, 6):
        cfg = read(raw / f"serial-r{index}/meta.json")
        expected = {k: snapshots["serial"][k] for k in frozen}
        require(
            cfg["sha256"] == expected and cfg["seed"] == 33210 + index, "matched variant drift"
        )
    return dict(
        model_sha256=hw["tp"]["model_sha256"],
        versions=hw["tp"]["versions"],
        frozen=frozen,
        rsag_sources=read(raw / "rsag-verify/meta.json")["sha256"],
        pool_controller={controller: digest(ROOT / controller)},
        pd_sources={k: v for k, v in snapshots.items() if k != "serial"},
        tp_serial_sources=snapshots["serial"],
    )


def direct(raw):
    result = read(raw / "direct.json")
    sizes = [1024 * n for n in READY_KIB]
    require(
        result["all_ranks_verified"]
        and result["native_p2p_atomics"]
        and result["ranks"] == [0, 1, 2, 3]
        and result["trials"] == 9
        and result["skipped"] == []
        and result["custom_bf16_rounding_checked_bytes"] == [16, 4080, *sizes]
        and [x["bytes"] for x in result["results"]] == sizes,
        "incomplete allreduce user entry point",
    )
    for x in result["results"]:
        require(all(x[mode + "_us"] > 0 for mode in ("nccl", *CUSTOM_TP)), "invalid CLI timing")
    return result["results"]


def serial_cli(raw):
    record = read(raw / "serial-cli.json")
    require(
        record["active_ranks"] == [0, 1, 2, 3]
        and record["backend"] == "push-bf16"
        and not record["downgraded"],
        "matched arithmetic CLI backend",
    )
    result = []
    for key, count in sorted(record["host_dispatch"].items()):
        phase, size, kernel, *extra = key.split("/")
        extent = int(size)
        require(count > 0 and phase in ("capture", "eager"), "invalid CLI dispatch")
        if kernel == "fallback":
            require(phase == "eager" and extent > 32768, "unexpected CLI fallback")
            continue
        plan = metrics.expected_plan("push-bf16", extent)
        require(
            kernel == plan.name and extra == [f"{plan.blocks}x{plan.threads}"], "wrong CLI plan"
        )
        result.append(dict(phase=phase, bytes=extent, kernel=kernel, host_calls=count))
    require(
        {r["bytes"] for r in result if r["phase"] == "capture"}
        == {k * 1024 for k in READY_KIB if k <= 16}
        and sum(r["host_calls"] for r in result) == record["calls_per_rank"],
        "matched CLI capture coverage",
    )
    return result


def cli(raw, policy="adaptive", *, batch=None, readback=False):
    filename = "pd-cli.json" if policy == "adaptive" else "pd-cli-" + policy + ".json"
    if batch is not None:
        filename = {112: "pd-cli-batch.json", 224: "pd-cli-tail224.json"}[batch]
    if readback:
        filename = f"pd-cli-current-{policy}.json"
    profile = read(raw / filename)
    require(profile.get("ucx_split_batch_size") == batch, "changed UCX threshold")
    seen = profile.get("observed_ucx")
    if readback:
        expected = dict(split_batch_size=224, num_threads=4)
        require(
            batch == 224 and seen == dict(prefill=expected, decode=expected),
            "UCX worker readback",
        )
    else:
        require(seen is None, "unexpected UCX observation")
    require(
        profile["transfer"] == policy
        and profile["model"] == "Qwen/Qwen3-0.6B"
        and profile["chunks"] > 0
        and profile["pages"] > 4
        and profile["pages"] * 7 * MIB
        == profile["received_bytes"]
        == profile["uncompressed_bytes"],
        "incomplete PD user entry point",
    )
    plans = profile["read_plans"]
    require(
        sum(x["pages"] for x in plans) == profile["pages"]
        and (any(x["reads"] > 1 for x in plans) == (policy != "fused")),
        "unexpected split or byte count",
    )
    for x in plans:
        if policy == "early-tail":
            require(
                profile["explicit_notifs"] == len(plans)
                and all(16 < p["pages"] <= 128 for p in plans),
                "missing explicit release",
            )
        width, window = (
            (x["pages"], 1) if policy == "fused" else expected_read(x["pages"], 7 * MIB, policy)
        )
        require(
            (x["width"], x["window"], x["reads"])
            == (width, window, (x["pages"] + width - 1) // width),
            "PD CLI geometry",
        )
    return [
        dict(
            record=filename,
            transfer=policy,
            ucx_split_batch_size=batch,
            p_threads=seen["prefill"]["num_threads"] if seen else None,
            d_threads=seen["decode"]["num_threads"] if seen else None,
            **plan,
        )
        for plan in plans
    ]


def analyze(raw):
    source = provenance(raw)
    micro = metrics.micro(raw)
    serial = metrics.micro(raw, candidate="push-bf16")
    tables = {
        "tp-checks": metrics.correctness(raw),
        "tp-arithmetic": metrics.arithmetic(raw),
        "tp-serial-checks": metrics.arithmetic(raw, serial=True),
        "tp-serial-rounds": serial,
        "tp-serial": metrics.summarize_micro(serial, "push-bf16"),
        "tp-search": metrics.sweeps(raw),
        "tp-holdout": micro,
        "tp-micro": metrics.summarize_micro(micro),
        "tp-cli-trace": metrics.trace(raw),
        "tp-repeat": repeat_control(raw),
        "tp-cli": direct(raw),
        "tp-serial-cli": serial_cli(raw),
        "tp-ncu": counters.summarize(read(raw / "tp-ncu.json")),
        "pd-deployments": pd_deployments(raw, archive.expected()),
        "pd-cli": cli(raw)
        + cli(raw, "selective")
        + cli(raw, "early-tail")
        + cli(raw, "tail")
        + cli(raw, "tail", batch=112)
        + cli(raw, "tail", batch=224)
        + cli(raw, "fused", batch=224, readback=True)
        + cli(raw, "tail", batch=224, readback=True),
        "pd-search": metrics.kv_network(raw, "peer-window-r1"),
        "pd-network": metrics.kv_network(raw, "peer-policy-r1"),
        "pd-ratios": metrics.kv_network(raw, "peer-split-r1"),
        "pd-tail": metrics.kv_network(raw, "peer-fast-r1"),
        "pd-engine": metrics.kv_network(raw, "peer-engine-r1"),
        "pd-ucx": metrics.pool_thresholds(raw),
    }
    tables["tp-serial-responses"], tables["tp-serial-dispatch"] = matched_rounding(raw)
    tables.update(metrics.two_phase(raw))
    tables.update(service(raw, "tp"))
    tables.update(service(raw, "long", LONG_ROUNDS))
    tables.update(service(raw, "pd"))
    tables.update(service(raw, "confirm", CONFIRM_ROUNDS))
    tables.update(service(raw, "trace", TRACE_ROUNDS))
    tables.update(service(raw, "tail", TAIL_ROUNDS))
    tables.update(service(raw, "pool", POOL_ROUNDS))
    tables.update(service(raw, "mixed", POOL_ROUNDS))
    tables.update(service(raw, "inspect", INSPECT_ROUNDS))
    tables["pd-observation"] = metrics.pd_timeline(raw)
    tables["inspect-observation"] = metrics.pd_timeline(raw, "inspect")
    tables["pool-matched-blocks"] = list(matched_blocks(tables["pool-paired-rounds"]))
    tables["pd-bytes"] = [
        r for check in BYTE_CHECKS.values() for r in metrics.service_bytes(raw, check)
    ]
    return source, tables


def csv_bytes(rows):
    require(bool(rows), "empty results")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        require(list(row) == list(rows[0]), "inconsistent columns")
        writer.writerow(
            {k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()}
        )
    return out.getvalue().encode()


def as_json(data):
    return (
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()


def verify_package(results):
    paths = [
        p
        for p in sorted(results.rglob("*"))
        if p.is_file() and p.name not in {"SHA256SUMS", ".DS_Store"}
    ]
    return "".join(f"{digest(p)}  {p.relative_to(results).as_posix()}\n" for p in paths).encode()


def findings(tables):
    """Summarize only the comparable arms, keeping service and kernel data separate."""
    for label, aggregate, raw in (
        ("push-auto", "tp-micro", "tp-holdout"),
        ("push-bf16 (experiment)", "tp-serial", "tp-serial-rounds"),
    ):
        points = [r for r in tables[raw] if r["kib"] <= 16]
        faster = sum(
            r["delta_vs_best_pct"] < 0 and r["p95_delta_vs_best_pct"] < 0 for r in points
        )
        shifts = [r["delta_vs_best_pct"] for r in tables[aggregate] if r["kib"] <= 16]
        yield (
            f"TP4 {label} 2-16 KiB vs faster FlashInfer   "
            f"median latency {min(shifts):+.2f}% to {max(shifts):+.2f}%   "
            f"median and P95 lower {faster}/{len(points)}"
        )

    for row in tables["long-paired"]:
        if row["arm"] == "push-auto" and row["control"] == "flashinfer":
            yield (
                f"TP4 1024 in / 256 out, concurrency {row['clients']} vs FlashInfer   "
                f"output tok/s {row['out_tok_s_pct']:+.2f}%   "
                f"wins {row['out_tok_s_wins']}/{row['rounds']}"
            )

    yield "1P1D wins by paired block. Pool and mixed use UCX 224 vs stock Fused (default)."
    for stage, mode, ref, cohort in (
        ("pd", "adaptive", "fused", None),
        ("confirm", "selective", "fused", None),
        ("tail", "tail", "fused", None),
        ("pool", "fused", "stock", None),
        ("pool", "tail", "fused", None),
        ("pool", "tail", "stock", None),
        ("mixed", "fused", "stock", "all"),
        ("mixed", "tail", "fused", "all"),
        ("mixed", "fused", "stock", "chat"),
        ("mixed", "tail", "fused", "chat"),
    ):
        rows = [
            r
            for r in tables[stage + "-paired-rounds"]
            if r["arm"] == mode and r["control"] == ref and r.get("cohort") == cohort
        ]
        first = sum(r["ttft_p95_ms_delta"] < 0 for r in rows)
        step = sum(r["tpot_p95_ms_delta"] < 0 for r in rows)
        goodput = sum(r["goodput_delta"] > 0 for r in rows)
        mismatch = sum(r["hash_mismatch"] for r in rows)
        n = sum(r["pairs"] for r in rows)
        group = stage + (" " + cohort if cohort else "")
        yield (
            f"[{group}] {mode} vs {ref}   TTFT P95 {first}/{len(rows)}   "
            f"TPOT P95 {step}/{len(rows)}   goodput {goodput}/{len(rows)}   "
            f"response differences {mismatch}/{n}"
        )


def build(output, check=False, pack_from=None):
    if check and output.resolve() == OUTPUT and not pack_from:
        # A partial replay bundle must still fail the original archive checks.
        if not any((output / f).exists() for f in ("raw.zip", "manifest.json", "SHA256SUMS")):
            from benchmarks.results import operators

            print("Public CSV summary only. Full request and kernel traces are not bundled.")
            for line in operators():
                print(line)
            return
    if check and pack_from:
        raise ValueError("Check is read-only")
    with tempfile.TemporaryDirectory() as temp:
        path = output / "raw.zip"
        if pack_from:
            path = Path(temp) / "raw.zip"
            archive.pack(pack_from, path)
        with archive.unpack(path) as (raw, entries):
            meta, tables = analyze(raw)
            data = {f"summary/{k}.csv": csv_bytes(v) for k, v in tables.items()}
            data["manifest.json"] = as_json(dict(**meta, records=entries))
            data["index.html"] = web.dashboard(raw, tables)
            if pack_from:
                data["raw.zip"] = path.read_bytes()
            for key, content in data.items():
                dest = output / key
                if check:
                    require(dest.read_bytes() == content, "stale report " + key)
                else:
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(content)
    sums = output / "SHA256SUMS"
    if check:
        require(verify_package(output) == sums.read_bytes(), "changed report files")
    else:
        sums.write_bytes(verify_package(output))
    print("VERIFIED", len(entries), "measurement records", len(tables), "tables")
    print(
        "TP matched-rounding response pairs checked",
        sum(x["pairs"] for x in tables["tp-serial-responses"] if x["control"] == "flashinfer"),
    )
    print("PD byte checks including warmups", sum(x["matches"] for x in tables["pd-bytes"]))
    print(
        "TP same-backend replay", sum(x["pairs"] for x in tables["tp-repeat"]), "response pairs"
    )
    for name in ("tp", "long", "pd", "confirm", "trace", "tail", "pool", "mixed", "inspect"):
        rows = tables[name + "-service-rounds"]
        if name == "mixed":
            rows = [x for x in rows if x["cohort"] == "all"]
        print(
            name,
            len(rows),
            "blocks",
            sum(x["n"] for x in rows),
            "diagnostic requests" if name in DIAGNOSTICS else "timed requests",
            sum(x["failed"] for x in rows),
            "failures",
        )
    for line in findings(tables):
        print(line)
    if (output / "index.html").is_file():
        print("Offline dashboard", output / "index.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUTPUT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument(
        "--pack-from", type=Path, help="Local run directory. Read only fixed, sanitized names."
    )
    args = p.parse_args()
    build(args.root, args.check, args.pack_from)


if __name__ == "__main__":
    main()
