"""Keep deployment evidence from project CLI logs, excluding local paths, ids and text."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from benchmarks.p1.stats import read, require

KERNEL = (
    "select deviceId gpu,coalesce(graphNodeId,0)!=0 graph,gridX blocks,blockX threads,"
    "registersPerThread registers,count(*) launches from CUPTI_ACTIVITY_KIND_KERNEL "
    "join StringIds s on s.id=shortName where s.value='push_ready4' group by 1,2,3,4,5 "
    "order by 1,2,3,4"
)
NCCL = (
    "select deviceId gpu,coalesce(graphNodeId,0)!=0 graph,s.value kernel,count(*) launches "
    "from CUPTI_ACTIVITY_KIND_KERNEL join StringIds s on s.id=shortName where s.value "
    "LIKE 'ncclDevKernel_AllReduce_Sum_%' group by 1,2,3 order by 1,2,3"
)


def item(log, field):
    values = []
    decoder = json.JSONDecoder()
    for offset in [i for i, c in enumerate(log) if c == "{" and (i == 0 or log[i - 1] == "\n")]:
        try:
            record, _ = decoder.raw_decode(log, offset)
        except ValueError:
            continue
        if field in record:
            values.append(record)
    require(len(values) == 1, "missing or duplicate CLI result for " + field)
    return values[0]


def extract(args):
    log = args.log.read_text(errors="replace")
    if args.mode == "pd":
        d = item(log, "received_bytes")
        result = {
            k: d[k]
            for k in (
                "received_bytes",
                "ttft_ms",
                "chunks",
                "model",
                "transfer",
                "pages",
                "uncompressed_bytes",
                "read_plans",
            )
        }
        for key in ("explicit_notifs", "ucx_split_batch_size", "observed_ucx"):
            if key in d:
                result[key] = d[key]
        return result
    if args.mode == "direct":
        d = item(log, "all_ranks_verified")
        return {
            k: d[k]
            for k in (
                "all_ranks_verified",
                "custom_bf16_rounding_checked_bytes",
                "native_p2p_atomics",
                "skipped",
                "ranks",
                "trials",
                "results",
            )
        }
    w = item(log, "host_dispatch")
    s = item(log, "non_stream")
    require(
        args.sqlite and args.capture and args.nsys_version,
        "need nsys export, version and capture",
    )
    with closing(
        sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row

        def rows(query):
            return [dict(v) for v in db.execute(query)]

        return dict(
            kernel="push_ready4",
            short_name=True,
            sql=KERNEL,
            trace=rows(KERNEL),
            nsys=args.nsys_version,
            served=s["model"],
            stream_chunks=s["stream"]["chunks"],
            same_answer=s["non_stream"]["text"] == s["stream"]["text"],
            worker={
                k: w[k]
                for k in (
                    "backend",
                    "active_ranks",
                    "calls_per_rank",
                    "host_dispatch",
                    "downgraded",
                )
            },
            capture_sha256=hashlib.sha256(args.capture.read_bytes()).hexdigest(),
            fallback_sql=NCCL,
            nccl=rows(NCCL),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("tp", "pd", "direct"))
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--sqlite", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--nsys-version")
    args = p.parse_args()
    result = extract(args)
    if args.check:
        require(result == read(args.out), "different CLI evidence")
    else:
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print("VERIFIED", args.mode, args.out.name)


if __name__ == "__main__":
    main()
