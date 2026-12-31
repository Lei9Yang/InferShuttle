"""Six GPUs, two Dynamo endpoints, three LiteLLM policies. One active client group.

One independent TP4 + PD deployment per operator pair and repetition. A second
pass accepts a held-out, open-loop plan derived from the separate PD sweep.
"""

import argparse
import collections
import importlib.metadata
import json
import secrets
import shutil
import time
from pathlib import Path

from infer.children import Services, check_ports
from infer.client import wait_ready
from infer.gateway import proxy_command
from infer.scheduler.telemetry import Collector

from .control import base_options, log, require_name, servers
from .load import PROFILES, STRATEGIES, calibrate, run_point
from .node import TARGETS, settings

PAIRS = {
    "ref": ("native", "graph-nccl"),
    "push": ("native", "graph-push"),
    "fused": ("fused", "graph-nccl"),
    "both": ("fused", "graph-push"),
    "fi": ("native", "graph-flashinfer"),
    "fi-fused": ("fused", "graph-flashinfer"),
}
TRACES = {"load-aware": "decisions.jsonl", "token-aware": "token-decisions.jsonl"}


def portmap(cfg, strategies):
    fields = ["port", "comparison_port", "token_port"]
    return {
        s: cfg["gateway"][k] for s, k in zip(STRATEGIES, fields, strict=True) if s in strategies
    }


def prepare(svc, cfg, ports):
    check_ports(ports.values())
    for t in TARGETS:
        wait_ready(svc, cfg["clusters"][t]["local_port"], cfg["model"]["name"], 55)
    return Collector(cfg, TARGETS, svc.run, record=True)


def start(svc, cfg, ports, collector):
    current = collector.wait(svc, timeout=40)
    if any(len(v["ranks"]) != 1 for v in current.values()):
        raise RuntimeError("Expected one DP rank on each route")
    master = "sk-" + secrets.token_hex(32)
    for s, port in ports.items():
        cmd, env = proxy_command(
            cfg, TARGETS, svc.run, master, checks=False, strategy=s, port=port, trace=True
        )
        for t in TARGETS:
            env[f"DI_API_KEY_{t.upper()}"] = "unused-local"
        svc.add("litellm-" + s, cmd, env)
    for port in ports.values():
        wait_ready(svc, port, cfg["model"]["alias"], 150, token=master)
    return master


def export_trace(src, dst, strategies):
    for s, f in TRACES.items():
        if s in strategies:
            shutil.copyfile(src / f, dst / f)
    with (dst / "samples.jsonl").open("x") as out, (src / "samples.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            for rank in (row.get("sample") or {}).get("ranks", []):
                rank.pop("worker", None)
            print(json.dumps(row, separators=(",", ":")), file=out)


def rotated(seq, shift):
    j = shift % len(seq)
    return seq[j:] + seq[:j]


def matrix(strategies, rnd, cases):
    order = list(enumerate(cases))
    if rnd % 2 == 0:
        order.reverse()
    for idx, case in order:
        for s in rotated(strategies, rnd + idx - 1):
            # Counterbalance prefix IDs while keeping the exact same query per
            # operator pair. The sequence number lies in the first KV page.
            prefix = (strategies.index(s) + rnd - 1) % len(strategies)
            base = 200000000 + rnd * 10000000 + idx * 100000 + prefix * 10000
            yield s, base, case


def test(args, cfg, nodes, where, pair, rnd, cases, strategies):
    ports = portmap(cfg, strategies)
    model = cfg["model"]["alias"]
    meta = dict(
        pair=pair,
        round=rnd,
        arms=PAIRS[pair],
        cases=cases,
        strategies=strategies,
        weights={k: cfg["clusters"][k]["weight"] for k in TARGETS},
        litellm=importlib.metadata.version("litellm"),
        opts={k: cfg[k] for k in ("scheduler", "token_aware")},
        count=args.count,
        arrival="open" if args.confirm else "closed",
        gateway_retries=0,
        health_checks=False,
    )
    (where / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    with Services("p1-proxy") as svc, prepare(svc, cfg, ports) as collector:
        master = start(svc, cfg, ports, collector)
        cap = {}
        for i, s in enumerate(strategies):
            out = where / s
            out.mkdir()
            cap[s] = calibrate(
                ports[s], model, master, 885000000 + i * 1000, 8192 if args.confirm else 1024, out
            )
        if len(set(cap.values())) != 1:
            raise RuntimeError("Different prompt lengths across routes")
        for node in nodes.values():
            node.call("snapshot", label="warm")
        for s, base, case in matrix(strategies, rnd, cases):
            collector.wait(svc, timeout=20)
            if any(node.proc.poll() is not None for node in nodes.values()):
                raise RuntimeError("Controller lost node")
            h, rows = run_point(
                where / s,
                ports[s],
                model,
                case["profile"],
                rnd,
                base,
                cap[s],
                args.count,
                clients=case.get("clients"),
                rate=case.get("rate"),
                token=master,
                service=svc,
            )
            routes = collections.Counter(r.get("deployment", "failed") for r in rows)
            log(
                "BLOCK",
                where.name,
                s,
                case,
                h["successful"],
                round(h["seconds"], 3),
                dict(routes),
            )
            time.sleep(1)
    export_trace(svc.run, where, strategies)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base_options(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", default="1,2,3")
    p.add_argument("--pairs", default="ref,push,both,fused")
    p.add_argument("--strategies", default=",".join(STRATEGIES))
    p.add_argument("--clients", default="4,16")
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--confirm", type=Path, help="JSON list of held-out {profile,rate} cases")
    args = p.parse_args()
    hosts = json.loads(args.hosts.read_text())
    pairs = args.pairs.split(",")
    strategies = args.strategies.split(",")
    rounds = list(map(int, args.rounds.split(",")))
    if (
        set(pairs) - set(PAIRS)
        or set(strategies) - set(STRATEGIES)
        or not 1 <= min(rounds) <= max(rounds) < 50
    ):
        p.error("Invalid design")
    if not 8 <= args.count <= 512 or args.count % 8:
        p.error("Request count must be a multiple of eight in [8,512]")
    if args.confirm:
        cases = json.loads(args.confirm.read_text())
        if not cases or any(
            c["profile"] not in PROFILES or not 0 < c["rate"] <= 1000 for c in cases
        ):
            p.error("Invalid confirmation plan")
    else:
        cases = [dict(profile="gateway", clients=int(v)) for v in args.clients.split(",")]
        if any(not 1 <= c["clients"] <= 64 for c in cases):
            p.error("Concurrency must be in [1,64]")
    purpose = "confirm" if args.confirm else "joint"
    cfg = settings(purpose)
    for rnd in rounds:
        order = pairs[::-1] if rnd % 2 == 0 else rotated(pairs, rnd - 1)
        for pair in order:
            run = require_name(f"{args.run}-{pair}-{rnd}")
            folder = args.out / run
            folder.mkdir(parents=True)
            with servers(hosts, args, purpose, run, *PAIRS[pair]) as nodes:
                test(args, cfg, nodes, folder, pair, rnd, cases, strategies)
            (folder / "complete.json").write_text(json.dumps({"verified": True}) + "\n")
    log("COMPLETE", purpose)


if __name__ == "__main__":
    main()
