"""Check a controlled DP0 -> DP1 handoff, not just a prefix-cache hit."""

import re
import time
import uuid

from .client import request

METRIC = re.compile(r"^vllm:kvcr_(transfer_blocks_total|duration_seconds_count)\{(.+)\}\s+(\S+)")
LABEL = re.compile(r'(\w+)="([^"]*)"')


def counters(text, worker=None):
    """Only count writes on the source and deliveries on the selected destination."""
    totals = {"source_write": 0, "remote_deliver": 0, "errors": 0}
    ranks = {"source_write": "0", "remote_deliver": "1"}
    for line in text.splitlines():
        if match := METRIC.match(line):
            metric, fields, value = match.groups()
            labels = dict(LABEL.findall(fields))
            if worker is not None and labels.get("worker_id", "").lstrip("0") != format(
                int(worker), "x"
            ):
                continue
            op = labels.get("operation")
            if (
                metric == "transfer_blocks_total"
                and op in ranks
                and labels.get("engine") == ranks[op]
            ):
                totals[op] += int(float(value))
            elif metric == "duration_seconds_count" and labels.get("result") in {
                "failed",
                "partial",
            }:
                totals["errors"] += int(float(value))
    return totals


def verify_transfer(cfg, key):
    node = cfg["clusters"][key]
    model = cfg["model"]["name"]
    uid = uuid.uuid4().hex

    def complete(prompt, headers=None):
        body = {
            "model": model,
            "prompt": prompt,
            "max_tokens": 8,
            "temperature": 0,
            "nvext": {"extra_fields": ["worker_id"]},
        }
        return request(node["port"], "/v1/completions", body, headers=headers, timeout=120)

    def metrics():
        return counters(request(node["metrics_port"], "/metrics", raw=True), worker)

    worker = str(complete("probe " + uid)["nvext"]["worker_id"]["decode_worker_id"])
    before = metrics()
    # Unique prefix prevents a previous run's GPU-local hit from satisfying this check.
    prompt = uuid.uuid4().hex + (" some cached input data" * 128)
    outputs = []
    cached = []
    for rank in (0, 1):
        reply = complete(
            prompt, {"x-dynamo-worker-instance-id": worker, "x-dynamo-dp-rank": str(rank)}
        )
        served = reply["nvext"]["worker_id"]
        if str(served["decode_worker_id"]) != worker or int(served["decode_dp_rank"]) != rank:
            raise RuntimeError(f"Pinning failed for DP rank {rank}: {served}")
        outputs.append(reply["choices"][0]["text"])
        details = (reply.get("usage") or {}).get("prompt_tokens_details") or {}
        cached.append(details.get("cached_tokens", 0))
        if rank == 0:
            # Allow host offload and ZMQ cache events to reach the router.
            time.sleep(15)
    after = metrics()
    diff = {name: value - before[name] for name, value in after.items()}
    result = {
        "worker": worker,
        "source_rank": 0,
        "target_rank": 1,
        "matching_output": outputs[0] == outputs[1],
        "cached_tokens": {"source": cached[0], "target": cached[1]},
        "block_size": cfg["model"]["block_size"],
        "delta": diff,
    }
    if not (
        diff["remote_deliver"] > 0
        and diff["remote_deliver"] == diff["source_write"]
        and diff["errors"] == 0
        and cached[0] == 0
        and cached[1] == diff["remote_deliver"] * cfg["model"]["block_size"]
        and result["matching_output"]
    ):
        raise RuntimeError(f"KVCR handoff not verified: {result}")
    return result
