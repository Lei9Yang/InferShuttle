"""Transport evidence for isolated two-rank runs. No engine imports."""

import time

from benchmarks.agent_kv.http_trial import issue_sse
from infer.client import request
from infer.kvcheck import LABEL, METRIC

OPS = ("source_write", "remote_deliver", "errors")


def counters(text, worker, *, breakdown=False):
    """Keep the selected Dynamo worker and both directions. Never sum different workers."""
    fields_to_count = (*OPS, "partial", "failed") if breakdown else OPS
    counts = [{op: 0 for op in fields_to_count} for _ in range(2)]
    for line in text.splitlines():
        if not (m := METRIC.match(line)):
            continue
        metric, fields, value = m.groups()
        labels = dict(LABEL.findall(fields))
        if labels.get("worker_id", "").lstrip("0") != format(int(worker), "x"):
            continue
        rank = labels.get("engine")
        if rank not in ("0", "1"):
            raise ValueError("Expected exactly two engines on this worker")
        op = labels.get("operation")
        entry = counts[int(rank)]
        if metric == "transfer_blocks_total" and op in OPS[:2]:
            entry[op] += int(float(value))
        if metric == "duration_seconds_count" and labels.get("result") in ("partial", "failed"):
            entry["errors"] += int(float(value))
            if breakdown:
                entry[labels["result"]] += int(float(value))
    return counts


def diff(before, after):
    return [{op: b[op] - a[op] for op in OPS} for a, b in zip(before, after, strict=True)]


def reconciled(delta):
    return len(delta) == 2 and all(
        d["errors"] == 0
        and d["source_write"] >= 0
        and d["source_write"] == delta[1 - i]["remote_deliver"]
        for i, d in enumerate(delta)
    )


class Endpoint:
    def __init__(self, cfg, name, *, gateway=None, breakdown=False):
        self.breakdown = breakdown
        self.node = cfg["clusters"][name]
        self.model = cfg["model"]["name"]
        self.proxy = gateway
        probe = request(
            self.node["port"],
            "/v1/completions",
            dict(
                model=self.model,
                prompt="one short worker discovery probe",
                max_tokens=2,
                nvext={"extra_fields": ["worker_id"]},
            ),
            timeout=120,
        )
        self.worker = str(probe["nvext"]["worker_id"]["decode_worker_id"])

    def metrics(self):
        return counters(
            request(self.node["metrics_port"], "/metrics", raw=True),
            self.worker,
            breakdown=self.breakdown,
        )

    def send(self, ticket, rank, messages, limit, returned):
        pin = {}
        if rank is not None:
            pin = {"x-dynamo-worker-instance-id": self.worker, "x-dynamo-dp-rank": str(rank)}
        if self.proxy:
            opts = ticket.options
            body = opts["extra_body"]
            options = {
                **opts,
                "extra_body": {**body, "extra_headers": {**body["extra_headers"], **pin}},
            }
            return issue_sse(
                self.proxy["port"],
                self.proxy["model"],
                ticket.request,
                options,
                messages,
                limit,
                returned,
                token=self.proxy["token"],
                expected=self.proxy["deployment"],
            )[0]
        body, headers = ticket.direct()
        options = {"extra_body": body, "extra_headers": {**headers, **pin}}
        return issue_sse(
            self.node["port"], self.model, ticket.request, options, messages, limit, returned
        )[0]


def stable(api, *, owner=None, pending=0, active=0, allow_other=False, timeout=6):
    """Wait for actual per-rank releases. A successful cancel RPC only enqueues them."""
    expected = [int(owner == i) for i in range(2)]
    end = time.monotonic() + timeout
    while True:
        result = api.health()
        ranks = result["ranks"]
        if all(r["reachable"] for r in ranks):
            if (
                result["pending"] == pending
                and result["sessions"] == active
                and result["revoking"] == 0
                and all(r["writing"] == 0 for r in ranks)
                and (allow_other or [r["leases"] for r in ranks] == expected)
            ):
                return dict(
                    leases=[r["leases"] for r in ranks],
                    releases=[r["releases"] for r in ranks],
                    renewals=[r["renewals"] for r in ranks],
                    pending=result["pending"],
                    revoking=result["revoking"],
                    sessions=result["sessions"],
                )
        if time.monotonic() > end:
            raise TimeoutError(f"Unsettled replicas, expected {expected}, got {result}")
        time.sleep(0.025)
