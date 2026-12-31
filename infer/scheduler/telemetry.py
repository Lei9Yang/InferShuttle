"""Poll the project's forwarded vLLM metrics outside LiteLLM's request loop."""

import http.client
import json
import math
import threading
import time
from contextlib import closing

from ..config import LOOPBACK

GAUGES = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv",
}


def parse_workers(text, model, namespace):
    """Require all three measurements from the same model, worker and DP rank."""
    from prometheus_client.parser import text_string_to_metric_families

    # Bound parser CPU even on servers exposing many histogram buckets.
    selected = "\n".join(line for line in text.splitlines() if line.startswith(tuple(GAUGES)))
    rows = {}
    for family in text_string_to_metric_families(selected):
        for s in family.samples:
            field = GAUGES.get(s.name)
            labels = s.labels
            if not field or labels.get("dynamo_namespace", namespace) != namespace:
                continue
            if labels.get("model_name", labels.get("model")) != model:
                continue
            rank = labels.get("engine")
            if rank is None or not rank.isdecimal():
                raise ValueError("Missing engine rank")
            key = (labels.get("worker_id", "local"), int(rank))
            row = rows.setdefault(key, {})
            value = float(s.value)
            if field in row or not math.isfinite(value) or value < 0:
                raise ValueError("Duplicate or invalid worker measurement")
            if field == "kv" and value > 1 or field != "kv" and not value.is_integer():
                raise ValueError("Worker measurement outside expected range")
            row[field] = value if field == "kv" else int(value)
    if not rows or any(len(row) != len(GAUGES) for row in rows.values()):
        raise ValueError("Missing or incomplete vLLM metrics for model/namespace")
    return [{"worker": wid, "engine": rank, **row} for (wid, rank), row in sorted(rows.items())]


def sample(cfg, target, connection):
    start = time.monotonic()
    connection.request("GET", "/metrics")
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"Worker metrics HTTP {response.status}")
    raw = response.read().decode()
    ranks = parse_workers(raw, cfg["model"]["name"], "di-" + target)
    return {"at": start, "scrape_ms": round(1000 * (time.monotonic() - start), 2), "ranks": ranks}


def fresh(record, now, max_age):
    return bool(record and record.get("ranks") and 0 <= now - record["at"] <= max_age)


class Collector:
    """One independent poller per host. Shares small atomic snapshots with local proxies."""

    def __init__(self, cfg, targets, folder, *, record=False):
        self.cfg = cfg
        self.targets = targets
        self.path = folder / "load.json"
        self.history = folder / "samples.jsonl" if record else None
        self.state = {}
        self.errors = {}
        self.stop = threading.Event()
        self.threads = []
        self.lock = threading.Lock()

    def publish(self, name, record, error):
        with self.lock:
            if record:
                self.state[name] = record
                self.errors.pop(name, None)
            else:
                self.errors[name] = error
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state))
            tmp.replace(self.path)
            if self.history:
                with self.history.open("a") as out:
                    print(
                        json.dumps(
                            {
                                "deployment": name,
                                "time": time.monotonic(),
                                "error": error,
                                "sample": record,
                            }
                        ),
                        file=out,
                    )

    def poll(self, target):
        port = self.cfg["clusters"][target]["metrics_port"]
        timeout = self.cfg["scheduler"]["timeout_seconds"]
        with closing(http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)) as connection:
            self._repeat(target, connection)

    def _repeat(self, target, connection):
        previous = None
        while not self.stop.is_set():
            begin = time.monotonic()
            try:
                record = sample(self.cfg, target, connection)
                error = None
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                connection.close()
                record, error = None, type(exc).__name__
            self.publish("cluster-" + target, record, error)
            if previous != error:
                print(f"  Metrics {target}: {error or 'recovered'}", flush=True)
                previous = error
            self.stop.wait(
                max(0.01, self.cfg["scheduler"]["poll_seconds"] - (time.monotonic() - begin))
            )

    def current(self):
        now = time.monotonic()
        with self.lock:
            return {
                key: row
                for key, row in self.state.items()
                if fresh(row, now, self.cfg["scheduler"]["stale_seconds"])
            }

    def wait(self, services, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            services.check()
            samples = self.current()
            if len(samples) == len(self.targets):
                return samples
            time.sleep(0.1)
        raise TimeoutError(
            f"Waiting for metrics on forwarded worker ports. Errors: {self.errors}"
        )

    def __enter__(self):
        for name in self.targets:
            t = threading.Thread(
                target=self.poll, args=(name,), daemon=True, name="metrics-" + name
            )
            t.start()
            self.threads.append(t)
        return self

    def __exit__(self, *_):
        self.stop.set()
        for t in self.threads:
            t.join(self.cfg["scheduler"]["timeout_seconds"] + 1)
