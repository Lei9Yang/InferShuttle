"""Observe an externally induced worker loss in a disposable two-node test cluster.

The harness never issues a host, Node or VM mutation. See deploy/e2e/README.md.
"""

import argparse
import ipaddress
import json
import select
import subprocess
import time
from collections import Counter
from pathlib import Path

if __package__:
    from .cluster import ROOT, Lab, eventually, pod, require, run
else:
    from cluster import ROOT, Lab, eventually, pod, require, run


ROUTES = {"service": (160, 0.5, 0), "direct": (40, 2, 0.125), "proxy": (160, 0.5, 0.25)}


def route_result(name, rows, b):
    count, interval, offset = ROUTES[name]
    require(len(rows) == count, "missing planned " + name + " requests")
    for i, (start, end, key, instance, status) in enumerate(rows):
        require(key == f"{name}-{i}" and end >= start, "invalid logical request")
        require(abs(start - i * interval - offset) < 0.25, "load generator fell behind")
        require(status != "ok" or key in b, "successful response without a backend receipt")
        require(status != "ok" or instance in ("survivor", "worker"), "missing instance")
    failures = [r for r in rows if r[-1] != "ok"]
    tail = len(rows) - rows.index(failures[-1]) - 1 if failures else len(rows)
    return {
        "outcomes": dict(Counter(row[-1] for row in rows)),
        "slowest_success_ms": max(
            (round(1000 * (t1 - t0)) for t0, t1, _, _, result in rows if result == "ok"),
            default=None,
        ),
        "errors_per_10s": [
            sum(begin <= r[0] < begin + 10 for r in failures) for begin in range(0, 80, 10)
        ],
        "executed": sum(k.startswith(name + "-") for k in b),
        "failed_but_executed": sum(row[2] in b for row in failures),
        "served_by": dict(Counter(row[-2] for row in rows if row[-1] == "ok")),
        "last_failed_send_s": failures[-1][0] if failures else None,
        "last_failure_observed_s": max((r[1] for r in failures), default=None),
        "final_success_run": tail,
    }


def summarize(sample, proxy=False):
    require(
        sample["held"] in ("incomplete", "timeout_body", "transport_body"),
        "no stream interruption",
    )
    require(sample["held_end"] > 0 and 0 < sample["unreachable"] < 15, "missing live fault")
    require(sample["released"] is not None and sample["released"] > 0, "lease not returned")
    require(sample["attempts"]["a"] == {"held": 1}, "drained pool replayed or dispatched")
    b = sample["attempts"]["b"]
    require(all(n == 1 for n in b.values()), "duplicated generation")
    labels = {row[2] for row in sample["rows"]}
    require({"control", "worker"} <= b.keys() <= labels | {"control", "worker"}, "wrong receipts")
    names = ("service", "direct", "proxy") if proxy else ("service", "direct")
    require(len(sample["rows"]) == sum(ROUTES[name][0] for name in names), "wrong plan")
    return {
        "worker_unreachable_s": sample["unreachable"],
        "held_stream": sample["held"],
        "held_end_s": sample["held_end"],
        "held_attempts": 1,
        "held_slot_free_s": round(sample["released"], 2),
        **{
            name: route_result(
                name, [r for r in sample["rows"] if r[2].startswith(name + "-")], b
            )
            for name in names
        },
    }


def ready(node):
    return any(
        c["type"] == "Ready" and c["status"] == "True" for c in node["status"]["conditions"]
    )


def check_tail(rows, cutoff, name):
    after = [r for r in rows if r[2].startswith(name + "-") and r[0] > cutoff]
    require(
        len(after) >= 20 and all(r[-2:] == ["survivor", "ok"] for r in after),
        name + " did not stabilize after endpoint withdrawal",
    )


def placement(nodes, worker):
    by_name = {item["metadata"]["name"]: item for item in nodes}
    require(len(by_name) == 2 and worker in by_name, "expected two test nodes including worker")
    require(all(map(ready, nodes)), "both nodes must initially be Ready")
    survivor = next(name for name in by_name if name != worker)
    labels = by_name[worker]["metadata"]["labels"]
    for role in ("control-plane", "master", "etcd"):
        require(f"node-role.kubernetes.io/{role}" not in labels, "not a standalone worker")
    host = by_name[survivor]["metadata"]["labels"]["kubernetes.io/hostname"]
    require(host and labels["kubernetes.io/hostname"] != host, "need distinct hostnames")
    return survivor, host


class LossLab(Lab):
    def __init__(self, args):
        super().__init__(args)
        self.worker = args.worker
        nodes = self.get("nodes")["items"]
        self.survivor, self.hostname = placement(nodes, self.worker)
        self.boot = {n["metadata"]["name"]: n["status"]["nodeInfo"]["bootID"] for n in nodes}
        self.proxy = args.haproxy_image
        self.fallback = args.connect_fallback
        if args.prefer_same_node:
            self.values["service"] = {"trafficDistribution": "PreferSameNode"}

    def get(self, *args):
        return json.loads(run([*self.k, "get", *args, "-o", "json"], timeout=8))

    def create(self, obj):
        if obj["kind"] == "ConfigMap" and obj["metadata"]["name"] == "fixtures":
            obj["data"]["loss_probe.py"] = Path(__file__).with_name("loss_probe.py").read_text()
        if obj["kind"] == "Pod":
            # Keep the client, coordinator and both model fixtures on the survivor.
            obj["spec"]["nodeSelector"] = {"kubernetes.io/hostname": self.hostname}
            if obj["metadata"]["name"].startswith("pool-"):
                obj["spec"]["containers"][0]["command"][1] = "/fixture/loss_probe.py"
        return super().create(obj)

    def start_proxy(self, ips):
        # Static endpoints only for this timed comparison. The worker can receive
        # a different Pod IP after rejoin, which is verified separately via Service.
        cfg = (
            (ROOT / "deploy/edge/haproxy.cfg")
            .read_text()
            .replace("127.0.0.1:14800", "0.0.0.0:14800")
        )
        for index, node in enumerate((self.survivor, self.worker)):
            address = ipaddress.IPv4Address(ips[node])
            cfg = cfg.replace(f"127.0.0.1:1400{index}", f"{address}:14000")
        self.create(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "proxy"},
                "data": {"haproxy.cfg": cfg},
            }
        )
        fixture = pod("proxy", self.proxy, ["haproxy", "-db", "-f", "/fixture/haproxy.cfg"])
        if self.fallback:
            fixture["spec"]["containers"][0]["env"].append(
                {"name": "DI_CONNECT_FALLBACK", "value": "1"}
            )
        fixture["spec"]["volumes"][0]["configMap"]["name"] = "proxy"
        self.create(fixture)
        run([*self.k, "wait", "pod/proxy", "--for=condition=Ready", "--timeout=45s"])
        return self.get("pod", "proxy")["status"]["podIP"]

    def endpoints(self):
        slices = self.get("endpointslices", "-l", "kubernetes.io/service-name=shuttle")
        return {
            peer["nodeName"]
            for item in slices["items"]
            for peer in item["endpoints"]
            if peer["conditions"].get("ready") is True
        }

    def locality(self, ips, service_ip):
        local = next(
            p["metadata"]["name"]
            for p in self.gateway_pods()
            if p["spec"]["nodeName"] == self.survivor
        )
        admin = [*self.k, "exec", local, "--", "./di", "admin"]
        reads = [
            *self.k,
            "exec",
            "client",
            "--",
            "python",
            "/fixture/loss_probe.py",
            "placement",
            service_ip,
            ips[self.survivor],
            ips[self.worker],
        ]
        run([*admin, "drain", "--wait", "10"])
        try:
            eventually(lambda: self.endpoints() == {self.worker}, "remote-only endpoint")
            eventually(lambda: json.loads(run(reads)) == {"worker": 12}, "remote fallback")
        finally:
            run([*admin, "resume"])
        eventually(lambda: self.endpoints() == {self.survivor, self.worker}, "both gateways")
        eventually(lambda: json.loads(run(reads)) == {"survivor": 12}, "same-node preference")
        print("PASS  local drain used the remote gateway, then same-node traffic returned")

    def observe(self, proc):
        require(select.select([proc.stdout], [], [], 35)[0], "test client startup timeout")
        line = proc.stdout.readline()
        require(line.startswith("ARMED "), "client failed before fault marker")
        # Client and runner should share a clock. All client latencies are monotonic.
        offset = time.time() - float(line.split()[1])
        require(abs(offset) < 1, "runner and client clocks not aligned")
        start = time.monotonic() - offset
        print("ARMED  awaiting external test worker loss", flush=True)
        observations = {"ready_endpoints": []}
        previous = None
        while proc.poll() is None and time.monotonic() - start < 95:
            if not ready(self.get("node", self.worker)):
                observations.setdefault("node_not_ready_s", round(time.monotonic() - start, 2))
            current = self.endpoints()
            if current != previous:
                observations["ready_endpoints"].append(
                    {
                        "t": round(time.monotonic() - start, 2),
                        "survivor": self.survivor in current,
                        "worker": self.worker in current,
                    }
                )
                previous = current
            if current == {self.survivor}:
                observations.setdefault(
                    "endpoint_withdrawn_s", round(time.monotonic() - start, 2)
                )
            if select.select([proc.stdout], [], [], 0.5)[0]:
                break
        data, _ = proc.communicate(timeout=max(5, 100 - (time.monotonic() - start)))
        require(not proc.returncode, "test client failed")
        return observations, json.loads(data)

    def check(self):
        self.fixtures()
        self.install(bootstrap=True)
        self.members()
        expected = {self.survivor, self.worker}
        eventually(lambda: self.endpoints() == expected, "both ready endpoints")
        ips = {p["spec"]["nodeName"]: p["status"]["podIP"] for p in self.gateway_pods()}
        service_ip = self.get("service", "shuttle")["spec"]["clusterIP"]
        if self.values.get("service", {}).get("trafficDistribution"):
            self.locality(ips, service_ip)
        cmd = [
            *self.k,
            "exec",
            "client",
            "--",
            "python",
            "-u",
            "/fixture/loss_probe.py",
            ips[self.survivor],
            ips[self.worker],
            service_ip,
            *([self.start_proxy(ips)] if self.proxy else []),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            try:
                observations, data = self.observe(proc)
            finally:
                if proc.poll() is None:
                    proc.kill()
                print("RECOVER  return the disposable worker to service", flush=True)
        summary = summarize(data, bool(self.proxy))
        context = {
            "traffic_distribution": self.values.get("service", {}).get("trafficDistribution"),
            "connect_fallback": self.fallback,
        }
        print(json.dumps(summary | observations | context, sort_keys=True), flush=True)
        require(
            "node_not_ready_s" in observations and "endpoint_withdrawn_s" in observations,
            "no worker/EndpointSlice loss observed",
        )
        eventually(lambda: ready(self.get("node", self.worker)), "worker rejoin", 150)
        eventually(lambda: self.endpoints() == expected, "both endpoints after rejoin", 100)
        for name in expected:
            current = self.get("node", name)["status"]["nodeInfo"]["bootID"]
            require(
                current
                and self.boot[name]
                and (self.boot[name] != current) == (name == self.worker),
                "boot identities did not confirm isolated worker restart",
            )
        for host in self.members():
            state = self.probe(host, "status")
            require(state["revision"] == data["revision"], "revision changed on rejoin")
            require(state["pools"]["a"]["draining"], "maintenance was lost")
            answer = self.probe(host, "chat")
            require(
                answer.get("complete") and answer.get("pool") == "b", "drain ignored on rejoin"
            )
        print("PASS  worker reboot confirmed, stream not replayed, slot cleared, drain retained")
        require(summary["direct"]["served_by"] == {"survivor": 40}, "direct control failed")
        for name in ("service", "proxy"):
            if name in summary:
                check_tail(data["rows"], observations["endpoint_withdrawn_s"], name)
        print("PASS  every request after withdrawal completed on the survivor")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--worker", required=True, help="dedicated, disposable worker Node")
    parser.add_argument("--isolated-test", action="store_true", required=True)
    parser.add_argument("--image", default="localhost/infershuttle:dev")
    parser.add_argument("--redis-image", default="localhost/lab-redis:7.4")
    parser.add_argument(
        "--prefer-same-node", action="store_true", help="configure Service locality"
    )
    parser.add_argument(
        "--haproxy-image", help="local HAProxy 3.2 image for an active health check comparison"
    )
    parser.add_argument(
        "--connect-fallback",
        action="store_true",
        help="try a peer once if no request could be sent",
    )
    parser.set_defaults(spread=True)
    args = parser.parse_args()
    if args.connect_fallback and not args.haproxy_image:
        parser.error("--connect-fallback requires --haproxy-image")
    LossLab(args).execute()
