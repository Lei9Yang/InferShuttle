"""Helm acceptance on a disposable cluster with locally imported images and no GPU.

Writes are confined to newly created random namespaces and their Namespace objects.
Neither service credentials nor image registry credentials are command-line arguments.
"""

import argparse
import json
import secrets
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "shuttle"
AUTH = "infershuttle-credentials"
APP = "app.kubernetes.io/instance=" + RELEASE
EDGE = "di-edge-lab"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, data=None, timeout=200):
    stdin = None if data is None else json.dumps(data)
    proc = subprocess.run(command, input=stdin, text=True, capture_output=True, timeout=timeout)
    if proc.returncode:
        # Never print objects sent to kubectl create, especially Secret validation errors.
        reason = (
            "manifest rejected" if data and data.get("kind") == "Secret" else proc.stderr[-800:]
        )
        raise RuntimeError(f"{command[0]} exited {proc.returncode}: {reason}")
    return proc.stdout


def eventually(check, description, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(0.4)
    raise RuntimeError("Timed out waiting for " + description)


def pod(name, image, command, *, keys=(), redis=False):
    mount = "redis" if redis else "fixtures"
    source = {"secret": {"secretName": "redis"}} if redis else {"configMap": {"name": mount}}
    security = {
        "runAsNonRoot": True,
        "runAsUser": 10001,
        "runAsGroup": 10001,
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    container = {
        "name": name,
        "image": image,
        "imagePullPolicy": "Never",
        "command": command,
        "securityContext": {
            "readOnlyRootFilesystem": True,
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
        "env": [
            {"name": key, "valueFrom": {"secretKeyRef": {"name": AUTH, "key": key}}}
            for key in keys
        ],
        "volumeMounts": [{"name": mount, "mountPath": "/fixture", "readOnly": True}],
        "resources": {
            "requests": {"cpu": "20m", "memory": "32Mi"},
            "limits": {"cpu": "500m", "memory": "128Mi"},
        },
    }
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "labels": {"fixture": name}},
        "spec": {
            "automountServiceAccountToken": False,
            "terminationGracePeriodSeconds": 4,
            "securityContext": security,
            "enableServiceLinks": False,
            "containers": [container],
            "volumes": [{"name": mount, **source}],
        },
    }


def service(name, port):
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": name},
        "spec": {"selector": {"fixture": name}, "ports": [{"port": port}]},
    }


class Lab:
    def __init__(self, args):
        self.ns = "infer-check-" + secrets.token_hex(6)
        self.k = ["kubectl", "--context", args.context, "-n", self.ns]
        self.h = ["helm", "--kube-context", args.context, "-n", self.ns]
        self.image, self.redis = args.image, args.redis_image
        self.hpa = getattr(args, "hpa", False)
        self.spread = getattr(args, "spread", False)
        self.isolate = getattr(args, "network_policy", False)
        self.edge = getattr(args, "edge", False)
        self.hostname = self.ns + ".example.invalid"
        repo, tag = self.image.rsplit(":", 1)
        self.values = {
            "image": {"repository": repo, "tag": tag, "pullPolicy": "Never"},
            "replicaCount": 2,
            "networkPolicy": {"enabled": True, "allowedNamespaces": [self.ns]},
            "gateway": {
                "server": {
                    "probe_interval_s": 0.3,
                    "probe_timeout_s": 1,
                    "redis_url_env": "INFER_REDIS_URL",
                    "shared_pools": True,
                    "redis_namespace": self.ns,
                    "redis_lease_s": 4,
                    "redis_registration": "join",
                },
                "tenants": [
                    {"id": "default", "key_env": "INFER_API_KEY", "models": ["chat"]},
                    {
                        "id": "pilot",
                        "key_env": "INFER_PILOT_OLD",
                        "models": ["chat"],
                        "max_concurrency": 1,
                    },
                ],
                "operators": [
                    {"id": "observer", "role": "viewer", "key_env": "INFER_VIEWER_KEY"},
                    {
                        "id": "oncall-a",
                        "role": "maintainer",
                        "key_env": "INFER_MAINTAINER_KEY",
                        "pools": ["a"],
                    },
                ],
                "pools": [
                    {
                        "id": name,
                        "version": "gen-1",
                        "upstream_model": "demo",
                        "model": "chat",
                        "base_url": f"http://pool-{name}:8000/v1",
                        "slots": 1,
                    }
                    for name in ("a", "b")
                ],
            },
        }
        if self.spread:
            self.values["topologySpread"] = {"enabled": True}

    def create(self, obj):
        return run([*self.k, "create", "-f", "-", "-o", "jsonpath={.metadata.uid}"], obj)

    def edge_fixtures(self):
        """Use the private test controller's ClusterIP and a unique, temporary TLS identity."""
        service_info = json.loads(
            run([*self.k[:-1], EDGE, "get", "service", EDGE + "-traefik", "-o", "json"])
        )
        spec = service_info["spec"]
        require(
            spec.get("type") == "ClusterIP"
            and not spec.get("externalIPs")
            and [p["port"] for p in spec.get("ports", [])] == [443],
            "expected the internal test Traefik Service on 443 only",
        )
        with tempfile.TemporaryDirectory() as folder:
            key = Path(folder) / "key.pem"
            cert = Path(folder) / "cert.pem"
            run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-days",
                    "1",
                    "-keyout",
                    str(key),
                    "-out",
                    str(cert),
                    "-subj",
                    "/CN=" + self.hostname,
                    "-addext",
                    "subjectAltName=DNS:" + self.hostname,
                ]
            )
            pem = cert.read_text()
            self.create(
                {
                    "apiVersion": "v1",
                    "kind": "Secret",
                    "type": "kubernetes.io/tls",
                    "metadata": {"name": "edge-cert"},
                    "stringData": {"tls.crt": pem, "tls.key": key.read_text()},
                }
            )
        self.create(
            {
                "apiVersion": "gateway.networking.k8s.io/v1",
                "kind": "Gateway",
                "metadata": {"name": "edge"},
                "spec": {
                    "gatewayClassName": EDGE,
                    "listeners": [
                        {
                            "name": "https",
                            "hostname": self.hostname,
                            "port": 8443,
                            "protocol": "HTTPS",
                            "tls": {
                                "mode": "Terminate",
                                "certificateRefs": [{"kind": "Secret", "name": "edge-cert"}],
                            },
                            "allowedRoutes": {"namespaces": {"from": "Same"}},
                        }
                    ],
                },
            }
        )
        self.values["networkPolicy"]["allowedNamespaces"].append(EDGE)
        self.values["httpRoute"] = {
            "enabled": True,
            "hostname": self.hostname,
            "parentRef": {"name": "edge", "namespace": self.ns, "sectionName": "https"},
        }
        return pem, {"ip": spec["clusterIP"], "hostnames": [self.hostname]}

    def check_edge(self):
        def accepted():
            route = json.loads(run([*self.k, "get", "httproute", RELEASE, "-o", "json"]))
            return any(
                parent["parentRef"]["name"] == "edge"
                and {"Accepted", "ResolvedRefs"}
                <= {
                    c["type"]
                    for c in parent["conditions"]
                    if c["status"] == "True"
                    and c["observedGeneration"] == route["metadata"]["generation"]
                }
                for parent in route.get("status", {}).get("parents", [])
            )

        eventually(accepted, "accepted HTTPS route and resolved backend")
        reply = self.probe(self.hostname, "edge")
        require(
            reply.get("complete") and reply.get("streamed"), "HTTPS stream truncated or buffered"
        )
        print(
            "PASS  verified TLS, authenticated models, live SSE and internal paths excluded",
            flush=True,
        )

    def fixtures(self):
        password = secrets.token_hex(24)
        keys = [
            "INFER_API_KEY",
            "INFER_ADMIN_KEY",
            "INFER_METRICS_KEY",
            "INFER_PILOT_OLD",
            "INFER_PILOT_NEXT",
            *(op["key_env"] for op in self.values["gateway"]["operators"]),
        ]
        data = {k: secrets.token_hex(24) for k in keys}
        data["INFER_REDIS_URL"] = f"redis://:{password}@cache:6379/0"
        self.create(
            {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": AUTH}, "stringData": data}
        )
        self.create(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": {"name": "redis"},
                "stringData": {"redis.conf": f'requirepass {password}\nsave ""\nappendonly no\n'},
            }
        )
        client = pod(
            "client", self.image, ["python", "-c", "import time;time.sleep(900)"], keys=keys
        )
        certificates = {}
        if self.edge:
            pem, alias = self.edge_fixtures()
            certificates["edge-ca.pem"] = pem
            client["spec"]["hostAliases"] = [alias]
        self.create(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": "fixtures"},
                "data": {
                    "backend.py": (ROOT / "benchmarks/drill/backend.py").read_text(),
                    "probe.py": Path(__file__).with_name("probe.py").read_text(),
                    **certificates,
                },
            }
        )
        self.create(service("cache", 6379))
        self.start_cache()
        for name in ("a", "b"):
            self.create(service("pool-" + name, 8000))
            self.create(
                pod("pool-" + name, self.image, ["python", "/fixture/probe.py", "pool", name])
            )
        self.create(client)
        run([*self.k, "wait", "pod", "--all", "--for=condition=Ready", "--timeout=90s"])

    def start_cache(self):
        self.create(pod("cache", self.redis, ["redis-server", "/fixture/redis.conf"], redis=True))

    def gateway_pods(self):
        return json.loads(run([*self.k, "get", "pods", "-l", APP, "-o", "json"]))["items"]

    def initialize(self, name):
        data = run(
            [
                *self.k,
                "exec",
                name,
                "--",
                "./di",
                "init-domain",
                "--config",
                "/etc/infershuttle/serve.toml",
            ]
        )
        return json.loads(data)

    def install(self, *, bootstrap=False):
        run(
            [
                *self.h,
                "upgrade",
                "--install",
                RELEASE,
                str(ROOT / "deploy/helm/infershuttle"),
                "-f",
                "-",
                *([] if bootstrap else ["--wait"]),
                "--timeout",
                "150s",
            ],
            self.values,
        )
        if bootstrap:

            def started():
                pods = self.gateway_pods()
                return len(pods) == 2 and all(
                    p["status"].get("containerStatuses", [{}])[0].get("started") for p in pods
                )

            eventually(started, "two live gateways waiting for initialization")
            left, right = self.gateway_pods()
            for p in (left, right):
                ip = p["status"]["podIP"]
                require(self.probe(ip, "ready")["status"] == 503, "implicit domain creation")
                eventually(
                    lambda ip=ip: self.probe(ip, "local").get("error") == "domain_uninitialized",
                    "uninitialized domain",
                    12,
                )
            created = self.initialize(left["metadata"]["name"])
            joined = self.initialize(right["metadata"]["name"])
            require(created["created"] and not joined["created"], "bootstrap must be idempotent")
            require(created["domain_id"] == joined["domain_id"], "different domains")
            print(
                "PASS  strict startup fails closed until one explicit initialization", flush=True
            )
        run([*self.k, "rollout", "status", f"deployment/{RELEASE}", "--timeout=120s"])

    def members(self, replicas=None, *, evicted=None):
        # HPA recommendations can precede the Deployment update. A terminating Pod can
        # also retain Ready=True during preStop. Use one settled Pod list for all checks.
        def settled():
            count = replicas or self.values["replicaCount"]
            if replicas is None and self.values.get("autoscaling", {}).get("enabled"):
                count = int(
                    run(
                        [*self.k, "get", "deployment", RELEASE, "-o", "jsonpath={.spec.replicas}"]
                    )
                )
                require(2 <= count <= 3, "unexpected HPA replica target")
            live = [p for p in self.gateway_pods() if not p["metadata"].get("deletionTimestamp")]
            if len(live) != count:
                return
            for pod in live:
                if evicted and pod["metadata"]["uid"] == evicted:
                    return
                if not pod["status"].get("podIP") or not any(
                    c["type"] == "Ready" and c["status"] == "True"
                    for c in pod["status"].get("conditions", [])
                ):
                    return
            if self.spread:
                nodes = {p["spec"].get("nodeName") for p in live}
                if not all(nodes) or len(nodes) < 2:
                    return
            return [p["status"]["podIP"] for p in live]

        placement = " on at least two different nodes" if self.spread else ""
        return eventually(settled, "all requested ready gateways" + placement)

    def probe(self, host, *args):
        data = run(
            [*self.k, "exec", "client", "--", "python", "/fixture/probe.py", host, *args],
            timeout=40,
        )
        return json.loads(data)

    def isolation(self, endpoint):
        """Use an uncredentialed Pod in another owned namespace with a reachable control."""
        name = self.ns + "-outside"
        k = [*self.k[:-1], name]
        uid = self.create(
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {
                    "name": name,
                    "labels": {"pod-security.kubernetes.io/enforce": "restricted"},
                },
            }
        )
        try:
            run(
                [*k, "create", "-f", "-"],
                {
                    "apiVersion": "v1",
                    "kind": "ConfigMap",
                    "metadata": {"name": "fixtures"},
                    "data": {"probe.py": Path(__file__).with_name("probe.py").read_text()},
                },
            )
            run(
                [*k, "create", "-f", "-"],
                pod(
                    "outside",
                    self.image,
                    ["python", "-c", "import time;time.sleep(180)"],
                ),
            )
            run([*k, "wait", "pod/outside", "--for=condition=Ready", "--timeout=60s"])
            require(self.probe(endpoint, "live")["status"] == 200, "allowed namespace denied")
            control = run([*self.k, "get", "pod/pool-a", "-o", "jsonpath={.status.podIP}"])
            reply = json.loads(
                run(
                    [
                        *k,
                        "exec",
                        "outside",
                        "--",
                        "python",
                        "/fixture/probe.py",
                        endpoint,
                        "outside",
                        control,
                    ]
                )
            )
            require(reply.get("isolated"), "gateway reachable from unapproved namespace")
            require(self.probe(endpoint, "live")["status"] == 200, "gateway unavailable")
            print(
                "PASS  CNI denies a second namespace while its control probe succeeds", flush=True
            )
        finally:
            self.cleanup(name, uid)

    def evict(self):
        """Exercise the actual PDB and preStop path with a stream on the evicted Pod."""
        left, right = self.members()
        original = next(p for p in self.gateway_pods() if p["status"].get("podIP") == left)
        name = original["metadata"]["name"]
        uid = original["metadata"]["uid"]
        eventually(
            lambda: (
                run(
                    [
                        *self.k,
                        "get",
                        "pdb",
                        RELEASE,
                        "-o",
                        "jsonpath={.status.disruptionsAllowed}",
                    ]
                )
                == "1"
            ),
            "a disruption allowed by the PDB",
        )
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = worker.submit(self.probe, left, "hold")
            eventually(
                lambda: any(
                    v["in_flight"] for v in self.probe(right, "status")["pools"].values()
                ),
                "stream on eviction target",
                10,
            )
            run(
                [
                    *self.k,
                    "create",
                    "--raw",
                    f"/api/v1/namespaces/{self.ns}/pods/{name}/eviction",
                    "-f",
                    "-",
                ],
                {
                    "apiVersion": "policy/v1",
                    "kind": "Eviction",
                    "metadata": {"name": name, "namespace": self.ns},
                    "deleteOptions": {"preconditions": {"uid": uid}},
                },
            )
            eventually(lambda: self.probe(left, "local").get("draining"), "preStop drain", 4)
            require(self.probe(right, "chat").get("complete"), "remaining Pod lost service")
            require(stream.result().get("complete"), "eviction interrupted the in-flight SSE")
        run([*self.k, "rollout", "status", f"deployment/{RELEASE}", "--timeout=90s"])
        self.members(evicted=uid)
        require(self.probe(RELEASE, "chat").get("complete"), "Service unavailable after eviction")
        print("PASS  PDB eviction, preStop, old stream, peer routing and replacement", flush=True)

    def rotate(self):
        """Roll out overlap, check one shared concurrency budget, then retire the old key."""
        pilot = self.values["gateway"]["tenants"][1]
        require(
            self.probe(RELEASE, "chat", "INFER_PILOT_OLD").get("complete"), "pilot not serving"
        )
        require(
            self.probe(RELEASE, "chat", "INFER_PILOT_NEXT")["status"] == 401, "premature switch"
        )
        previous = self.probe(RELEASE, "status")["revision"]
        pilot["secondary_key_env"] = "INFER_PILOT_NEXT"
        self.install()
        left, right = self.members()
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = worker.submit(self.probe, left, "hold", "INFER_PILOT_OLD")

            def active():
                return any(p["in_flight"] for p in self.probe(right, "status")["pools"].values())

            eventually(active, "pilot reservation", 6)
            other = self.probe(right, "chat", "INFER_PILOT_NEXT")
            require(
                other["status"] == 429 and other.get("code") == "concurrency_limit",
                "secondary key did not share the tenant's quota",
            )
            require(stream.result().get("complete"), "existing pilot stream interrupted")
        require(
            self.probe(right, "chat", "INFER_PILOT_NEXT").get("complete"), "overlap not working"
        )
        pilot["key_env"] = pilot.pop("secondary_key_env")
        self.install()
        for endpoint in self.members():
            require(
                self.probe(endpoint, "chat", "INFER_PILOT_OLD")["status"] == 401, "old key valid"
            )
            require(
                self.probe(endpoint, "chat", "INFER_PILOT_NEXT").get("complete"),
                "new key invalid",
            )
        require(self.probe(RELEASE, "status")["revision"] == previous, "shared state changed")
        print(
            "PASS  rolling key overlap, one cross-Pod tenant budget and old key revoked",
            flush=True,
        )

    def upgrade_pool(self):
        """Change the address and upstream model for A without changing the client alias."""
        left, right = self.members()
        start = self.probe(left, "status")
        drained = self.probe(left, "drain", "a", start["revision"])
        updated = self.probe(right, "replace", "a", drained["revision"])
        revision = updated["revision"]
        entry = updated["pools"]["a"]
        require(entry["draining"] and not entry["compatible"], "old gateway still eligible")
        require(
            self.probe(left, "resume", "a", revision).get("code") == "fleet_mismatch",
            "obsolete generation restored a pool",
        )
        self.create(service("pool-next", 8000))
        self.values["gateway"]["pools"][0].update(
            base_url="http://pool-next:8000/v1", upstream_model="demo-v2", version="gen-2"
        )
        self.install()
        left, right = self.members()
        require(
            self.probe(right, "resume", "a", revision).get("code") == "pool_unhealthy",
            "a missing backend was restored",
        )
        state = self.probe(left, "status")
        require(
            state["revision"] == revision and state["pools"]["a"]["draining"],
            "failed resume changed shared state",
        )
        require(self.probe(RELEASE, "chat").get("pool") == "b", "alternate pool unavailable")
        self.create(
            pod("pool-next", self.image, ["python", "/fixture/probe.py", "pool", "a", "demo-v2"])
        )
        eventually(
            lambda: all("a" in self.probe(ip, "local")["healthy"] for ip in (left, right)),
            "new model healthy through both gateways",
        )
        restored = self.probe(left, "resume", "a", revision)
        only_a = self.probe(right, "drain", "b", restored["revision"])
        reply = self.probe(RELEASE, "chat")
        require(reply.get("complete") and reply["pool"] == "a", "alias on new backend")
        self.probe(left, "resume", "b", only_a["revision"])
        require(
            not any(p["draining"] for p in self.probe(right, "status")["pools"].values()),
            "pools not restored",
        )
        print(
            "PASS  pool replacement held back stale and unreachable generations; alias preserved",
            flush=True,
        )

    def autoscale(self):
        """Ask the CPU HPA to add one gateway. Model discovery does not consume GPU slots."""
        command = [
            sys.executable,
            str(ROOT / "deploy/helm/prepare_hpa.py"),
            "--context",
            self.k[2],
            "--namespace",
            self.ns,
            "--release",
            RELEASE,
            "--min-replicas",
            "2",
        ]
        run(command)
        run([*command, "--apply"])
        self.values["autoscaling"] = {
            "enabled": True,
            "minReplicas": 2,
            "maxReplicas": 3,
            "targetCPUUtilizationPercentage": 8,
        }

        def minimum():
            d = json.loads(run([*self.k, "get", "deployment", RELEASE, "-o", "json"]))
            require(d["spec"]["replicas"] >= 2, "HPA handoff lost desired replicas")
            require(d["status"].get("readyReplicas", 0) >= 2, "HPA handoff lost ready replicas")

        with ThreadPoolExecutor(max_workers=1) as worker:
            rollout = worker.submit(self.install)
            while not rollout.done():
                minimum()
                time.sleep(0.25)
            rollout.result()
        minimum()
        print("PASS  fixed-to-HPA handoff retained at least two gateways", flush=True)

        def scale():
            minimum()
            data = json.loads(run([*self.k, "get", "hpa", RELEASE, "-o", "json"]))
            state = data["status"]
            resources = [
                metric["resource"]["current"].get("averageUtilization")
                for metric in state.get("currentMetrics", [])
                if metric.get("resource", {}).get("name") == "cpu"
            ]
            return state.get("desiredReplicas") == 3 and any(
                v is not None and v > 8 for v in resources
            )

        for _ in range(6):
            sent = self.probe(RELEASE, "traffic")
            require(sent["requests"] > 0, "no model queries")
            if scale():
                break
        else:
            raise RuntimeError("CPU HPA did not request a third Pod")
        run([*self.k, "rollout", "status", f"deployment/{RELEASE}", "--timeout=90s"])
        for endpoint in self.members(3):
            state = self.probe(endpoint, "status")
            require(
                all(p["slots"] == 1 for p in state["pools"].values()),
                "scaling inflated GPU slots",
            )
        print("PASS  CPU HPA requested a third gateway, GPU slot budgets unchanged", flush=True)

    def storage_loss(self):
        """Only the fixture is disposable. Never run destructive Redis commands."""
        endpoints = self.members()
        run([*self.k, "delete", "pod", "cache", "--timeout=30s"])
        for endpoint in endpoints:
            eventually(
                lambda endpoint=endpoint: self.probe(endpoint, "ready")["status"] == 503,
                "unready after losing shared reservations",
                15,
            )
            require(self.probe(endpoint, "live")["status"] == 200, "lost liveness")
            require(self.probe(endpoint, "chat")["status"] == 503, "fell back to local slots")
        self.start_cache()
        run([*self.k, "wait", "pod/cache", "--for=condition=Ready", "--timeout=60s"])
        for endpoint in endpoints:
            eventually(
                lambda endpoint=endpoint: (
                    self.probe(endpoint, "local").get("error") == "domain_uninitialized"
                    and self.probe(endpoint, "ready")["status"] == 503
                ),
                "refuse an empty replacement cache",
                15,
            )
        # This is a brand new disposable domain. In production restore persisted
        # state and verify maintenance intent before replacing a shared store.
        name = next(
            p["metadata"]["name"]
            for p in self.gateway_pods()
            if p["status"].get("podIP") == endpoints[0]
        )
        require(self.initialize(name)["created"], "new domain was created implicitly")
        for endpoint in endpoints:
            eventually(
                lambda endpoint=endpoint: (
                    self.probe(endpoint, "local").get("error") == "domain_changed"
                ),
                "previous process must be fenced",
                15,
            )
            require(
                self.probe(endpoint, "chat")["status"] == 503,
                "an old process entered a new domain",
            )
        print("PASS  loss of Redis, empty replacement and fencing the old gateways", flush=True)
        self.values["secretRevision"] = "3"
        self.install()
        self.members()
        require(self.probe(RELEASE, "chat").get("complete"), "service after controlled restart")
        print("PASS  replacement gateways serve via the new test domain", flush=True)

    def check(self):
        self.fixtures()
        self.install(bootstrap=True)
        left, right = self.members()
        require(self.probe(RELEASE, "chat").get("complete"), "client SSE through Service")
        require(self.probe(RELEASE, "metrics").get("prometheus"), "metrics endpoint")
        require(self.probe(RELEASE, "no-admin")["status"] == 401, "tenant accessed admin")
        print(
            "PASS  2 ready Pods, authenticated Service chat, metrics and admin isolation",
            flush=True,
        )
        require(self.probe(left, "operators", right).get("verified"), "operator permissions")
        print(
            "PASS  viewer, pool-scoped maintainer, private drain owner and named audit",
            flush=True,
        )
        if self.isolate:
            self.isolation(left)
        if self.edge:
            self.check_edge()
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = worker.submit(self.probe, left, "hold")

            def in_flight():
                return any(
                    p["in_flight"] == 1 for p in self.probe(right, "status")["pools"].values()
                )

            eventually(in_flight, "shared reservation", 8)
            initial = self.probe(right, "status")
            busy = next(key for key, p in initial["pools"].items() if p["in_flight"])
            idle = "a" if busy == "b" else "b"
            other = self.probe(right, "chat")
            require(other.get("complete") and other["pool"] == idle, "shared slot isolation")
            state = self.probe(right, "drain", busy, initial["revision"])
            require(state["pools"][busy]["draining"], "global drain")
            require(self.probe(left, "chat").get("pool") == idle, "request entered drained pool")
            require(stream.result().get("complete"), "drain interrupted an existing stream")
        print(
            "PASS  one shared slot per pool, drain blocks new calls and preserves old SSE",
            flush=True,
        )
        # Keep a single field manager for spec.replicas. A separate kubectl scale
        # can conflict with Helm 4 server-side apply on the following upgrade.
        self.values["replicaCount"] = 3
        self.install()
        for endpoint in self.members(3):
            require(
                self.probe(endpoint, "chat").get("pool") == idle, "joining replica ignored drain"
            )
        print("PASS  3 replicas preserve maintenance intent", flush=True)
        self.values["replicaCount"] = 2
        self.values["secretRevision"] = "2"
        self.install()
        for endpoint in self.members():
            require(
                self.probe(endpoint, "chat").get("pool") == idle, "rolling restart ignored drain"
            )
        restored = self.probe(RELEASE, "resume", busy, state["revision"])
        require(not restored["pools"][busy]["draining"], "failed to resume")
        run([*self.h, "rollback", RELEASE, "1", "--wait", "--timeout", "150s"])
        run([*self.k, "rollout", "status", f"deployment/{RELEASE}", "--timeout=100s"])
        self.members()
        require(self.probe(RELEASE, "chat").get("complete"), "service after rollback")
        print("PASS  rolling update, resume, Helm rollback and subsequent stream", flush=True)
        self.evict()
        self.rotate()
        self.upgrade_pool()
        if self.hpa:
            self.autoscale()
        self.storage_loss()
        if self.spread:
            print(
                "PASS  ready gateways span nodes after scaling, eviction and rollouts", flush=True
            )

    def cleanup(self, namespace, uid):
        current = run([*self.k, "get", "namespace", namespace, "-o", "jsonpath={.metadata.uid}"])
        require(uid and uid == current, "namespace identity changed; refusing cleanup")
        run([*self.k, "delete", "namespace", namespace, "--timeout=120s"])

    def execute(self):
        print(f"Creating isolated namespace {self.ns}", flush=True)
        uid = self.create(
            {
                "apiVersion": "v1",
                "kind": "Namespace",
                "metadata": {
                    "name": self.ns,
                    "labels": {"pod-security.kubernetes.io/enforce": "restricted"},
                },
            }
        )
        try:
            self.check()
        except Exception:
            print(run([*self.k, "get", "pods"]), flush=True)
            raise
        finally:
            self.cleanup(self.ns, uid)
            print("Removed test namespace", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help="explicit disposable kubeconfig context")
    parser.add_argument("--image", default="localhost/infershuttle:dev")
    parser.add_argument("--redis-image", default="localhost/lab-redis:7.4")
    parser.add_argument(
        "--spread",
        action="store_true",
        help="require ready gateways on at least two schedulable nodes (Kubernetes 1.30+)",
    )
    parser.add_argument(
        "--edge",
        action="store_true",
        help="verify the two exact client paths via an isolated di-edge-lab Traefik controller",
    )
    parser.add_argument(
        "--hpa",
        action="store_true",
        help="also exercise CPU scaling with an installed metrics server",
    )
    parser.add_argument(
        "--network-policy",
        action="store_true",
        help="verify enforcement from a second throwaway namespace on a policy-aware CNI",
    )
    args = parser.parse_args()
    Lab(args).execute()


if __name__ == "__main__":
    main()
