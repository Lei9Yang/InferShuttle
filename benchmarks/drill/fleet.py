"""Two private ./di serve processes, two single-slot CPU fixtures and one short-lived store."""

import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPConnection, IncompleteRead
from urllib.parse import urlsplit

from .backend import LocalBackend
from .cli import CHAT, check, milliseconds, save_report
from .coordinator import isolated_redis, server_binary
from .harness import HOST, ROOT, HarnessError, LocalGateway, wait_for

LEASE_S = 1.2
BODY = {
    "model": "chat",
    "messages": [{"role": "user", "content": "Local fleet drill"}],
    "max_tokens": 3,
    "stream": True,
    "stream_options": {"include_usage": True},
}


class _Gateway(LocalGateway):
    def _config(self, folder):
        return super()._config(
            folder,
            server_options=(
                "shared_pools=true",
                'redis_url_env="DI_DRILL_STORE"',
                "redis_timeout_s=0.2",
                f"redis_lease_s={LEASE_S}",
            ),
            pool_options=('version="v1"',),
        )

    def admin(self, path, *, headers=None):
        reply = self.request(
            "/admin/" + path,
            key=self.admin_key,
            body=None if path == "fleet" else {},
            headers=headers,
        )
        check(reply.status == 200, "management operation failed")
        return reply.json()

    def chat(self, expect):
        reply = self.request(CHAT, key=self.api_key, body=BODY, timeout=3)
        if expect == "pool_full":
            check(
                reply.status == 429 and reply.json()["error"]["code"] == expect,
                "occupied shared slot was not protected",
            )
        else:
            check(
                reply.status == 200
                and reply.headers.get("x-infershuttle-pool") == expect
                and reply.body.endswith(b"data: [DONE]\n\n"),
                "wrong pool or incomplete stream",
            )
        return reply.status

    def healthy(self, pool):
        state = self.status()["pools"][pool]
        return state["health"] == "ready" and state["probe_error"] is None

    @contextmanager
    def streaming(self, pool):
        """Hold an actual client connection open after reading the first content event."""
        pool.hold(after_first=True)
        client = HTTPConnection(HOST, self.port, timeout=5)
        try:
            client.request(
                "POST",
                CHAT,
                json.dumps(BODY),
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            with client.getresponse() as response:
                check(
                    response.status == 200
                    and response.getheader("X-InferShuttle-Pool") == pool.name,
                    "unexpected pool for held stream",
                )
                first = json.loads(response.readline().removeprefix(b"data: "))
                check(first["choices"][0]["delta"]["content"] == pool.name, "missing first token")
                yield response
        finally:
            pool.release()
            client.close()

    def crash(self):
        check(self._proc.poll() is None, "gateway already exited")
        self._proc.kill()
        self._proc.wait(timeout=3)


def _preflight(left, right, revision=None, *, failure=None):
    cmd = [
        "./di",
        "fleet-check",
        "--base-url",
        left.root_url,
        "--key-env",
        "DI_DRILL_LEFT",
        "--base-url",
        right.root_url,
        "--key-env",
        "DI_DRILL_RIGHT",
    ]
    if revision:
        cmd.extend(["--resume-pool", "a", "--revision", revision])
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        timeout=12,
        capture_output=True,
        env={
            **os.environ,
            "DI_PYTHON": sys.executable,
            "DI_DRILL_LEFT": left.admin_key,
            "DI_DRILL_RIGHT": right.admin_key,
        },
    )
    report = json.loads(result.stdout)
    if failure:
        issues = {reason for item in report["gateways"] for reason in item["issues"]}
        check(
            result.returncode == 1 and "pool[0]." + failure in issues,
            "fleet-check did not identify the unsafe pool",
        )
    else:
        check(result.returncode == 0 and report["status"] == "pass", "fleet-check failed")
        check(not revision or report["revision"] == revision, "unexpected shared revision")
    return report["revision"]


def _passed(report, name, detail, **observed):
    report["steps"][name] = observed
    print(f"PASS  {name:<20} {detail}", flush=True)


def _exercise(left, right, a, b, report):
    version = _preflight(left, right)
    _passed(report, "fleet-check", "two independent gateways agree", gateways=2)
    owner = secrets.token_hex(16)

    def control(revision):
        return {"X-Drain-Owner": owner, "If-Match": f'"{revision}"'}

    def synced(revision):
        wait_for(
            lambda: all(g.status()["fleet"]["revision"] == revision for g in (left, right)),
            "shared revision propagation",
        )

    # Both gateways prefer A. Only the coordinator can authorize the second open stream.
    with left.streaming(a) as original:
        with right.streaming(b) as other:
            pools = right.admin("fleet")["pools"]
            check(
                set(pools) == {"a", "b"}
                and all(p["in_flight"] == p["slots"] == 1 for p in pools.values()),
                "wrong shared occupancy",
            )
            status = left.chat("pool_full")
            check((a.requests, b.requests) == (1, 1), "excess work reached a backend")
            _passed(
                report,
                "shared-slots",
                f"A + B active, third request HTTP {status}",
                overflow=status,
            )
            b.release()
            check(other.read().endswith(b"data: [DONE]\n\n"), "peer stream interrupted")
        wait_for(lambda: right.admin("fleet")["pools"]["b"]["in_flight"] == 0, "free B")
        drained = right.admin("fleet/pools/a/drain", headers=control(version))
        revision = drained["revision"]
        check(revision != version and drained["pools"]["a"]["draining"], "drain failed")
        synced(revision)
        _preflight(left, right, revision, failure="target_in_flight")
        left.chat("b")
        check(a.requests == 1, "drained pool received new traffic")
        a.release()
        check(
            original.read().endswith(b"data: [DONE]\n\n"), "drain interrupted an existing stream"
        )
    wait_for(lambda: left.admin("fleet")["pools"]["a"]["in_flight"] == 0, "A drain")
    _passed(
        report,
        "cross-gateway-drain",
        "new request to B, old SSE completed on A",
        in_flight_blocked=True,
        new_pool="b",
        old_stream_done=True,
    )

    a.update(healthy=False)
    wait_for(
        lambda: all(g.status()["pools"]["a"]["probe_error"] for g in (left, right)),
        "failed A probes",
    )
    _preflight(left, right, revision, failure="pool_unhealthy")
    refused = right.request(
        "/admin/fleet/pools/a/resume", key=right.admin_key, body={}, headers=control(revision)
    )
    check(
        refused.status == 409 and refused.json()["error"]["code"] == "pool_unhealthy",
        "unhealthy pool resumed",
    )
    unchanged = left.admin("fleet")
    check(
        unchanged["revision"] == revision and unchanged["pools"]["a"]["draining"],
        "failed resume changed shared state",
    )
    _passed(
        report,
        "unsafe-resume",
        f"unhealthy A: HTTP {refused.status}, still drained, revision unchanged",
        status=refused.status,
        revision_unchanged=True,
    )
    a.update(healthy=True)
    wait_for(lambda: left.healthy("a") and right.healthy("a"), "healthy A probes")
    _preflight(left, right, revision)
    resumed = right.admin("fleet/pools/a/resume", headers=control(revision))
    check(resumed["revision"] != revision, "resume did not advance revision")
    synced(resumed["revision"])
    check(_preflight(left, right) == resumed["revision"], "gateways did not converge")
    _passed(
        report,
        "verified-resume",
        "resume check passed, A back on both gateways",
        revision_advanced=True,
    )
    _gateway_loss(left, right, a, b, report)
    return owner


def _gateway_loss(left, right, a, b, report):
    # Make B locally unavailable only on the surviving gateway to test A's slot in isolation.
    right.admin("pools/b/drain")
    earliest_expiry = time.monotonic() + LEASE_S
    with left.streaming(a) as lost:
        before = a.requests
        start = time.monotonic()
        left.crash()
        try:
            tail = lost.read()
        except IncompleteRead as exc:
            tail = exc.partial
        except ConnectionError:
            tail = b""
        check(b"[DONE]" not in tail, "lost stream falsely completed")
        pool = right.admin("fleet")["pools"]["a"]
        check(pool["in_flight"] == 1 and pool["tokens"] > 0, "lost lease vanished early")
        status = right.chat("pool_full")
        check(a.requests == before, "occupied slot reused before expiry")
        _passed(
            report,
            "gateway-loss",
            f"SSE cut, surviving gateway HTTP {status} while slot held",
            overflow=status,
            lease_s=LEASE_S,
            stream_interrupted=True,
        )
    # Release the CPU fixture explicitly. Expiry alone cannot prove that model work stopped.
    wait_for(lambda: not a.active, "fixture release")
    wait_for(lambda: right.admin("fleet")["pools"]["a"]["in_flight"] == 0, "lease expiry")
    elapsed = milliseconds(start)
    # The store rounds to milliseconds. Its lease could not start before our request.
    check(time.monotonic() >= earliest_expiry - 0.001, "slot freed before lease expiry")
    check(right.admin("fleet")["pools"]["a"]["tokens"] == 0, "orphaned token reservation")
    status = right.chat("a")
    check(a.requests == before + 1 and b.requests == 2, "unexpected upstream replay")
    right.admin("pools/b/resume")
    _passed(
        report,
        "lease-recovery",
        f"A reusable after {elapsed:.1f} ms, SSE completed",
        observed_reclaim_ms=elapsed,
        status=status,
    )


def execute(args):
    start = time.monotonic()
    report = {
        "schema": "infershuttle.drill.fleet/v1",
        "source": "simulation",
        "ok": False,
        "steps": {},
    }
    code = 2
    try:
        binary = server_binary(args.server)
        code = 1
        with isolated_redis(binary) as (_, url), LocalBackend("a") as a, LocalBackend("b") as b:
            b.update(queue=100)
            env = {"DI_DRILL_STORE": url}
            with (
                _Gateway([a, b], extra_env=env) as left,
                _Gateway([a, b], extra_env=env) as right,
            ):
                owner = _exercise(left, right, a, b, report)
            check(not a.authorization_seen and not b.authorization_seen, "credentials forwarded")
            logs = left.logs + right.logs
            private = [
                owner,
                urlsplit(url).password,
                left.api_key,
                left.admin_key,
                right.api_key,
                right.admin_key,
            ]
            check(
                all(value.encode() not in logs for value in private),
                "credentials in gateway logs",
            )
            report["upstream_attempts"] = {"a": a.requests, "b": b.requests}
        report["ok"] = True
        code = 0
    except Exception as exc:
        report["error"] = str(exc) if isinstance(exc, HarnessError) else type(exc).__name__
        print(f"Fleet drill failed: {report['error']}")
    report["duration_ms"] = milliseconds(start)
    if args.out:
        try:
            save_report(args.out, report)
        except OSError:
            print("Cannot write report.json. Check the --out directory.")
            return 2
    if report["ok"]:
        print(f"Passed {len(report['steps'])} checks in {report['duration_ms']} ms")
    return code
