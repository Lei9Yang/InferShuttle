"""Two independent management paths and a disposable, opt-in real process test."""

import contextlib
import io
import json
import os
import secrets
import subprocess
import sys
import unittest
from unittest.mock import patch

import httpx

from infer.platform import check

KEYS = ("private-key-first-" * 2, "private-key-second-" * 2)
ORIGINS = ("https://private-one.invalid", "https://private-two.invalid")
REV = "d" * 32
OWNER = "private-owner-12345678"


def snapshot(index, drained):
    instance = str(index + 1) * 32
    domain = "a" * 24
    pool = dict(
        model="org/chat",
        version="private-version",
        configured_slots=2,
        configured_token_capacity=256,
        slots=0 if drained else 2,
        ready=not drained,
        health="ready",
        blocked="pool_draining" if drained else None,
        draining=False,
        drain_owner=None,
        probe_error=None,
        probe_fresh=True,
        in_flight=0,
        in_flight_tokens=0,
        capabilities=dict(eligible=True, supports_tools=True, context_limit=1024),
    )
    local = dict(
        instance_id=instance,
        revision="e" * 32,
        shared_pools=True,
        draining=False,
        fleet=dict(domain_id=domain, revision=REV, error=None),
        quota=dict(domain_id=domain, available=True, policy_error=None),
        reload_error=None,
        ready=not drained,
        ready_policy="all",
        ready_by_model={"org/chat": not drained},
        strategy="load-aware",
        effective_strategy={"org/chat": "load-aware"},
        tokenizers=[],
        pools={"east": pool},
    )
    member = dict(
        id="east",
        model="org/chat",
        version="private-version",
        compatible=True,
        slots=2,
        token_capacity=256,
        context_limit=1024,
        supports_tools=True,
        contract="private-contract",
        draining=drained,
        drain_owner=OWNER if drained else None,
        in_flight=0,
        tokens=0,
    )
    return local, dict(domain_id=domain, revision=REV, pools={"east": member})


class Check(unittest.TestCase):
    def cli(self, argv, *, transport=None, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        client = httpx.AsyncClient

        def factory(**kwargs):
            self.assertFalse(kwargs["follow_redirects"])
            self.assertFalse(kwargs["trust_env"])
            kwargs["transport"] = transport
            return client(**kwargs)

        with (
            patch.dict(os.environ, {"LEFT_KEY": KEYS[0], "RIGHT_KEY": KEYS[1]}, clear=True),
            patch.object(httpx, "AsyncClient", side_effect=factory),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = check.main(argv)
        text = stdout.getvalue()
        self.assertEqual(rc, expected, text)
        self.assertEqual(stderr.getvalue(), "")
        for private in (*KEYS, *ORIGINS, OWNER, "private", "org/chat", "1" * 32, "a" * 24):
            self.assertNotIn(private, text)
        return json.loads(text)

    def run_check(self, change=None, *, resume=False, expected=0, intercept=None, extra=()):
        counts = {}

        def handle(request):
            self.assertEqual(request.method, "GET")
            self.assertNotIn("cookie", request.headers)
            path = request.url.path
            self.assertIn(path, ("/admin/status", "/admin/fleet"))
            i = ORIGINS.index("https://" + request.url.host)
            self.assertEqual(request.headers["authorization"], "Bearer " + KEYS[i])
            n = counts.get((i, path), 0)
            counts[i, path] = n + 1
            local, fleet = snapshot(i, resume)
            if i == 1 and change:
                change(local, fleet, n)
            if i == 1 and intercept:
                res = intercept(path, n)
                if res:
                    return res
            obj = local if path.endswith("/status") else fleet
            headers = {
                "X-InferShuttle-Instance": local["instance_id"],
                "ETag": f'"{obj["revision"]}"',
                "Set-Cookie": "session=private",
            }
            return httpx.Response(200, json=obj, headers=headers)

        argv = [
            "--base-url",
            ORIGINS[0],
            "--base-url",
            ORIGINS[1],
            "--key-env",
            "LEFT_KEY",
            "--key-env",
            "RIGHT_KEY",
            *extra,
        ]
        if resume:
            argv.extend(["--resume-pool", "east"])
        out = self.cli(argv, transport=httpx.MockTransport(handle), expected=expected)
        if not expected:
            self.assertEqual(len(counts), 4)
            self.assertEqual(set(counts.values()), {2})
        return out

    def test_full_pool_can_serve_and_sole_drained_pool_can_resume(self):
        def occupied(local, fleet, n):
            fleet["pools"]["east"].update(in_flight=2, tokens=100 + n)
            local["pools"]["east"].update(in_flight=2, in_flight_tokens=100 + n)

        self.assertEqual(self.run_check(occupied)["revision"], REV)
        self.assertEqual(self.run_check(resume=True, extra=["--revision", REV])["status"], "pass")

    def test_drift_and_ineligible_paths(self):
        cases = [
            ("duplicate_instance", lambda local, f, n: local.update(instance_id="1" * 32)),
            ("instance_changed", lambda local, f, n: local.update(instance_id=str(n + 2) * 32)),
            (
                "local_revision_changed",
                lambda local, f, n: local.update(revision=str(n + 2) * 32),
            ),
            ("gateway_draining", lambda local, f, n: local.update(draining=True)),
            (
                "local_domain_mismatch",
                lambda local, f, n: local["quota"].update(domain_id="c" * 24),
            ),
            ("domain_mismatch", lambda local, f, n: f.update(domain_id="f" * 24)),
            (
                "local_revision_mismatch",
                lambda local, f, n: local["fleet"].update(revision="b" * 32),
            ),
            ("revision_changed", lambda local, f, n: f.update(revision="a" * 32 if n else REV)),
            ("policy_mismatch", lambda local, f, n: local.update(ready_policy="any")),
            ("strategy_fallback", lambda local, f, n: local.update(strategy="token-aware")),
            ("pool_set_mismatch", lambda local, f, n: local["pools"].clear()),
            (
                "members_mismatch",
                lambda local, f, n: f["pools"]["east"].update(contract="private2"),
            ),
            ("shared_pools_disabled", lambda local, f, n: local.update(shared_pools=False)),
            ("quota_unavailable", lambda local, f, n: local["quota"].update(available=False)),
            ("reload_failed", lambda local, f, n: local.update(reload_error="private-host")),
            (
                "policy_mismatch",
                lambda local, f, n: local["fleet"].update(error="policy_mismatch"),
            ),
            ("invalid_response", lambda local, f, n: local.pop("fleet")),
        ]
        for reason, change in cases:
            with self.subTest(reason=reason):
                out = self.run_check(change, expected=1)
                self.assertIn(reason, out["gateways"][1]["issues"])
                self.assertIsNone(out["revision"])

    def test_drained_pool_and_healthy_pool_are_checked_independently(self):
        for resume, reason, location, values in (
            (False, "unexpected_drain", 1, dict(draining=True, drain_owner=OWNER)),
            (False, "member_mismatch", 0, dict(configured_slots=7)),
            (False, "local_pool_draining", 0, dict(draining=True)),
            (False, "pool_not_serving", 0, dict(slots=0)),
            (True, "pool_probe_stale", 0, dict(probe_fresh=False)),
            (True, "pool_unhealthy", 0, dict(probe_error="private detail")),
            (True, "pool_unhealthy", 0, dict(health="recovering")),
            (True, "target_in_flight", 0, dict(in_flight=1)),
            (True, "target_in_flight", 1, dict(tokens=1)),
            (True, "target_not_drained", 1, dict(draining=False)),
            (True, "missing_drain_owner", 1, dict(drain_owner=None)),
            (True, "drain_not_applied", 0, dict(blocked=None)),
        ):
            with self.subTest(reason=reason, location=location):

                def change(local, fleet, n, location=location, values=values):
                    (local, fleet)[location]["pools"]["east"].update(values)

                out = self.run_check(change, resume=resume, expected=1)
                self.assertIn("pool[0]." + reason, out["gateways"][1]["issues"])

    def test_management_path_crosses_another_process(self):
        def wrong_peer(path, n):
            if path == "/admin/fleet":
                return httpx.Response(
                    200,
                    json=snapshot(1, False)[1],
                    headers={
                        "ETag": f'"{REV}"',
                        "X-InferShuttle-Instance": "3" * 32,
                    },
                )

        out = self.run_check(intercept=wrong_peer, expected=1)
        self.assertIn("instance_changed", out["gateways"][1]["issues"])

    def test_pin_and_maintenance_owner_must_stay_the_same(self):
        out = self.run_check(extra=["--revision", "c" * 32], expected=1)
        self.assertIn("unexpected_revision", out["gateways"][0]["issues"])

        def other_owner(local, fleet, n):
            fleet["pools"]["east"]["drain_owner"] = "private-owner-altered"

        out = self.run_check(other_owner, resume=True, expected=1)
        self.assertIn("members_mismatch", out["gateways"][1]["issues"])

    def test_refuses_normalized_duplicate_origin_before_contacting_it(self):
        self.cli(
            [
                "--base-url",
                ORIGINS[0],
                "--base-url",
                ORIGINS[0] + ":443/",
                "--key-env",
                "LEFT_KEY",
            ],
            expected=2,
            transport=httpx.MockTransport(lambda _: self.fail("unexpected outbound request")),
        )

    def test_invalid_inputs_and_responses_never_reflect_details(self):
        def timeout(*_):
            raise httpx.ReadTimeout("private fault")

        for reason, handler in (
            ("authentication_failed", lambda *_: httpx.Response(401, text=KEYS[1])),
            ("missing_instance", lambda *_: httpx.Response(200, json={"detail": "private"})),
            (
                "redirect_refused",
                lambda *_: httpx.Response(302, headers={"location": ORIGINS[0]}),
            ),
            ("timeout", timeout),
            (
                "response_too_large",
                lambda *_: httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    content=b"{" + b" " * (2 << 20),
                ),
            ),
            (
                "invalid_response",
                lambda *_: httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    content=b'{"pools": 1, "pools": 2}',
                ),
            ),
        ):
            result = self.run_check(intercept=handler, expected=1)
            self.assertIn(reason, result["gateways"][1]["issues"])
        for extra in (
            ["--key-env", "MISSING"],
            ["--timeout", "nan"],
            ["--base-url", "http://private.invalid"],
            ["--resume-pool", "../private"],
            ["--secret", KEYS[1]],
        ):
            self.cli(["--base-url", ORIGINS[0], "--base-url", ORIGINS[1], *extra], expected=2)


@unittest.skipUnless(
    os.getenv("INFERSHUTTLE_TEST_REDIS_SERVER"), "requires isolated Redis/Valkey"
)
class ProcessCheck(unittest.TestCase):
    def test_two_independent_gateways_with_distinct_admin_keys(self):
        from benchmarks.drill.backend import LocalBackend
        from benchmarks.drill.harness import ROOT, wait_for
        from tests.test_platform_fleet_live import Gateway
        from tests.test_platform_quota_live import _isolated_redis

        owner = secrets.token_hex(12)
        with (
            _isolated_redis(os.environ["INFERSHUTTLE_TEST_REDIS_SERVER"]) as (_, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("a") as a,
            LocalBackend("b") as b,
            Gateway([a, b]) as left,
            Gateway([a, b]) as right,
        ):

            def cli(*args, expected=0):
                result = subprocess.run(
                    [
                        "./di",
                        "fleet-check",
                        "--base-url",
                        left.root_url,
                        "--base-url",
                        right.root_url,
                        "--key-env",
                        "LEFT_KEY",
                        "--key-env",
                        "RIGHT_KEY",
                        *args,
                    ],
                    cwd=ROOT,
                    env={
                        **os.environ,
                        "DI_PYTHON": sys.executable,
                        "LEFT_KEY": left.admin_key,
                        "RIGHT_KEY": right.admin_key,
                    },
                    timeout=12,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                for secret in (
                    left.admin_key,
                    right.admin_key,
                    owner,
                    left.root_url,
                    right.root_url,
                ):
                    self.assertNotIn(secret, result.stdout + result.stderr)
                return json.loads(result.stdout)

            before = cli()
            control = ["--pool", "a", "--owner", owner, "--revision"]
            drained = left.admin("fleet-drain", *control, before["revision"])
            rev = drained["revision"]
            wait_for(lambda: right.status()["fleet"]["revision"] == rev, "global drain")
            cli(expected=1)
            resume = ["--resume-pool", "a", "--revision", rev]
            self.assertEqual(cli(*resume)["revision"], rev)
            right.admin("drain", "--pool", "b", "--wait", "2")
            self.assertIn(
                "pool[1].local_pool_draining", cli(*resume, expected=1)["gateways"][1]["issues"]
            )
            right.admin("resume", "--pool", "b")
            a.update(healthy=False)
            wait_for(lambda: right.status()["pools"]["a"]["probe_error"], "active probe failure")
            self.assertIn(
                "pool[0].pool_unhealthy", cli(*resume, expected=1)["gateways"][1]["issues"]
            )
            self.assertEqual(left.admin("fleet-status")["revision"], rev)
            self.assertEqual(a.requests + b.requests, 0)
            a.update(healthy=True)
            wait_for(
                lambda: all(
                    g.status()["pools"]["a"]["health"] == "ready"
                    and g.status()["pools"]["a"]["probe_error"] is None
                    for g in [left, right]
                ),
                "healthy drained pool",
            )
            cli(*resume)
            restored = right.admin("fleet-resume", *control, rev)
            wait_for(
                lambda: left.status()["fleet"]["revision"] == restored["revision"], "restore"
            )
            cli()
            self.assertEqual(a.requests + b.requests, 0)
