"""Restart an empty disposable Valkey/Redis on the same port as a live gateway."""

import json
import os
import secrets
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, wait_for
from tests.test_platform_fleet_live import Gateway
from tests.test_platform_quota_live import _SERVER, _isolated_redis, _stop


class StrictGateway(Gateway):
    def __init__(self, backend, shared):
        super().__init__([backend])
        self.shared = shared

    def _config(self, folder):
        config = (
            super()
            ._config(folder)
            .replace(
                "shared_pools = true",
                f'shared_pools = {str(self.shared).lower()}\nredis_registration = "join"',
            )
        )
        return config.replace("[[tenants]]", "[[tenants]]\nrpm=1")

    def _started(self):
        if self._proc.poll() is not None:
            raise RuntimeError("Gateway exited during registration")
        try:
            return self.request("/livez", timeout=1).status == 200
        except OSError:
            return False

    def error(self):
        status = self.status()
        return status["fleet"]["error"] if self.shared else status["quota"]["policy_error"]

    def bootstrap(self):
        result = subprocess.run(
            ["./di", "init-domain", "--config", str(self._folder / "gateway.toml")],
            cwd=ROOT,
            env={
                **os.environ,
                "DI_PYTHON": sys.executable,
                "INFER_API_KEY": self.api_key,
                "INFER_ADMIN_KEY": self.admin_key,
            },
            text=True,
            capture_output=True,
            timeout=10,
        )
        for secret in (self.api_key, self.admin_key, os.environ["INFER_REDIS_URL"]):
            if secret in result.stdout + result.stderr:
                raise AssertionError("Bootstrap output contained connection details")
        if result.returncode:
            raise AssertionError(f"Bootstrap failed with {result.returncode}: {result.stderr}")
        return json.loads(result.stdout)


@unittest.skipUnless(_SERVER, "Set INFERSHUTTLE_TEST_REDIS_SERVER to run the process test")
class DomainRecoveryTests(unittest.TestCase):
    def check_recovery(self, shared):
        with (
            _isolated_redis(_SERVER) as (original, url),
            patch.dict(os.environ, INFER_REDIS_URL=url),
            LocalBackend("east") as backend,
            StrictGateway(backend, shared) as old,
        ):
            wait_for(lambda: old.error() == "domain_uninitialized", "strict join refusal")
            self.assertEqual(old.request("/readyz").status, 503)
            self.assertEqual(old.chat().status, 503)
            self.assertEqual(backend.requests, 0)
            boot = old.bootstrap()
            self.assertTrue(boot["created"])
            self.assertEqual(boot["mode"], "shared_pools" if shared else "quota")
            wait_for(lambda: old.status()["ready"], "explicit domain registration")
            self.assertEqual(old.chat().status, 200)
            if shared:
                drained = old.admin(
                    "fleet-drain",
                    "--pool",
                    "east",
                    "--owner",
                    secrets.token_hex(12),
                    "--revision",
                    boot["revision"],
                    "--wait",
                    "5",
                )
            repeated = old.bootstrap()
            self.assertFalse(repeated["created"])
            self.assertEqual(boot["domain_id"], repeated["domain_id"])
            if shared:
                self.assertEqual(drained["revision"], repeated["revision"])
                self.assertTrue(old.admin("fleet-status")["pools"]["east"]["draining"])
            else:
                self.assertEqual(old.chat().json()["error"]["code"], "rpm_limit")

            # Stop our own nonpersistent child and bind a fresh one to its port.
            # A cold gateway must not reconstruct the lost domain from local TOML.
            _stop(original)
            with (
                _isolated_redis(_SERVER, port=urlsplit(url).port),
                StrictGateway(backend, shared) as cold,
            ):
                for gateway in (old, cold):
                    wait_for(
                        lambda gateway=gateway: gateway.error() == "domain_uninitialized",
                        "empty restart",
                    )
                    self.assertEqual(gateway.request("/readyz").status, 503)
                    self.assertEqual(gateway.chat().status, 503)
                self.assertEqual(backend.requests, 1)
                new = cold.bootstrap()
                self.assertTrue(new["created"])
                self.assertNotEqual(new["domain_id"], boot["domain_id"])
                wait_for(lambda: cold.status()["ready"], "new domain available")
                wait_for(lambda: old.error() == "domain_changed", "old process fenced")
                self.assertEqual(old.request("/readyz").status, 503)
                self.assertEqual(old.chat().status, 503)
                self.assertEqual(cold.chat().status, 200)
                self.assertEqual(backend.requests, 2)

    def test_quota_only_empty_restart(self):
        self.check_recovery(shared=False)

    def test_shared_pools_empty_restart(self):
        self.check_recovery(shared=True)
