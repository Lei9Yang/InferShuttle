"""Planned withdrawals on an explicitly authorized, isolated test gateway."""

import asyncio
import re
import secrets
import time
from urllib.parse import urlsplit

from benchmarks.capacity.gateways import INSTANCE_HEADER, gateway_fingerprint
from infer.platform.access import owner_reference

from .report import phase, validate_pools


class ExerciseError(RuntimeError):
    """Message suitable for stderr. Do not include credentials or server bodies."""


class MissingReceipt(ExerciseError):
    """A write may have reached the server, but no usable acknowledgement arrived."""


def owned_by(observed, expected):
    """Compare a private admin value or a scoped operator's non-authorizing reference."""
    if expected is None:
        return observed is None
    try:
        return owner_reference(observed) == owner_reference(expected)
    except (TypeError, ValueError):
        return False


def healthy(pool):
    return (
        pool.get("health") == "ready"
        and pool.get("probe_fresh") is True
        and pool.get("probe_error", "missing") is None
    )


async def witness(stage, observation):
    """A failed withdrawal observation is sticky. Cleanup cannot silently retry it."""
    try:
        return await observation
    except (ExerciseError, KeyError, TypeError, ValueError, AttributeError):
        if not stage.get("drain_acknowledged"):
            raise
        stage["recovery"] = "precheck_failed"
        if "shared_drain_cleared" in stage:
            raise ExerciseError(
                "Automatic resume withheld. Inspect /admin/fleet and /admin/status "
                "on each original gateway before manual recovery."
            ) from None
        raise ExerciseError("Automatic resume withheld. Please inspect /admin/status.") from None


def gateway_origin(url, allow_remote=False):
    """Pin both HTTP clients to one explicit origin. Never use redirects or proxies."""
    if not isinstance(url, str) or not re.fullmatch(
        r"https?://(?:[A-Za-z0-9.-]+|\[[A-Fa-f0-9:]+\])(?::[0-9]{1,5})?/?",
        url,
    ):
        raise ValueError("invalid gateway origin")
    parts = urlsplit(url)
    if not parts.hostname or parts.path not in ("", "/") or parts.port == 0:
        raise ValueError("provide the gateway origin without paths, queries or credentials")
    local = parts.hostname in ("127.0.0.1", "::1")
    if not local and not (allow_remote and parts.scheme == "https"):
        raise ValueError("use a loopback IP, or explicitly authorize a remote HTTPS test gateway")
    if parts.scheme not in ("http", "https") or not (parts.port or parts.scheme == "https"):
        raise ValueError("a local HTTP gateway requires an explicit port")
    return url.rstrip("/")


class Control:
    """Mutations are conditional on both a gateway revision and a unique drain owner."""

    def __init__(self, client, pools, model, wait_s):
        self.client = client
        self.pools = validate_pools(pools)
        self.model = model
        self.wait_s = wait_s
        self.expected_instance = None

    async def _request(self, method, path, **kwargs):
        import httpx

        try:
            async with asyncio.timeout(5):
                response = await self.client.request(
                    method, path, follow_redirects=False, **kwargs
                )
            if response.status_code != 200:
                raise ExerciseError(f"admin {method} failed with HTTP {response.status_code}")
            if self.expected_instance and (
                gateway_fingerprint(response.headers.get(INSTANCE_HEADER))
                != self.expected_instance
            ):
                raise ExerciseError("management response came from an unexpected gateway")
            data = response.json()
        except (httpx.HTTPError, ValueError, TimeoutError) as exc:
            error = MissingReceipt if method == "POST" else ExerciseError
            raise error(f"admin {method} failed ({type(exc).__name__})") from None
        if not isinstance(data, dict) or not isinstance(data.get("pools"), dict):
            raise ExerciseError("missing admin pool status")
        rev = data.get("revision")
        if not isinstance(rev, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", rev):
            raise ExerciseError("missing or invalid admin revision")
        return data

    async def status(self):
        return await self._request("GET", "/admin/status")

    async def change(self, pool, action, revision, owner):
        return await self._request(
            "POST",
            f"/admin/pools/{pool}/{action}",
            headers={"If-Match": f'"{revision}"', "X-Drain-Owner": owner},
        )

    def _check(self, status, revision, lost=None, owner=None):
        if status.get("shared_pools") is not False:
            raise ExerciseError(
                "Single-gateway exercise requires shared_pools=false in /admin/status. "
                "Local drain cannot verify a shared fleet."
            )
        pools = status["pools"]
        admission = status.get("admission", {})
        if status.get("draining") or admission.get("closed") or status.get("reload_error"):
            raise ExerciseError("gateway is draining, closed or has a pending reload error")
        if set(pools) != set(self.pools) or status["revision"] != revision:
            raise ExerciseError("pool set or gateway revision changed")
        for name, pool in pools.items():
            if not isinstance(pool, dict) or pool.get("model") != self.model:
                raise ExerciseError("every configured pool must serve the requested model alias")
            drained = name == lost
            if (
                pool.get("draining") is not drained
                or "drain_owner" not in pool
                or not owned_by(pool["drain_owner"], owner if drained else None)
            ):
                raise ExerciseError(f"unexpected drain state for {name}")
            if type(pool.get("in_flight")) is not int or pool["in_flight"] < 0:
                raise ExerciseError("missing in-flight count")
            if not healthy(pool):
                raise ExerciseError("missing, stale or failed pool probe")
        idle = not (admission.get("active") or admission.get("queued"))
        return (
            idle
            and status.get("ready", True)
            and all(
                p["in_flight"] == 0
                and p.get("ready") is (name != lost)
                and (name == lost or p.get("state", "ready") == "ready")
                for name, p in pools.items()
            )
        )

    async def settled(self, revision, lost=None, owner=None):
        deadline = time.monotonic() + self.wait_s
        while True:
            state = await self.status()
            if self._check(state, revision, lost, owner):
                return state
            if time.monotonic() >= deadline:
                raise ExerciseError("gateway did not settle before the deadline")
            await asyncio.sleep(0.05)

    async def restore(self, pool, owner, revision, stage):
        started = time.monotonic()
        missing = False
        try:
            if stage["drain_acknowledged"]:
                stage["recovery"] = "precheck_failed"
                await self.settled(revision, pool, owner)
                stage["recovery"] = "resume_unconfirmed"
                try:
                    result = await self.change(pool, "resume", revision, owner)
                    stage["recovery"] = "postcheck_failed"
                except MissingReceipt:
                    result = await self.status()
                    missing = True
                if (
                    result["revision"] == revision
                    or result["pools"][pool]["draining"] is not False
                ):
                    raise ExerciseError("missing resume confirmation")
                revision = result["revision"]
            else:
                stage["recovery"] = "drain_unconfirmed"
            await self.settled(revision)
        except (ExerciseError, KeyError, TypeError, ValueError, AttributeError):
            raise ExerciseError(
                f"Could not confirm restoration of {pool}. Please inspect /admin/status."
            ) from None
        stage.update(restored=True, restore_ms=(time.monotonic() - started) * 1000)
        if missing:
            stage["recovery"] = "observed_without_receipt"
            raise ExerciseError(
                "Gateway is serving but the resume receipt was lost. Verify status."
            )
        stage["recovery"] = "confirmed" if stage["drain_acknowledged"] else "unchanged"
        return revision


async def _finish(operation):
    """Settle a bounded admin write before handing cancellation to the caller."""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


async def exercise(bundle, control, measure):
    """Run one healthy then one single-pool-out window per pool, in CLI order."""
    initial = await control.status()
    control.expected_instance = gateway_fingerprint(initial.get("instance_id"))
    revision = initial["revision"]
    if not control._check(initial, revision):
        raise ExerciseError("start with every pool ready, idle and serving")
    bundle["shared_pools"] = initial["shared_pools"]

    async def withdraw(pool, actor, record):
        nonlocal revision
        response = await control.change(pool, "drain", revision, actor)
        entry = response["pools"][pool]
        if (
            response["revision"] == revision
            or entry.get("draining") is not True
            or not owned_by(entry.get("drain_owner"), actor)
        ):
            raise ExerciseError("missing drain confirmation")
        revision = response["revision"]
        record["drain_acknowledged"] = True

    for lost in (None, *control.pools):
        name = phase(lost)
        state = await control.settled(revision)
        stage = {"phase": name, "complete": False}
        bundle["stages"].append(stage)
        owner = secrets.token_hex(16)
        try:
            if lost:
                stage.update(restored=False, drain_acknowledged=False)
                started = time.monotonic()
                await _finish(withdraw(lost, owner, stage))
                state = await witness(stage, control.settled(revision, lost, owner))
                stage["drain_ms"] = (time.monotonic() - started) * 1000
            stage["serving_slots"] = {
                pool: p.get("slots") for pool, p in state["pools"].items() if p["ready"]
            }
            rows = await measure(name)
            bundle["rows"].extend(rows)
            if any(row.get("status") in (400, 401, 403, 404, 422) for row in rows):
                raise ExerciseError("data-plane credentials, model alias or request rejected")
            await witness(stage, control.settled(revision, lost, owner))
        finally:
            if lost and stage.get("recovery") != "precheck_failed":
                revision = await _finish(control.restore(lost, owner, revision, stage))
        stage["complete"] = True
