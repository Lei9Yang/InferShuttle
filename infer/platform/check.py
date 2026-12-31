"""Read-only, two-round consistency check of direct shared-pool gateway origins."""

import argparse
import asyncio
import json
import os
import re

import httpx

from .access import owner_reference
from .admin import _ACTION_ERRORS, _endpoint
from .protocol import _object

_ID = re.compile(r"[a-f0-9]{32}")
_POOL = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}")
_LIMIT = 2 << 20


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes user-supplied hosts or even credentials in some errors.
        raise ValueError


class _Issue(Exception):
    """Only fixed codes constructed here may be printed."""


def _require(ok, code="invalid_response"):
    if not ok:
        raise _Issue(code)


async def _get(client, origin, key, path):
    # Build each request from scratch. Ignore cookies, redirects and ambient credentials.
    request = httpx.Request(
        "GET",
        origin + "/admin/" + path,
        headers={
            "Authorization": "Bearer " + key,
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache",
        },
    )
    response = await client.send(request, stream=True, auth=None, follow_redirects=False)
    try:
        code = response.status_code
        _require(code not in (401, 403), "authentication_failed")
        _require(not response.is_redirect, "redirect_refused")
        _require(code == 200, "status_unavailable" if path == "status" else "fleet_unavailable")
        _require(response.headers.get("content-encoding", "identity").lower() == "identity")
        _require(
            response.headers.get("content-type", "").split(";")[0].strip() == "application/json"
        )
        data = bytearray()
        async for block in response.aiter_bytes():
            _require(len(data) + len(block) <= _LIMIT, "response_too_large")
            data.extend(block)
        obj = _object(data)
        instance = response.headers.get("x-infershuttle-instance", "")
        _require(_ID.fullmatch(instance), "missing_instance")
        _require(_ID.fullmatch(obj["revision"]))
        _require(response.headers.get("etag") == f'"{obj["revision"]}"', "revision_mismatch")
        return obj, instance
    finally:
        await response.aclose()


def _pool(name, member, local, target, issues):
    def check(ok, reason):
        if not ok:
            issues.add(reason)

    check(member["compatible"] is True, "fleet_mismatch")
    check(local["draining"] is False and local["drain_owner"] is None, "local_pool_draining")
    check(local["health"] == "ready" and local["probe_error"] is None, "pool_unhealthy")
    check(local["probe_fresh"] is True, "pool_probe_stale")
    caps = local["capabilities"]
    check(caps["eligible"] is True, "contract_mismatch")
    check(
        member["id"] == name
        and (member["model"], member["version"], member["slots"], member["token_capacity"])
        == (
            local["model"],
            local["version"],
            local["configured_slots"],
            local["configured_token_capacity"],
        )
        and member["supports_tools"] is caps["supports_tools"]
        and member["context_limit"] == caps["context_limit"],
        "member_mismatch",
    )
    _require(_POOL.fullmatch(name) and _POOL.fullmatch(member["version"]))
    _require(type(member["slots"]) is int and member["slots"] > 0)
    _require(type(member["token_capacity"]) is int and member["token_capacity"] >= 0)
    _require(member["supports_tools"] is None or type(member["supports_tools"]) is bool)
    _require(
        member["context_limit"] is None
        or (type(member["context_limit"]) is int and member["context_limit"] > 0)
    )
    owner = member["drain_owner"]
    if target:
        check(member["draining"] is True, "target_not_drained")
        try:
            owner = owner_reference(owner)
        except (TypeError, ValueError):
            issues.add("missing_drain_owner")
        check(
            local["blocked"] == "pool_draining"
            and local["ready"] is False
            and local["slots"] == 0,
            "drain_not_applied",
        )
        counts = (
            member["in_flight"],
            member["tokens"],
            local["in_flight"],
            local["in_flight_tokens"],
        )
        check(all(type(n) is int and n == 0 for n in counts), "target_in_flight")
    else:
        check(member["draining"] is False and owner is None, "unexpected_drain")
        check(
            local["blocked"] is None
            and local["ready"] is True
            and local["slots"] == member["slots"],
            "pool_not_serving",
        )
    # Other pools may have live traffic. Never compare their volatile counters.
    stable = {k: v for k, v in member.items() if k not in ("in_flight", "tokens")}
    stable["drain_owner"] = owner
    return stable, caps


def _inspect(local, fleet, args, issues):
    cached, quota = local["fleet"], local["quota"]
    domain, revision = fleet["domain_id"], fleet["revision"]
    _require(re.fullmatch(r"[a-f0-9]{24}", domain))
    if domain != cached["domain_id"] or domain != quota["domain_id"]:
        issues.add("local_domain_mismatch")
    if revision != cached["revision"]:
        issues.add("local_revision_mismatch")
    if args.revision and revision != args.revision:
        issues.add("unexpected_revision")
    if local["draining"] is not False:
        issues.add("gateway_draining")
    if local["reload_error"] is not None:
        issues.add("reload_failed")
    pools = fleet["pools"]
    _require(
        isinstance(pools, dict) and pools and pools.keys() == local["pools"].keys(),
        "pool_set_mismatch",
    )
    if args.resume_pool and args.resume_pool not in pools:
        issues.add("unknown_target")
    members = {}
    expected = {}
    for i, name in enumerate(sorted(pools)):
        errors = set()
        target = name == args.resume_pool
        member = pools[name]
        owner = member["drain_owner"]
        if owner and owner in revision:
            raise _Issue("invalid_revision")
        members[name] = _pool(name, member, local["pools"][name], target, errors)
        issues.update(f"pool[{i}].{code}" for code in errors)
        alias = member["model"]
        expected[alias] = expected.get(alias, False) or not target
    policy = local["ready_policy"]
    _require(policy in ("any", "all"))
    ready = (all if policy == "all" else any)(expected.values())
    if local["ready_by_model"] != expected or local["ready"] is not ready:
        issues.add("readiness_mismatch")
    strategy, effective = local["strategy"], local["effective_strategy"]
    _require(strategy in ("baseline", "load-aware", "token-aware"))
    if effective != dict.fromkeys(expected, strategy):
        issues.add("strategy_fallback")
    return {
        "instance": local["instance_id"],
        "local_revision": local["revision"],
        "domain": domain,
        "revision": revision,
        "members": members,
        "policy": (policy, strategy, effective, sorted(local["tokenizers"])),
    }


async def _sample(client, origin, key, args, issues, index, verify):
    try:
        async with asyncio.timeout(args.timeout):
            # Read the cached view first. A GET of /admin/fleet refreshes it.
            local, instance = await _get(client, origin, key, "status")
            _require(instance == local["instance_id"], "instance_changed")
            _require(local["shared_pools"] is True, "shared_pools_disabled")
            for reason in (local["fleet"]["error"], local["quota"]["policy_error"]):
                if reason is not None:
                    raise _Issue(reason if reason in _ACTION_ERRORS else "fleet_unavailable")
            _require(local["quota"]["available"] is True, "quota_unavailable")
            fleet, peer = await _get(client, origin, key, "fleet")
            _require(instance == peer, "instance_changed")
            row = _inspect(local, fleet, args, issues)
            if verify is not None:
                # Additional read-only checks must see the very same two snapshots.
                # Only stable, data-free reason codes belong in the public result.
                issues.update(verify(index, local, fleet))
            return row
    except _Issue as exc:
        issues.add(str(exc))
    except (TimeoutError, httpx.TimeoutException):
        issues.add("timeout")
    except (httpx.HTTPError, httpx.InvalidURL, OSError):
        issues.add("transport_error")
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        issues.add("invalid_response")


async def check(args, keys, *, verify=None):
    issues = [set() for _ in keys]
    previous = None
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=args.timeout
    ) as client:
        for _ in range(2):
            # Barrier between rounds ensures every first sample precedes every second.
            rows = await asyncio.gather(
                *(
                    _sample(client, origin, key, args, errors, i, verify)
                    for i, (origin, key, errors) in enumerate(
                        zip(args.base_url, keys, issues, strict=True)
                    )
                )
            )
            seen = {}
            valid = [row for row in rows if row]
            differences = {
                field + "_mismatch"
                for field in ("domain", "revision", "members", "policy")
                if any(row[field] != valid[0][field] for row in valid[1:])
            }
            for i, row in enumerate(rows):
                if not row:
                    continue
                first = seen.setdefault(row["instance"], i)
                if first != i:
                    issues[i].add("duplicate_instance")
                    issues[first].add("duplicate_instance")
                if previous and previous[i]:
                    for field, value in row.items():
                        if previous[i][field] != value:
                            issues[i].add(field + "_changed")
                issues[i].update(differences)
                if any(secret in row["revision"] for secret in keys):
                    issues[i].add("invalid_revision")
            previous = rows
    ok = not any(issues)
    return {
        "status": "pass" if ok else "fail",
        "mode": "resume" if args.resume_pool else "serving",
        "revision": rows[0]["revision"] if ok else None,
        "gateways": [{"index": i, "issues": sorted(errors)} for i, errors in enumerate(issues)],
    }


def add_origins(parser):
    parser.add_argument(
        "--base-url",
        required=True,
        type=_endpoint,
        action="append",
        help="direct private gateway origin, repeat for each gateway",
    )
    parser.add_argument(
        "--key-env",
        action="append",
        help="one admin key variable for all or one per origin in order",
    )
    parser.add_argument("--timeout", type=float, default=5, help="seconds per gateway per round")
    parser.set_defaults(resume_pool=None, revision=None)


def credentials(args):
    """Validate all direct origins and credential references before any call."""
    count = len(args.base_url)
    names = args.key_env or ["INFER_ADMIN_KEY"]
    if (
        not 2 <= count <= 32
        or len({httpx.URL(origin) for origin in args.base_url}) != count
        or len(names) not in (1, count)
        or not 0 < args.timeout <= 60
        or (args.resume_pool is not None and not _POOL.fullmatch(args.resume_pool))
        or (args.revision is not None and not _ID.fullmatch(args.revision))
        or not all(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,127}", name) for name in names)
    ):
        raise ValueError
    keys = [os.environ.get(name, "") for name in names]
    if not all(re.fullmatch(r"[!-~]{24,4096}", key) for key in keys):
        return None
    return keys * count if len(keys) == 1 else keys


def main(argv=None):
    parser = PrivateParser(prog="./di fleet-check", description=__doc__, allow_abbrev=False)
    add_origins(parser)
    parser.add_argument("--resume-pool", help="expect this shared pool drained, healthy and idle")
    parser.add_argument("--revision", help="expected shared revision")
    try:
        args = parser.parse_args(argv)
        keys = credentials(args)
        if keys is None:
            print(json.dumps({"status": "error", "reason": "invalid_credentials"}))
            return 2
    except (ValueError, httpx.InvalidURL):
        print(json.dumps({"status": "error", "reason": "invalid_arguments"}))
        return 2
    result = asyncio.run(check(args, keys))
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "pass")
