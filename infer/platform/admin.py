"""Local or TLS-protected gateway operations. Use a single gateway address, not a load balancer."""

import argparse
import ipaddress
import json
import os
import re
import sys
import time
from urllib.parse import urlsplit

import httpx

_ACTION_ERRORS = frozenset(
    {
        "pool_unhealthy",
        "pool_probe_stale",
        "stale_revision",
        "drain_owner_mismatch",
        "contract_mismatch",
        "fleet_mismatch",
        "fleet_unavailable",
        "domain_uninitialized",
        "domain_changed",
        "policy_mismatch",
    }
)


def _endpoint(url):
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.port == 0
            or parts.path not in ("", "/")
            or parts.username is not None
            or any(c in url for c in "?#\\ \t\r\n")
        ):
            raise ValueError
        if parts.scheme == "http" and not ipaddress.ip_address(parts.hostname).is_loopback:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Use an HTTP loopback IP or a trusted HTTPS origin without credentials or path"
        ) from None
    return url.rstrip("/")


def _args(argv):
    parser = argparse.ArgumentParser(prog="./di admin", description=__doc__)
    parser.add_argument("--base-url", type=_endpoint, default="http://127.0.0.1:14000")
    parser.add_argument("--key-env", default="INFER_ADMIN_KEY")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    sub.add_parser("fleet-status", help="read the authoritative shared pool registry")
    for op in ("drain", "resume", "replace"):
        cmd = sub.add_parser("fleet-" + op, help=f"{op} one pool on ALL gateways")
        cmd.add_argument("--pool", required=True)
        cmd.add_argument("--owner", required=True, help="16-64 ASCII letters, digits, _ or -")
        cmd.add_argument("--revision", required=True, help="revision from fleet-status")
        if op == "drain":
            cmd.add_argument("--wait", type=int, metavar="SECONDS")
        if op == "replace":
            cmd.add_argument("--version", required=True)
            cmd.add_argument("--slots", type=int)
            cmd.add_argument("--token-capacity", type=int)
            cmd.add_argument("--contract")
            cmd.add_argument("--context-limit", type=int)
            cmd.add_argument("--supports-tools", action=argparse.BooleanOptionalAction)
    sub.add_parser("metrics")
    audit = sub.add_parser("audit", help="inspect recent operator changes on this process")
    audit.add_argument("--limit", type=int, default=50)
    traces = sub.add_parser("traces")
    traces.add_argument("--request-id")
    traces.add_argument("--trace-id")
    traces.add_argument("--limit", type=int, default=50)
    for action in ("drain", "resume", "reload"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--revision", help="reject changes since this status revision")
        if action != "reload":
            cmd.add_argument("--pool", help="without --pool, acts on this entire gateway")
            cmd.add_argument("--owner", help="guard a pool drain or match its owner on resume")
        if action == "drain":
            cmd.add_argument(
                "--wait", type=int, metavar="SECONDS", help="wait for zero in flight"
            )
    args = parser.parse_args(argv)
    if getattr(args, "pool", None) is not None and not re.fullmatch(
        r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", args.pool
    ):
        parser.error("Invalid pool ID")
    if getattr(args, "owner", None) is not None and (
        not args.pool or not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", args.owner)
    ):
        parser.error("Use --pool with a 16 to 64 character owner ID")
    if getattr(args, "wait", None) is not None and args.wait < 1:
        parser.error("Expected a positive --wait")
    if hasattr(args, "limit") and not 1 <= args.limit <= 256:
        parser.error("Expected --limit between 1 and 256")
    if getattr(args, "revision", None) is not None and not re.fullmatch(
        r"[a-f0-9]{32}", args.revision
    ):
        parser.error("Invalid --revision")
    return args


def _read(response):
    if response.status_code != 200:
        # Never print messages, identifiers or unknown codes from a proxy or backend.
        detail = ""
        if len(response.content) <= 16_384:
            try:
                reason = response.json()["error"]["code"]
            except (KeyError, TypeError, ValueError, RecursionError):
                reason = None
            if isinstance(reason, str) and reason in _ACTION_ERRORS:
                detail = f" ({reason})"
        raise RuntimeError(
            f"Gateway operation returned HTTP {response.status_code}{detail}. Check status."
        )
    return response.json()


def _operate(client, args):
    if args.action == "audit":
        return _read(client.get("/admin/audit", params={"limit": args.limit}))
    if args.action == "metrics":
        response = client.get("/metrics")
        if response.status_code != 200:
            raise RuntimeError(f"Metrics returned HTTP {response.status_code}")
        return response.text
    if args.action == "traces":
        params = {"limit": args.limit, "request_id": args.request_id, "trace_id": args.trace_id}
        return _read(client.get("/admin/traces", params={k: v for k, v in params.items() if v}))
    fleet = args.action.startswith("fleet-")
    status_path = "/admin/fleet" if fleet else "/admin/status"
    action = args.action.removeprefix("fleet-")
    if action == "status":
        return _read(client.get(status_path))
    pool = getattr(args, "pool", None)
    prefix = "/admin/fleet" if fleet else "/admin"
    path = f"{prefix}/pools/{pool}" if pool else prefix
    revision = args.revision or _read(client.get(status_path))["revision"]
    headers = {"If-Match": f'"{revision}"'}
    if getattr(args, "owner", None):
        headers["X-Drain-Owner"] = args.owner
    data = {}
    if action == "replace":
        for key in (
            "version",
            "slots",
            "token_capacity",
            "contract",
            "context_limit",
            "supports_tools",
        ):
            if (v := getattr(args, key)) is not None:
                data[key] = v
    state = _read(client.post(path + "/" + action, headers=headers, json=data))
    if not getattr(args, "wait", None):
        return state
    deadline = time.monotonic() + args.wait
    revision = state["revision"]
    while True:
        if state["revision"] != revision:
            raise RuntimeError("State changed while draining. Inspect status before continuing.")
        target = state["pools"][pool] if pool else state
        if not target["draining"]:
            raise RuntimeError("Drain no longer active")
        busy = target["in_flight"] if pool else state["admission"]["active"]
        if not busy:
            return state
        if time.monotonic() >= deadline:
            raise RuntimeError("Drain still active at timeout. Check status before shutdown.")
        time.sleep(0.1)
        state = _read(client.get(status_path))


def main(argv=None):
    args = _args(argv)
    key = os.environ.get(args.key_env, "")
    if not re.fullmatch(r"[!-~]{24,4096}", key):
        print("Missing or invalid admin/metrics key in the selected variable", file=sys.stderr)
        return 2
    try:
        with httpx.Client(
            base_url=args.base_url,
            trust_env=False,
            timeout=5,
            follow_redirects=False,
            headers={"Authorization": "Bearer " + key},
        ) as client:
            data = _operate(client, args)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (httpx.HTTPError, KeyError, ValueError, TypeError, OSError):
        print(
            "Gateway unreachable or invalid response. Verify status before retry.",
            file=sys.stderr,
        )
        return 1
    if isinstance(data, str):
        print(data, end="")
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
    return 0
