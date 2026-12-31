"""Public gateway layout, anonymous acknowledgements and private HTTP origins."""

import hashlib
import ipaddress
import re
from urllib.parse import urlsplit

MAX_GATEWAYS = 32
INSTANCE_HEADER = "X-InferShuttle-Instance"


def gateway_fingerprint(instance_id):
    """Map a gateway's per-process instance receipt to the same public ID as the control plane."""
    if not isinstance(instance_id, str) or not re.fullmatch(r"[0-9a-f]{32}", instance_id):
        return None
    return hashlib.sha256(("infershuttle-instance:" + instance_id).encode()).hexdigest()[:24]


def gateway_layout(count, topology_id=None):
    if type(count) is not int or not 1 <= count <= MAX_GATEWAYS:
        raise ValueError(f"expected 1 to {MAX_GATEWAYS} gateway endpoints")
    if count > 1 or topology_id is not None:
        if not isinstance(topology_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", topology_id
        ):
            raise ValueError("provide a public topology ID for this ordered gateway set")
    return dict(
        gateway_scope="fleet" if count > 1 else "single",
        gateway_count=count,
        gateway_policy="round-robin" if count > 1 else "single",
        topology_id=topology_id,
    )


def read_layout(item):
    layout = gateway_layout(item.get("gateway_count", 1), item.get("topology_id"))
    # Original single-gateway v1 samples and reports lacked all four fields.
    if any(k in item for k in layout) and not all(item.get(k) == v for k, v in layout.items()):
        raise ValueError("inconsistent gateway layout")
    return layout


def validate_assignment(row):
    count = read_layout(row)["gateway_count"]
    index = row.get("gateway_index", 0 if count == 1 else None)
    if type(index) is not int or index != row["seq"] % count:
        raise ValueError("gateway_index does not match the global request sequence")
    receipt = row.get("gateway_fingerprint")
    if receipt is not None and (
        not isinstance(receipt, str)
        or not re.fullmatch(r"[0-9a-f]{24}", receipt)
        or row.get("status") is None
        or row.get("sent_ms") is None
    ):
        raise ValueError("invalid gateway receipt")


def _origin(url):
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise ValueError("invalid API origin") from exc
    if not host or parts.scheme not in ("http", "https") or port == 0:
        raise ValueError("invalid API origin")
    if parts.scheme == "http" and host not in ("127.0.0.1", "::1"):
        raise ValueError("use HTTPS or a literal loopback address")
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        host = host.lower().rstrip(".")
    return parts.scheme, host, port or (443 if parts.scheme == "https" else 80)


def endpoints(base_urls):
    """Validate the complete ordered set before issuing any authenticated request."""
    import httpx

    seen = set()
    result = []
    for url in base_urls:
        if not isinstance(url, str) or re.search(r"[^!-~]|[?#@%\\]", url):
            raise ValueError("expected an API base URL without credentials or query")
        try:
            parsed = httpx.URL(url)
            origin = _origin(url)
            path = urlsplit(url).path.removesuffix("/")
        except (ValueError, httpx.InvalidURL) as exc:
            raise ValueError("invalid gateway URL, use HTTPS or literal loopback HTTP") from exc
        if (
            parsed.userinfo
            or parsed.host is None
            or _origin(str(parsed)) != origin
            or not path.endswith("/v1")
            or (len(base_urls) > 1 and path != "/v1")
            or any(segment in (".", "..") for segment in path.split("/"))
        ):
            raise ValueError("expected a gateway API root ending in /v1")
        if origin in seen:
            raise ValueError("duplicate gateway origin")
        seen.add(origin)
        result.append(url.rstrip("/") + "/chat/completions")
    return result


def targets(client, base_url, gateways, topology_id):
    if gateways is None:
        gateways = [(client, base_url)]
    elif (
        client is not None
        or base_url is not None
        or not isinstance(gateways, (tuple, list))
        or len(gateways) < 2
    ):
        raise ValueError("pass either client and base_url or multiple gateways")
    layout = gateway_layout(len(gateways), topology_id)
    if not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in gateways):
        raise ValueError("each gateway requires a client and API base URL")
    clients, urls = zip(*gateways, strict=True)
    paths = endpoints(urls)
    if len({id(c) for c in clients}) != len(clients) or any(c is None for c in clients):
        raise ValueError("provide one independent HTTP client per gateway")
    for c, url in gateways:
        bound = getattr(c, "base_url", None)
        if bound and str(bound) and _origin(str(bound)) != _origin(url):
            raise ValueError("client belongs to a different gateway origin")
    return tuple(zip(clients, paths, strict=True)), layout
