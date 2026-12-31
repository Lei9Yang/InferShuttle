"""Strict TOML contract. Never carry raw credentials into status, errors or repr()."""

from __future__ import annotations

import math
import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .catalog import read_pools, validate_endpoints
from .compat import mismatch
from .pools import PoolSpec


@dataclass(frozen=True)
class Server:
    host: str = "127.0.0.1"
    port: int = 14000
    admin_key_env: str = "INFER_ADMIN_KEY"
    metrics_key_env: str | None = None
    strategy: str = "load-aware"
    ready_policy: str = "any"
    probe_interval_s: float = 2
    probe_timeout_s: float = 1
    failure_threshold: int = 2
    recovery_threshold: int = 2
    cooldown_s: float = 5
    stale_s: float = 6
    max_queue: int = 128
    queue_timeout_s: float = 5
    request_timeout_s: float = 120
    first_token_timeout_s: float = 30
    shutdown_timeout_s: int = 30
    ttft_slo_ms: float = 0
    tpot_slo_ms: float = 0
    max_body_bytes: int = 1 << 20
    max_response_bytes: int = 16 << 20
    max_connections: int = 1024
    retry_on_failure: bool = True
    log_dir: Path | None = None
    otlp_endpoint: str | None = field(default=None, repr=False)
    catalog_dir: Path | None = None
    catalog_credentials: dict[str, str] = field(default_factory=dict, repr=False)
    reload_interval_s: float = 2
    redis_url_env: str | None = None
    redis_registration: str = "auto"
    redis_namespace: str = "infershuttle"
    redis_lease_s: float = 30
    redis_timeout_s: float = 1
    shared_pools: bool = False


@dataclass(frozen=True)
class Tenant:
    id: str
    models: tuple[str, ...]
    key: str = field(repr=False)
    max_concurrency: int = 0
    rpm: int = 0
    tpm: int = 0
    priority: int = 0
    secondary_key: str | None = field(default=None, repr=False)

    @property
    def credentials(self) -> tuple[str, ...]:
        return (self.key,) if self.secondary_key is None else (self.key, self.secondary_key)


@dataclass(frozen=True)
class Operator:
    id: str
    role: str
    key: str = field(repr=False)
    pools: tuple[str, ...] = ()


@dataclass(frozen=True)
class Model:
    id: str
    tokenizer_file: Path | None = None
    max_model_len: int = 32768
    max_output_tokens: int = 4096
    default_output_tokens: int = 256
    max_num_seqs: int = 8
    contract: str | None = None


@dataclass(frozen=True)
class Config:
    server: Server
    path: Path
    tenants: tuple[Tenant, ...]
    pools: tuple[PoolSpec, ...]
    models: dict[str, Model]
    admin_key: str = field(repr=False)
    metrics_key: str | None = field(repr=False)
    redis_url: str | None = field(default=None, repr=False)
    operators: tuple[Operator, ...] = ()


def _strict(raw, allowed, required=()):
    if not isinstance(raw, dict) or set(raw) - set(allowed) or set(required) - set(raw):
        raise ValueError("Missing or unsupported configuration field. See configs/serve.toml")


def _number(name, value, lo=0, hi=2**31 - 1, *, integer=True):
    if (
        type(value) not in ((int,) if integer else (int, float))
        or not lo <= value <= hi
        or not math.isfinite(value)
    ):
        raise ValueError(f"Invalid {name}, expected a number in [{lo}, {hi}]")
    return value


def _match(name, value, pattern=r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}"):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {name}")
    return value


def _alias(name):
    return _match("model ID", name, r"[A-Za-z0-9_][A-Za-z0-9_./:-]{0,127}")


def _env(name):
    return _match("key environment variable name", name, r"[A-Za-z_][A-Za-z0-9_]{0,127}")


def _secret(name, source, *, upstream=False):
    value = os.environ.get(_env(name), "")
    if not re.fullmatch(r"[!-~]{1,4096}" if upstream else r"[!-~]{24,4096}", value):
        minimum = 1 if upstream else 24
        # A misplaced credential can itself look like a valid environment variable name.
        raise ValueError(
            f"{source} must reference a printable ASCII key of {minimum}–4096 characters"
        )
    return value


def _path(parent: Path, value) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("Expected a non-empty path")
    return Path(os.path.abspath(parent / value))


def parse_pool(raw: dict, *, resolve_key: bool = False) -> PoolSpec:
    """Validate catalog entries offline. Only the serving process resolves credentials."""
    required = {"id", "model", "upstream_model", "base_url"}
    optional = {
        "metrics_url",
        "namespace",
        "api_key_env",
        "weight",
        "slots",
        "token_capacity",
        "adapter",
        "version",
        "contract",
        "context_limit",
        "supports_tools",
    }
    _strict(raw, required | optional, required)
    spec = raw.copy()
    _match("pool ID", spec["id"])
    _alias(spec["model"])
    _match("upstream model", spec["upstream_model"], r"[A-Za-z0-9_./:-]{1,256}")
    for key in ("weight", "slots", "token_capacity"):
        if key in spec:
            _number(key, spec[key], int(key != "token_capacity"))
    if "api_key_env" in spec:
        name = _env(spec.pop("api_key_env"))
        if resolve_key:
            spec["api_key"] = _secret(name, "api_key_env", upstream=True)
    return PoolSpec(**spec)


def _server(raw, parent):
    _strict(raw, {f.name for f in fields(Server)})
    opts = raw.copy()
    for key in ("log_dir", "catalog_dir"):
        if key in opts:
            opts[key] = _path(parent, opts[key])
    server = Server(**opts)
    _match("listen host", server.host, r"[a-zA-Z0-9_.:-]{1,253}")
    _number("port", server.port, 1, 65535)
    if server.strategy not in ("baseline", "load-aware", "token-aware"):
        raise ValueError("Unknown routing strategy")
    if server.ready_policy not in ("any", "all"):
        raise ValueError("ready_policy must be any or all")
    for key in ("failure_threshold", "recovery_threshold", "shutdown_timeout_s"):
        _number(key, getattr(server, key), 1, 86400)
    _number("max_queue", server.max_queue, 0, 100000)
    _number("max_connections", server.max_connections, 2, 1000000)
    for key in ("max_body_bytes", "max_response_bytes"):
        _number(key, getattr(server, key), 1, 1 << 30)
    for key in (
        "probe_interval_s",
        "probe_timeout_s",
        "cooldown_s",
        "stale_s",
        "request_timeout_s",
        "first_token_timeout_s",
        "reload_interval_s",
        "redis_lease_s",
        "redis_timeout_s",
    ):
        _number(key, getattr(server, key), 0.001, 86400, integer=False)
    for key in ("queue_timeout_s", "ttft_slo_ms", "tpot_slo_ms"):
        _number(key, getattr(server, key), integer=False)
    if type(server.retry_on_failure) is not bool:
        raise ValueError("retry_on_failure must be true or false")
    _match("quota namespace", server.redis_namespace, r"[A-Za-z0-9_.:-]{1,96}")
    if server.redis_url_env is not None:
        _env(server.redis_url_env)
    if server.redis_registration not in ("auto", "join"):
        raise ValueError("redis_registration must be auto or join")
    if server.redis_registration == "join" and not server.redis_url_env:
        raise ValueError("Joining an existing domain requires redis_url_env")
    if type(server.shared_pools) is not bool or (
        server.shared_pools and (server.catalog_dir or not server.redis_url_env)
    ):
        raise ValueError("shared_pools requires a Redis URL and a static set of pool IDs")
    if server.otlp_endpoint is not None:
        value = server.otlp_endpoint
        if not isinstance(value, str) or any(c in value for c in "?#@\\ \r\n\t"):
            raise ValueError("Invalid OTLP endpoint")
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.port == 0:
            raise ValueError("Invalid OTLP endpoint")
    if not isinstance(server.catalog_credentials, dict):
        raise ValueError("Expected a table of approved catalog credentials")
    for name, endpoint in server.catalog_credentials.items():
        _env(name)
        if not isinstance(endpoint, str) or not endpoint.endswith("/v1"):
            raise ValueError("Catalog credentials must be bound to an exact API base URL")
    return server


def _tenant(raw) -> Tenant:
    required = {"id", "models", "key_env"}
    optional = {"secondary_key_env", "max_concurrency", "rpm", "tpm", "priority"}
    _strict(raw, required | optional, required)
    _match("tenant ID", raw["id"])
    if not isinstance(raw["models"], list) or not raw["models"]:
        raise ValueError("Tenant requires an explicit nonempty list of models")
    opts = raw.copy()
    opts["models"] = tuple(_alias(m) for m in raw["models"])
    opts["key"] = _secret(opts.pop("key_env"), "key_env")
    if "secondary_key_env" in opts:
        opts["secondary_key"] = _secret(opts.pop("secondary_key_env"), "secondary_key_env")
    tenant = Tenant(**opts)
    for key in ("max_concurrency", "rpm", "tpm"):
        _number(key, getattr(tenant, key))
    _number("priority", tenant.priority, 0, 100)
    return tenant


def _operators(entries, pool_ids: set[str]) -> tuple[Operator, ...]:
    if len(entries) > 64:
        raise ValueError("At most 64 operators are allowed")
    reserved = {"admin", "shared-admin"}
    operators = []
    for entry in entries:
        required = {"id", "role", "key_env"}
        _strict(entry, required | {"pools"}, required)
        name = _match("operator ID", entry["id"], r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
        if name in reserved:
            raise ValueError("Reserved or duplicate operator ID")
        reserved.add(name)
        role = entry["role"]
        if role not in ("viewer", "maintainer", "admin"):
            raise ValueError("Invalid operator role")
        scope = entry.get("pools", [])
        if role == "maintainer":
            if (
                not isinstance(scope, list)
                or not scope
                or any(not isinstance(p, str) or p not in pool_ids for p in scope)
                or len(scope) != len(set(scope))
            ):
                raise ValueError(
                    "Maintainers must name a nonempty list of unique configured pools"
                )
        elif "pools" in entry:
            raise ValueError("Only maintainers can have a pool scope")
        key = _secret(entry["key_env"], "operator key_env")
        operators.append(Operator(name, role, key, tuple(scope)))
    return tuple(operators)


def _strings(value):
    """Walk only validated TOML, including labels from catalog entries."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield name
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _protect_operators(raw, config: Config, keys: list[str]) -> None:
    server = config.server
    assigned = {
        server.admin_key_env,
        server.metrics_key_env,
        server.redis_url_env,
        *server.catalog_credentials,
        *(item.get("api_key_env") for item in raw["pools"]),
        *(item["key_env"] for item in raw["tenants"]),
        *(item.get("secondary_key_env") for item in raw["tenants"]),
    }
    for item in raw["operators"]:
        if item["key_env"] in assigned:
            raise ValueError("Use a separate environment variable per operator")
        assigned.add(item["key_env"])

    # Operator IDs can appear in audit events. Keep secrets out of them and
    # prevent a misplaced operator key becoming a label, alias or endpoint.
    credentials = set(keys)
    credentials.update(p.api_key for p in config.pools if p.api_key)
    credentials.update(os.environ.get(name, "") for name in server.catalog_credentials)
    if config.redis_url:
        password = unquote(urlsplit(config.redis_url).password or "")
        if any(op.key == password for op in config.operators):
            raise ValueError("Use separate credentials for Redis and operators")
        credentials.add(password)
    for op in config.operators:
        if op.id in credentials or any(k in op.id for k in credentials if len(k) >= 24):
            raise ValueError("Operator IDs must not contain credentials")
    for label in _strings(raw):
        if (len(label) >= 24 and label in credentials) or any(
            op.key in label for op in config.operators
        ):
            raise ValueError("Do not place credentials in configuration labels")


def _model(raw, parent) -> Model:
    _strict(raw, {f.name for f in fields(Model)}, {"id"})
    opts = raw.copy()
    _alias(opts["id"])
    if "tokenizer_file" in opts:
        opts["tokenizer_file"] = _path(parent, opts["tokenizer_file"])
        if not opts["tokenizer_file"].is_file():
            raise ValueError("Missing local tokenizer_file")
    model = Model(**opts)
    if model.contract is not None:
        _match("model compatibility ID", model.contract)
    for key in ("max_model_len", "max_output_tokens", "default_output_tokens", "max_num_seqs"):
        _number(key, getattr(model, key), 1)
    if not model.default_output_tokens <= model.max_output_tokens <= model.max_model_len:
        raise ValueError("Require default_output_tokens <= max_output_tokens <= max_model_len")
    return model


def load_config(path: Path) -> Config:
    """Resolve a complete snapshot before anything is published to the routing loop."""
    path = path.absolute()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        raise ValueError("Invalid serving TOML") from None
    _strict(raw, {"server", "tenants", "pools", "models", "operators"}, {"tenants"})
    server = _server(raw.get("server", {}), path.parent)
    for key in ("tenants", "pools", "models", "operators"):
        if not isinstance(raw.get(key, []), list):
            raise ValueError(f"Expected an array of {key}")
    tenants = tuple(_tenant(t) for t in raw["tenants"])
    if not tenants or len({t.id for t in tenants}) != len(tenants):
        raise ValueError("Provide one or more unique tenants")
    admin = _secret(server.admin_key_env, "admin_key_env")
    metrics = (
        _secret(server.metrics_key_env, "metrics_key_env")
        if server.metrics_key_env is not None
        else None
    )
    entries = raw.setdefault("pools", [])
    if server.catalog_dir:
        sources = read_pools(server.catalog_dir)
        if not sources:
            raise ValueError("Refusing empty catalog")
        for entry in sources:
            if "api_key_env" in entry:
                approved = server.catalog_credentials.get(_env(entry["api_key_env"]))
                if not approved or approved != entry.get("base_url"):
                    raise ValueError("Catalog credential is not approved for this upstream")
        entries.extend(sources)
    pools = tuple(parse_pool(p, resolve_key=True) for p in entries)
    pool_ids = {p.id for p in pools}
    if not pools or len(pool_ids) != len(pools):
        raise ValueError("Provide one or more unique pool IDs")
    validate_endpoints(pools)
    if server.shared_pools and any(not p.version for p in pools):
        raise ValueError("Each shared pool requires a version")
    operators = _operators(raw.get("operators", []), pool_ids)
    keys = [admin, *(key for t in tenants for key in t.credentials), *(o.key for o in operators)]
    if metrics is not None:
        keys.append(metrics)
    if len(set(keys)) != len(keys):
        raise ValueError("Admin, metrics, tenant and operator keys must all be distinct")
    if any(p.api_key in keys for p in pools) or any(
        os.environ.get(name) in keys for name in server.catalog_credentials
    ):
        raise ValueError("Use separate credentials for upstreams")
    aliases = {p.model for p in pools}
    if any(set(t.models) - aliases for t in tenants):
        raise ValueError("A permitted tenant model has no configured pool")
    models = {name: Model(name) for name in sorted(aliases)}
    declared = set()
    for item in raw.get("models", []):
        model = _model(item, path.parent)
        if model.id in declared or model.id not in aliases:
            raise ValueError("Duplicate or unserved model definition")
        declared.add(model.id)
        models[model.id] = model
    if server.shared_pools:
        # Registering an unusable initial manifest would persist the mistake in Redis
        # and fence a corrected replica on restart. Check before touching the store.
        compatible = {p.model for p in pools if not mismatch(models[p.model], p)}
        if any(set(t.models) - compatible for t in tenants):
            raise ValueError("Each authorized model needs a compatible shared pool")
    redis_url = None
    if server.redis_url_env:
        redis_url = os.environ.get(server.redis_url_env, "")
        try:
            uri = urlsplit(redis_url)
            if (
                uri.scheme not in ("redis", "rediss")
                or not uri.hostname
                or uri.port == 0
                or uri.query
                or uri.fragment
                or not re.fullmatch(r"/[0-9]*|", uri.path)
                or any(ord(c) < 33 or ord(c) > 126 for c in redis_url)
                or redis_url in keys
                or any(p.api_key == redis_url for p in pools)
            ):
                raise ValueError
        except ValueError:
            raise ValueError("Set the quota Redis URL in its own environment variable") from None
    config = Config(server, path, tenants, pools, models, admin, metrics, redis_url, operators)
    if operators:
        _protect_operators(raw, config, keys)
    return config
