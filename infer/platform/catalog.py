"""Local pool discovery and atomic, revision-checked updates for POSIX hosts."""

import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import secrets
import stat
import sys
import tomllib
from contextlib import contextmanager, suppress
from pathlib import Path

_NAME = re.compile(r"[a-z][a-z0-9_-]{0,62}")
_FIELDS = {
    "id",
    "adapter",
    "version",
    "contract",
    "context_limit",
    "supports_tools",
    "model",
    "upstream_model",
    "base_url",
    "weight",
    "slots",
    "token_capacity",
    "metrics_url",
    "namespace",
    "api_key_env",
}
_MAX_FILE = 1024 * 1024
_MAX_TOTAL = 4 * _MAX_FILE
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def validate_endpoints(specs):
    """Reject double-counted capacity without resolving DNS or inspecting credentials."""
    import httpx

    seen = set()
    for spec in specs:
        url = httpx.URL(spec.base_url)
        host = url.host.lower().rstrip(".")
        with suppress(ValueError):
            host = str(ipaddress.ip_address(host))
        # HTTPX normalizes default ports and dot segments. Preserve path case
        # and escaped separators, which can identify distinct reverse proxies.
        endpoint = (url.scheme, host, url.port, url.raw_path.rstrip(b"/"))
        key = (endpoint, spec.upstream_model, spec.model)
        if key in seen:
            raise ValueError("Duplicate pool endpoint for the same model and upstream model")
        seen.add(key)


def _filename(name):
    if not _NAME.fullmatch(name):
        raise ValueError("Use a lowercase source name without a path or extension")
    return name + ".toml"


@contextmanager
def _directory(path: Path, *, create=False):
    """Pin each component before descending, including the input file's parents."""
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    # macOS exposes these system-owned directories through fixed root aliases.
    if (
        sys.platform == "darwin"
        and path.is_absolute()
        and parts[:1] in (("tmp",), ("var",), ("etc",))
    ):
        parts = ("private", *parts)
    fd = os.open("/" if path.is_absolute() else ".", _DIR_FLAGS)
    try:
        for index, part in enumerate(parts):
            if create and index == len(parts) - 1:
                with suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=fd)
            child = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(fd, name, *, active=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    source_fd = os.open(name, flags, dir_fd=fd)
    try:
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Catalog inputs must be regular files without links")
        if active and before.st_mode & 0o022:
            raise ValueError("Remove group and other write permissions from catalog files")
        with os.fdopen(source_fd, "rb", closefd=False) as source:
            data = source.read(_MAX_FILE + 1)
        after = os.fstat(source_fd)
    finally:
        os.close(source_fd)
    if len(data) > _MAX_FILE:
        raise ValueError("Catalog source exceeds 1 MiB")
    if before.st_mtime_ns != after.st_mtime_ns or len(data) != before.st_size:
        raise ValueError("File changed while reading. Retry with an atomic replacement")
    return data


def _snapshot(fd):
    files = {}
    size = 0
    directory = os.fstat(fd)
    if directory.st_mode & 0o022:
        raise ValueError("Remove group and other write permissions from the catalog directory")
    for name in sorted(os.listdir(fd)):
        if not name.lower().endswith(".toml"):
            continue
        if _filename(name[:-5]) != name:
            raise ValueError("Catalog files require the lowercase .toml extension")
        files[name] = _read(fd, name, active=True)
        size += len(files[name])
        if size > _MAX_TOTAL:
            raise ValueError("Catalog exceeds 4 MiB")
    if os.fstat(fd).st_mtime_ns != directory.st_mtime_ns:
        raise ValueError("Catalog changed during read. Retry the operation")
    return files


def _revision(files):
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def _decode(files, *, validate=False):
    if not files:
        raise ValueError("At least one pool source is required")
    seen = set()
    sources = {}
    specs = []
    for name, data in sorted(files.items()):
        try:
            doc = tomllib.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError(f"Invalid UTF-8 TOML in {name}") from None
        pools = doc.get("pools")
        if set(doc) != {"pools"} or not isinstance(pools, list) or not pools:
            raise ValueError(f"Expected only nonempty [[pools]] entries in {name}")
        for index, raw in enumerate(pools, 1):
            if not isinstance(raw, dict) or raw.keys() - _FIELDS:
                raise ValueError(f"Unsupported fields in {name} entry {index}")
            key = raw.get("id")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Missing or duplicate pool ID in {name} entry {index}")
            seen.add(key)
            if validate:
                from .config import parse_pool

                try:
                    specs.append(parse_pool(raw.copy()))
                except (ValueError, TypeError, KeyError, OverflowError):
                    # Provider errors can contain URL credentials or bad literal keys.
                    raise ValueError(
                        f"Invalid pool configuration in {name} entry {index}"
                    ) from None
        sources[name] = pools
    if validate:
        validate_endpoints(specs)
    return sources


def read_pools(directory: Path) -> list[dict]:
    """Read a complete raw generation. The caller validates and swaps all pools together."""
    try:
        with _directory(directory) as fd:
            fcntl.flock(fd, fcntl.LOCK_SH)
            sources = _decode(_snapshot(fd))
            return [pool for group in sources.values() for pool in group]
    except OSError:
        raise ValueError("Cannot read catalog. Check paths, permissions and links") from None


def _encode(pools):
    """Persist only schema fields, dropping comments and all other input text."""
    lines = []
    for pool in pools:
        lines.append("[[pools]]")
        for key, value in pool.items():
            if type(value) not in (str, int, float, bool):
                raise ValueError("Expected scalar pool settings")
            literal = json.dumps(value, ensure_ascii=False, allow_nan=False)
            literal = literal.replace("\x7f", r"\u007f")
            lines.append(f"{key} = {literal}")
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def _publish(fd, name, data):
    tmp = f".catalog-{secrets.token_hex(16)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    out = os.open(tmp, flags, 0o600, dir_fd=fd)
    try:
        with os.fdopen(out, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=fd)


def _execute(args):
    action = args.action
    write = action in ("add", "replace", "remove")
    name = _filename(args.name) if write else None
    if action in ("add", "replace"):
        with _directory(args.file.parent) as source:
            incoming = _read(source, args.file.name)
    with _directory(args.directory, create=action == "add") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        files = _snapshot(fd)
        current = _revision(files)
        if write:
            if args.revision is not None and args.revision != current:
                raise ValueError("Revision conflict. List the catalog before retrying")
            if action == "add" and name in files:
                raise ValueError("Source already exists. Use replace with the current revision")
            if action != "add" and name not in files:
                raise ValueError("Source does not exist")
            if action == "remove":
                del files[name]
            else:
                files[name] = _encode(_decode({name: incoming}, validate=True)[name])
                if len(files[name]) > _MAX_FILE or sum(map(len, files.values())) > _MAX_TOTAL:
                    raise ValueError("Catalog source or total size limit exceeded")
        try:
            sources = _decode(files, validate=True)
        except ValueError as error:
            raise ValueError(f"{error} (current revision {current})") from None
        if write:
            if _revision(_snapshot(fd)) != current:
                raise ValueError("Unexpected catalog change. Check for external writers")
            if action == "remove":
                os.unlink(name, dir_fd=fd)
            else:
                _publish(fd, name, files[name])
            os.fsync(fd)
        return {
            "revision": _revision(files),
            "pool_count": sum(map(len, sources.values())),
            "sources": {key: [p["id"] for p in pools] for key, pools in sources.items()},
        }


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("Invalid catalog arguments. See ./di catalog --help")


def main(argv=None):
    parser = _Parser(prog="./di catalog", description="Manage local inference pool sources")
    parser.add_argument("--directory", type=Path, default=Path("pools.d"))
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="list source files, pool IDs and revision")
    commands.add_parser("validate", help="check the complete catalog against the pool schema")
    for action in ("add", "replace", "remove"):
        command = commands.add_parser(action, help=f"{action} one source atomically")
        command.add_argument("name", help="source name without .toml")
        if action != "remove":
            command.add_argument("--file", type=Path, required=True)
        command.add_argument("--revision", required=action != "add")
    try:
        result = _execute(parser.parse_args(argv))
    except (ValueError, OSError) as error:
        reason = (
            str(error) if isinstance(error, ValueError) else "Check paths, permissions and links"
        )
        print(f"catalog: {reason}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
