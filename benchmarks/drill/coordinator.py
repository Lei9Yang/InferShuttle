"""Private, nonpersistent Redis-compatible process for loopback exercises."""

import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .harness import HOST, HarnessError, stop_child, wait_for

_BINARIES = ("valkey-server", "redis-server")


def server_binary(binary=None):
    if binary is None:
        for name in _BINARIES:
            if path := shutil.which(name):
                binary = os.path.abspath(path)
                break
    path = Path(binary or "")
    if not (
        path.is_absolute()
        and path.name in _BINARIES
        and path.is_file()
        and os.access(path, os.X_OK)
    ):
        raise HarnessError("Use --server with the absolute path to valkey-server or redis-server")
    return path


@contextmanager
def isolated_redis(binary, *, port=0, password=None):
    """Use only a child that reported a successful bind. Tests may reuse a freed port."""
    path = server_binary(binary)
    password = password or secrets.token_hex(24)
    if not re.fullmatch("[a-f0-9]{48}", password):
        raise ValueError("Invalid disposable password")
    with socket.socket() as sock:
        if port:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="di-coordinator-") as folder:
        # Keep secrets out of argv. Read only this child's startup log, never probe another DB.
        log = Path(folder) / "startup.log"
        with tempfile.TemporaryFile(dir=folder) as config, log.open("wb") as output:
            config.write(
                (
                    f"bind {HOST}\nport {port}\nprotected-mode yes\nrequirepass {password}\n"
                    'save ""\nappendonly no\ndaemonize no\n'
                ).encode()
            )
            config.seek(0)
            process = subprocess.Popen(
                [str(path), "-"],
                cwd=folder,
                stdin=config,
                stdout=output,
                stderr=subprocess.DEVNULL,
            )

            def ready():
                if process.poll() is not None:
                    raise HarnessError("Temporary coordinator failed to start")
                return b"Ready to accept connections" in log.read_bytes()

            try:
                wait_for(ready, "temporary coordinator startup")
                yield process, f"redis://:{password}@{HOST}:{port}/0"
            finally:
                stop_child(process)
