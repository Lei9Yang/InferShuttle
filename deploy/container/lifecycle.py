"""Loopback-only probes used by the container and Kubernetes preStop."""

import os
import sys
import time
from http.client import HTTPConnection, HTTPException


def probe(action: str) -> int:
    if action not in {"live", "drain"}:
        raise ValueError("expected live or drain")
    draining = action == "drain"
    conn = HTTPConnection("127.0.0.1", 14000, timeout=2)
    try:
        if draining:
            # Never put the credential on the command line or follow redirects.
            auth = {"Authorization": "Bearer " + os.environ["INFER_ADMIN_KEY"]}
            conn.request("POST", "/admin/drain", headers=auth)
        else:
            conn.request("GET", "/livez")
        with conn.getresponse() as response:
            if 200 <= response.status < 300:
                return 0
    except (HTTPException, OSError, KeyError):
        pass
    finally:
        conn.close()
        if draining:
            # Allow the Service and external proxies to observe readiness changes.
            time.sleep(5)
    print(f"gateway {action} probe failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(probe(sys.argv[1]))
