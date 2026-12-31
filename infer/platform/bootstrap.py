"""Create a new Redis domain or verify an existing one without changing its state."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .admission import AdmissionError
from .config import Config, load_config
from .coordination import member
from .fleet import RedisFleet
from .quota import RedisQuota
from .routing import Routes


async def init_domain(config: Config) -> dict:
    """Use the same atomic registration checks as serving. No probes or watchers."""
    if not config.redis_url:
        raise ValueError("Redis is required for domain initialization")
    # Match `serve --check` before pinning a policy. In particular, a corrupt
    # tokenizer must not be registered and fence the corrected file on restart.
    Routes(config)
    server = config.server
    quota = RedisQuota.from_url(
        config.redis_url,
        namespace=server.redis_namespace,
        lease_s=server.redis_lease_s,
        timeout_s=server.redis_timeout_s,
    )
    try:
        quota.configure(config)
        if not server.shared_pools:
            result = await quota.register(initialize=True)
            return {"mode": "quota", "revision": None, **result}
        fleet = RedisFleet(quota, [member(pool) for pool in config.pools])
        try:
            state = await fleet.start(initialize=True)
            return {
                "mode": "shared_pools",
                "created": state["created"],
                "domain_id": state["domain_id"],
                "revision": state["revision"],
            }
        finally:
            await fleet.close()
    finally:
        await quota.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="./di init-domain", description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Gateway configuration TOML")
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(init_domain(load_config(args.config)))
    except AdmissionError as exc:
        print(f"Domain initialization refused ({exc.reason})", file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("Check the gateway configuration, credentials and redis_url_env", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
