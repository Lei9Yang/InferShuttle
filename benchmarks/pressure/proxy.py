"""Test-process timing only, for LiteLLM 1.115.1. No changes to router decisions."""

import json
import os
import time
from functools import wraps
from importlib.metadata import version


def measure(out):
    if version("litellm") != "1.115.1":
        raise RuntimeError("The timing hooks are pinned to LiteLLM 1.115.1")
    from litellm.router_rust.core import RustCore, _Driver

    from infer.scheduler.policy import Scheduler

    run_steps, attempt, pick = RustCore._run_steps, _Driver.attempt, Scheduler.pick

    @wraps(run_steps)
    async def drive(self, driver, *args, **kwargs):
        driver.di_started = time.monotonic()
        return await run_steps(self, driver, *args, **kwargs)

    @wraps(attempt)
    async def serve(self, step):
        stamp = time.monotonic()
        start = getattr(self, "di_started", None)
        if start is not None:
            self.di_started = None
            print(json.dumps(dict(at=start, route_ms=(stamp - start) * 1000)), file=out)
        return await attempt(self, step)

    @wraps(pick)
    def score(self, candidates, snapshots, *args, **kwargs):
        result = pick(self, candidates, snapshots, *args, **kwargs)
        _, scores, _ = result
        high = {
            k: sum(r["kv"] > self.opts["kv_threshold"] for r in snapshots[k]["ranks"])
            for k in scores
        }
        print(json.dumps(dict(at=time.monotonic(), high=high)), file=out)
        return result

    RustCore._run_steps = drive
    _Driver.attempt = serve
    Scheduler.pick = score


if __name__ == "__main__":
    from litellm_cli.main import proxy_server

    with open(os.environ["DI_TIMING"], "a", buffering=1) as out:
        measure(out)
        proxy_server()
