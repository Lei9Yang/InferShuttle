"""Sample only this experiment's GPUs and per-host vLLM counters, once a second."""

import contextlib
import json
import threading
import time

from benchmarks.service import snapshot


@contextlib.contextmanager
def monitor(gpus, port, folder, enabled=True, ceiling=None):
    busy = threading.Event()
    if not enabled:
        yield busy
        return
    import pynvml as nv

    cancel = threading.Event()
    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in gpus]

        def run():
            with (folder / "samples.jsonl").open("x") as f:
                while not cancel.is_set():
                    then = time.monotonic()
                    row = {"epoch_ns": time.time_ns(), "mono": then}
                    try:
                        row["gpus"] = [
                            {
                                "util": nv.nvmlDeviceGetUtilizationRates(h).gpu,
                                "mib": nv.nvmlDeviceGetMemoryInfo(h).used // (1024**2),
                                "mw": nv.nvmlDeviceGetPowerUsage(h),
                            }
                            for h in handles
                        ]
                        if ceiling and any(x["mib"] > ceiling for x in row["gpus"]):
                            busy.set()
                        row["metrics"] = snapshot(port)
                    except Exception as e:
                        row["error"] = type(e).__name__
                    row["ms"] = round((time.monotonic() - then) * 1000, 3)
                    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                    cancel.wait(max(0.1, 1 - (time.monotonic() - then)))

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            yield busy
        finally:
            cancel.set()
            t.join(timeout=7)
            if t.is_alive():
                raise TimeoutError("Sampler failed to drain")
    finally:
        nv.nvmlShutdown()
