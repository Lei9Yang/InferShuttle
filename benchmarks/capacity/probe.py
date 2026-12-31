"""Bounded, fixed-rate open-loop Chat Completions probe."""

import asyncio
import json
import random
import secrets
import time

from benchmarks.workload import payload

from .gateways import INSTANCE_HEADER, gateway_fingerprint, targets
from .report import (
    PREFIX_MODES,
    SOURCES,
    TEMPLATE_ID,
    VERSION,
    _record_number,
    label,
    number,
    prefix_id_for_seed,
)

PROFILES = ("short", "long", "mixed")
MAX_STREAM_BYTES = 4 * 1024 * 1024


def workload_order(profile, requests, seed):
    """Return the same class sequence for a recorded run and offline release validation."""
    number(requests, "requests", 1, 100_000, integer=True)
    number(seed, "seed", 0, 2**31 - 1, integer=True)
    if profile not in PROFILES or (profile == "mixed" and requests < 2):
        raise ValueError("expected short, long or mixed (mixed needs at least two requests)")
    if profile != "mixed":
        return [profile] * requests
    long = max(1, requests // 4)
    kinds = ["short"] * (requests - long) + ["long"] * long
    random.Random(seed).shuffle(kinds)
    return kinds


async def _read_stream(response, row, sent, events):
    """Use the serving codec so incomplete streams cannot pass a capacity check."""
    first = last = usage = None
    async for frame, visible, counts, done in events(
        response, MAX_STREAM_BYTES, row["model"], max_output=row["max_tokens"]
    ):
        if visible:
            now = time.monotonic()
            if first is None:
                first = now
                row["ttft_ms"] = (now - sent) * 1000
            else:
                last = now
        if counts is not None:
            # The codec validates counts. Read optional cache metadata only on usage events.
            usage = json.loads(frame.removeprefix(b"data: "))["usage"]
        if done:
            row["outcome"] = "ok"
    if usage is None:
        return
    tokens = usage["completion_tokens"]
    row["completion_tokens"] = tokens or None
    if tokens > 1 and first is not None and last is not None:
        row["tpot_ms"] = (last - first) * 1000 / (tokens - 1)
    prompt = row["prompt_tokens"] = usage["prompt_tokens"]
    details = usage.get("prompt_tokens_details")
    cached = usage.get("cached_tokens")
    if isinstance(details, dict):
        cached = details.get("cached_tokens", cached)
    if type(cached) is int and 0 <= cached <= prompt:
        row["cached_tokens"] = cached


async def _send(client, url, row, start, on_response, protocol):
    import httpx

    record = _record_number(row["prefix_id"], row["seq"])
    body = payload(row["model"], record, row["input_size"], row["max_tokens"])
    sent = time.monotonic()
    row["sent_ms"] = (sent - start) * 1000
    try:
        async with asyncio.timeout(row["timeout_s"]):
            async with client.stream(
                "POST",
                url,
                json=body,
                follow_redirects=False,
                timeout=row["timeout_s"],
                headers={"Accept": "text/event-stream", "Accept-Encoding": "identity"},
            ) as response:
                row["status"] = response.status_code
                row["gateway_fingerprint"] = gateway_fingerprint(
                    response.headers.get(INSTANCE_HEADER)
                )
                if on_response is not None:
                    try:
                        on_response(row["seq"], response)
                    except Exception as exc:
                        # A broken observer is not a failure of the measured endpoint.
                        raise RuntimeError("capacity response observer failed") from exc
                if response.status_code in (429, 503):
                    row["outcome"] = "rejected"
                elif response.status_code == 200:
                    row["outcome"] = "interrupted"  # changed only on a clean [DONE]
                    content_type = response.headers.get("content-type", "").split(";")[0]
                    if content_type.strip().lower() == "text/event-stream":
                        await _read_stream(response, row, sent, protocol.events)
    except (TimeoutError, httpx.TimeoutException):
        row["outcome"] = "timeout"
    except (httpx.HTTPError, protocol.UpstreamError, ValueError, OSError, RecursionError):
        # Never put transport exceptions, response text or headers into the sample.
        row["outcome"] = "interrupted" if row["status"] == 200 else "error"
    finally:
        row["end_ms"] = (time.monotonic() - start) * 1000


async def run_window(
    client=None,
    *,
    base_url=None,
    gateways=None,
    topology_id=None,
    model,
    pool,
    hardware,
    config_id,
    phase,
    window,
    rate,
    requests,
    profile="mixed",
    max_inflight=32,
    timeout_s=30,
    max_tokens=64,
    short_input=16,
    long_input=512,
    seed=1,
    source="unspecified",
    prefix_mode="unique",
    on_start=None,
    on_response=None,
):
    """Send one open-loop plan using a caller-owned httpx.AsyncClient.

    Optional synchronous hooks receive the monotonic origin (seconds) and each
    (seq, response) at header arrival. Avoid blocking or consuming the SSE stream.
    The probe never stores headers, identifiers or hook return values.
    """
    # Load the HTTP codec only for live traffic, before starting the arrival clock.
    from infer.platform import protocol

    routes, layout = targets(client, base_url, gateways, topology_id)
    if source not in SOURCES:
        raise ValueError("invalid measurement source")
    if prefix_mode not in PREFIX_MODES:
        raise ValueError("invalid prefix mode")
    meta = dict(
        model=model, pool=pool, hardware=hardware, config_id=config_id, phase=phase, window=window
    )
    for key, value in meta.items():
        label(value, key)
    number(rate, "rate", 0.01, 10_000)
    number(max_inflight, "max_inflight", 1, 1024, integer=True)
    number(timeout_s, "timeout_s", 0.001, 600)
    number(max_tokens, "max_tokens", 1, 4096, integer=True)
    number(short_input, "short_input", 0, 65_536, integer=True)
    number(long_input, "long_input", 0, 65_536, integer=True)
    if profile == "mixed" and short_input >= long_input:
        raise ValueError("mixed load requires short_input < long_input")
    kinds = workload_order(profile, requests, seed)
    if requests < len(routes):
        raise ValueError("each gateway must receive at least one planned request")
    prefix_id = (
        str(10**17 + secrets.randbelow(9 * 10**17))
        if prefix_mode == "unique"
        else prefix_id_for_seed(seed)
    )
    meta.update(
        **layout,
        schema_version=VERSION,
        source=source,
        prefix_mode=prefix_mode,
        prefix_id=prefix_id,
        template_id=TEMPLATE_ID,
        planned_count=requests,
        profile=profile,
        seed=seed,
        rate=rate,
        timeout_s=timeout_s,
        max_inflight=max_inflight,
        max_tokens=max_tokens,
    )
    rows = []
    active = 0

    async def send(row):
        nonlocal active
        try:
            target, url = routes[row["gateway_index"]]
            await _send(target, url, row, start, on_response, protocol)
        finally:
            active -= 1

    start = time.monotonic()
    if on_start is not None:
        on_start(start)
    async with asyncio.TaskGroup() as tasks:
        for i, kind in enumerate(kinds):
            planned_ms = i * 1000 / rate
            row = dict(
                **meta,
                seq=i,
                gateway_index=i % len(routes),
                gateway_fingerprint=None,
                workload=kind,
                input_size=long_input if kind == "long" else short_input,
                planned_ms=planned_ms,
                sent_ms=None,
                status=None,
                outcome="error",
                ttft_ms=None,
                tpot_ms=None,
                prompt_tokens=None,
                completion_tokens=None,
                cached_tokens=None,
            )
            rows.append(row)
            # A slow response must not postpone the next submission.
            await asyncio.sleep(max(0, planned_ms / 1000 - (time.monotonic() - start)))
            while (elapsed := (time.monotonic() - start) * 1000) < planned_ms:
                await asyncio.sleep((planned_ms - elapsed) / 1000)
            if active >= max_inflight:
                row.update(outcome="dropped", end_ms=elapsed)
            else:
                active += 1
                tasks.create_task(send(row))
    # Start the next window only after the last interarrival period and all outstanding work.
    await asyncio.sleep(max(0, requests / rate - (time.monotonic() - start)))
    return rows
