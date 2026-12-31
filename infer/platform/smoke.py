"""Check authenticated model discovery, chat and streaming without printing model text."""

import argparse
import asyncio
import ipaddress
import json
import os
import re
import secrets
import sys
import time
from urllib.parse import urlsplit

import httpx

from . import protocol

DEFAULT_URL = "http://127.0.0.1:14000/v1"
MAX_BYTES = 1 << 20


class SmokeError(Exception):
    """Only local, fixed descriptions or HTTP status codes may reach the CLI."""


def _endpoint(url):
    try:
        parts = urlsplit(url)
        if (
            not url.isascii()
            or any(not "!" <= c <= "~" or c in "?#\\%@" for c in url)
            or parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.port == 0
            or not re.fullmatch(
                r"(?:\[[a-fA-F0-9:.]+\]|[A-Za-z0-9_.-]+)(?::[0-9]+)?", parts.netloc
            )
            or not re.fullmatch(r"(?:/[a-zA-Z0-9_.~-]+)*/v1/?", parts.path)
            or {"..", "."}.intersection(parts.path.split("/"))
        ):
            raise ValueError
        if parts.scheme == "http" and not ipaddress.ip_address(parts.hostname).is_loopback:
            raise ValueError
    except ValueError:
        raise SmokeError("Use a loopback HTTP IP or trusted HTTPS URL ending in /v1") from None
    return url.rstrip("/")


def _check(response, *, stream=False):
    if response.status_code != 200:
        raise SmokeError(f"HTTP {response.status_code}")
    protocol.check_status(response, stream)


async def _discover(client, model):
    async with client.stream("GET", "models") as response:
        _check(response)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_BYTES:
                raise SmokeError("Model list too large")
            body.extend(chunk)
        result = protocol._object(body)
        rows = result.get("data")
        if "error" in result or not isinstance(rows, list):
            raise SmokeError("Invalid model list")
        if not any(isinstance(row, dict) and row.get("id") == model for row in rows):
            raise SmokeError("Requested model not listed")


def _trace(headers, trace_id):
    request_id = headers.get("x-request-id")
    parent = headers.get("traceparent")
    if "x-infershuttle-pool" in headers:
        if not parent or not re.fullmatch(r"[0-9a-f]{32}", request_id or ""):
            raise SmokeError("Missing or invalid gateway trace headers")
    if request_id is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id):
        raise SmokeError("Invalid request ID")
    if parent is not None:
        match = re.fullmatch(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}", parent)
        if not match or match[1] != trace_id or int(match[2], 16) == 0:
            raise SmokeError("Invalid or unrelated traceparent")
    # A response header can contain arbitrary text. Only display IDs generated here.
    return {"request_id_present": bool(request_id), "trace_id": trace_id if parent else None}


def _has_text(message):
    return any(
        isinstance(value := message.get(field), str) and value.strip()
        for field in ("content", "reasoning", "reasoning_content")
    )


def _ms(start):
    return round(1000 * (time.monotonic() - start), 2)


async def _stream(response, model, start):
    first_ms = None
    count = 0
    finished = False
    async for data, _, _, done in protocol.events(response, MAX_BYTES, model):
        if done:
            break  # The shared codec requires both a terminal choice and [DONE].
        choices = json.loads(data[5:])["choices"]
        if not choices:  # Optional usage-only event.
            continue
        choice = choices[0]
        if finished or choice.get("finish_reason") not in (None, "stop", "length"):
            raise SmokeError("Unexpected stream termination")
        finished = bool(choice.get("finish_reason"))
        if _has_text(choice.get("delta", {})):
            if first_ms is None:
                first_ms = _ms(start)
            count += 1
    if not count:
        raise SmokeError("No generated stream text")
    return {"first_text_ms": first_ms, "text_events": count, "done": True}


async def _chat(client, model, *, stream):
    trace_id = secrets.token_hex(16)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply only with OK."}],
        "max_tokens": 16,
        "stream": stream,
    }
    headers = {
        "traceparent": f"00-{trace_id}-{secrets.token_hex(8)}-01",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    client.cookies.clear()
    start = time.monotonic()
    async with client.stream(
        "POST", "chat/completions", json=payload, headers=headers
    ) as response:
        _check(response, stream=stream)
        result = _trace(response.headers, trace_id)
        if stream:
            result.update(await _stream(response, model, start))
        else:
            body, _ = await protocol.completion(response, MAX_BYTES, model)
            choice = json.loads(body)["choices"][0]
            if choice.get("finish_reason") not in ("stop", "length") or not _has_text(
                choice["message"]
            ):
                raise SmokeError("Missing or incomplete generated text")
        return {**result, "elapsed_ms": _ms(start)}


async def run(base_url, model, key, *, transport=None):
    """Use the same endpoint and credential for all three probes. No implicit retries."""
    base_url = _endpoint(base_url)
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./:-]{0,255}", model):
        raise SmokeError("Invalid model name")
    if not re.fullmatch(r"[!-~]{1,4096}", key):
        raise SmokeError("Missing or invalid API key in the selected variable")
    stage = "models"
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(30, connect=5),
            headers={"Authorization": "Bearer " + key, "Accept-Encoding": "identity"},
            transport=transport,
        ) as client:
            async with asyncio.timeout(30):
                await _discover(client, model)
            result = {"ok": True, "model_listed": True}
            for stage in ("non_stream", "stream"):
                async with asyncio.timeout(60):
                    result[stage] = await _chat(client, model, stream=stage == "stream")
            return result
    except SmokeError as exc:
        raise SmokeError(f"{stage} - {exc}") from None
    except (TimeoutError, httpx.TimeoutException):
        raise SmokeError(f"{stage} - timed out") from None
    except (httpx.HTTPError, httpx.InvalidURL, OSError):
        raise SmokeError(f"{stage} - connection or transport failure") from None
    except (protocol.UpstreamError, ValueError, RecursionError, TypeError, KeyError):
        raise SmokeError(f"{stage} - invalid or incomplete response") from None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./di smoke", description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--base-url", default=DEFAULT_URL, help=f"API base (default {DEFAULT_URL})"
    )
    parser.add_argument("--model", required=True, help="served model alias")
    parser.add_argument(
        "--key-env", default="INFER_API_KEY", help="name of the tenant key variable"
    )
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        # Do not echo a mistakenly pasted credential in an unknown option.
        parser.error("Unsupported option. Use --key-env with a variable name.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.key_env):
        parser.error("Invalid environment variable name")
    try:
        result = asyncio.run(run(args.base_url, args.model, os.getenv(args.key_env, "")))
    except SmokeError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0
