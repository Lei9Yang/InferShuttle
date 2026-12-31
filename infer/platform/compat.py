"""Declared routing constraints and an explicit, opt-in upstream compatibility probe."""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

import httpx


def needs_tools(data: dict) -> bool:
    """Include a conversation resuming from a tool, even without a fresh tool list."""
    if (
        data.get("tools")
        or data.get("tool_choice") not in (None, "none")
        or data.get("parallel_tool_calls") is True
    ):
        return True
    return any(
        isinstance(message, dict)
        and (
            message.get("role") == "tool"
            or message.get("tool_calls")
            or message.get("tool_call_id")
        )
        for message in data.get("messages") or ()
    )


def _limit(model, spec):
    if spec.context_limit is not None:
        return min(model.max_model_len, spec.context_limit)
    return model.max_model_len if model.contract else None


def mismatch(model, spec, *, tokens=0, tools=False) -> str | None:
    """Return a fixed rejection reason. No probing or tokenization in the request path."""
    if spec.model != model.id:
        return "model_mismatch"
    if model.contract:
        if not spec.contract:
            return "contract_missing"
        if model.contract != spec.contract:
            return "contract_mismatch"
    limit = _limit(model, spec)
    if limit is not None and tokens > limit:
        return "context_limit"
    if tools:
        if spec.supports_tools is False:
            return "tools_unsupported"
        if model.contract and spec.supports_tools is None:
            return "tools_unknown"
    return None


def describe(model, spec) -> dict:
    """Administrative summary of declarations, independent of transient health."""
    contract = "not_required"
    if model.contract:
        contract = (
            "missing"
            if not spec.contract
            else ("matched" if model.contract == spec.contract else "mismatch")
        )
    return {
        "evidence": "declared",
        "eligible": mismatch(model, spec) is None,
        "contract": contract,
        "context_limit": spec.context_limit,
        "effective_context_limit": _limit(model, spec),
        "supports_tools": spec.supports_tools,
        "tool_eligible": mismatch(model, spec, tools=True) is None,
    }


class _ProbeError(Exception):
    """Messages are fixed reason codes. Never carry arbitrary provider text."""


async def _request(client, spec, body=None):
    from .protocol import _object

    # Construct each request independently, including after a response sets cookies.
    headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
    if spec.api_key:
        headers["Authorization"] = "Bearer " + spec.api_key
    path = "/models" if body is None else "/chat/completions"
    request = httpx.Request(
        "GET" if body is None else "POST", spec.base_url + path, headers=headers, json=body
    )
    response = await client.send(request, stream=True, auth=None, follow_redirects=False)
    try:
        if response.status_code in (401, 403):
            raise _ProbeError("upstream_auth")
        if response.status_code in (429, 529):
            raise _ProbeError("upstream_busy")
        if response.status_code != 200:
            raise _ProbeError("upstream_status")
        mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
        if (
            mime != "application/json"
            or response.headers.get("content-encoding", "identity").lower() != "identity"
        ):
            raise _ProbeError("unexpected_response_type")
        limit = (1 << 20) if body is None else (64 << 10)
        if int(response.headers.get("content-length", "0")) > limit:
            raise _ProbeError("response_too_large")
        data = bytearray()
        async for part in response.aiter_bytes():
            if len(data) + len(part) > limit:
                raise _ProbeError("response_too_large")
            data.extend(part)
        # Match the serving protocol's duplicate-key and invalid-number checks.
        info = _object(data)
        if "error" in info:
            raise _ProbeError("invalid_response")
        return info
    finally:
        await response.aclose()


def _payload(model, spec, tools):
    body = {
        "model": spec.upstream_model,
        "messages": [{"role": "user", "content": "Reply only OK. /no_think"}],
        "stream": False,
        "max_tokens": min(64 if tools else 16, model.max_output_tokens),
    }
    if tools:
        body["messages"][0]["content"] = "Call verify_pool with no arguments. /no_think"
        function = {"name": "verify_pool", "parameters": {"type": "object", "properties": {}}}
        body["tools"] = [{"type": "function", "function": function}]
        body["tool_choice"] = {"type": "function", "function": {"name": "verify_pool"}}
    return body


def _check_chat(response, *, tools):
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _ProbeError("invalid_completion")
    item = choices[0]
    message = item.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise _ProbeError("invalid_message")
    if not tools:
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise _ProbeError("empty_text")
        return
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise _ProbeError("missing_tool_call")
    call = calls[0]
    function = call.get("function")
    if (
        item.get("finish_reason") != "tool_calls"
        or call.get("type") != "function"
        or not isinstance(call.get("id"), str)
        or not call["id"]
        or not isinstance(function, dict)
        or function.get("name") != "verify_pool"
        or not isinstance(function.get("arguments"), str)
        or json.loads(function["arguments"]) != {}
    ):
        raise _ProbeError("invalid_tool_call")


async def verify_pool(model, spec, *, tools=False, timeout=10, transport=None):
    """Perform bounded synthetic checks only on explicit invocation. Do not mutate routing."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive finite timeout")
    reason = mismatch(model, spec, tools=tools)
    # Older aliases have no per-request routing limit. A pool joining one still
    # needs to cover the configured model window unless explicitly restricted.
    required = _limit(model, spec) or model.max_model_len
    observed = {"models": None, "text": None, "tools": None, "advertised_context_limit": None}
    result = {
        "pool": spec.id,
        "required_context_limit": required,
        "declarations": describe(model, spec),
        "observed": observed,
        "status": "fail",
        "reason": reason,
    }
    if reason:
        return result
    stage = "models"
    try:
        async with (
            asyncio.timeout(timeout),
            httpx.AsyncClient(
                trust_env=False, follow_redirects=False, timeout=timeout, transport=transport
            ) as client,
        ):
            rows = (await _request(client, spec)).get("data")
            if not isinstance(rows, list):
                raise _ProbeError("invalid_model_list")
            row = next(
                (r for r in rows if isinstance(r, dict) and r.get("id") == spec.upstream_model),
                None,
            )
            if row is None:
                raise _ProbeError("model_not_listed")
            advertised = row.get("max_model_len")
            if type(advertised) is int and 0 < advertised < 2**31:
                observed["advertised_context_limit"] = advertised
                if required > advertised:
                    result["hint"] = (
                        f"Set context_limit = {advertised} or lower in this pool for short "
                        f"requests only, or use a backend supporting at least {required} tokens."
                    )
                    raise _ProbeError("advertised_context_too_small")
            observed["models"] = True
            for stage in ("text", "tools") if tools else ("text",):
                payload = _payload(model, spec, stage == "tools")
                _check_chat(await _request(client, spec, payload), tools=stage == "tools")
                observed[stage] = True
        result["status"] = "pass"
        return result
    except _ProbeError as exc:
        result["reason"] = str(exc)
    except (TimeoutError, httpx.TimeoutException):
        result["reason"] = "timeout"
    except (httpx.HTTPError, httpx.InvalidURL, OSError):
        result["reason"] = "transport"
    except (ValueError, RecursionError):
        result["reason"] = "invalid_response"
    observed[stage] = False
    return result


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("Invalid probe arguments")


def main(argv=None):
    from .config import load_config

    parser = _Parser(prog="./di verify-pool", description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/serve.toml"))
    parser.add_argument("--pool", required=True, help="one configured pool ID")
    parser.add_argument(
        "--tools", action="store_true", help="also request an inert function call"
    )
    parser.add_argument(
        "--timeout", type=float, default=10, help="total probe deadline in seconds"
    )
    try:
        args = parser.parse_args(argv)
        config = load_config(args.config)
        spec = next(p for p in config.pools if p.id == args.pool)
        result = asyncio.run(
            verify_pool(config.models[spec.model], spec, tools=args.tools, timeout=args.timeout)
        )
    except (ValueError, OSError, StopIteration, RecursionError):
        print("verify-pool: check arguments, configuration and credentials", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
