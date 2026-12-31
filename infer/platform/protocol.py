"""Bounded OpenAI text chat and SSE codec. Only explicit client fields are forwarded."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Model

_FIELDS = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "n",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "user",
    "metadata",
}
_MESSAGE_FIELDS = {
    "role",
    "content",
    "name",
    "tool_calls",
    "tool_call_id",
    "reasoning",
    "reasoning_content",
    "refusal",
}
_ROLES = ("system", "developer", "user", "assistant", "tool")


class InvalidRequest(Exception):
    def __init__(self, code, status=400):
        super().__init__(code)
        self.status = status
        self.code = code


class UpstreamError(Exception):
    def __init__(self, status=502, code="invalid_upstream_response", retry=False, failed=True):
        super().__init__(code)
        self.status = status
        self.code = code
        self.retry = retry
        self.failed = failed


def _distinct(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _finite(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("invalid JSON number")
    return number


def _object(raw):
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_distinct,
        parse_constant=_finite,
        parse_float=_finite,
    )
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    # Reject unmatched surrogate escapes before a tokenizer or the transport sees them.
    _encode(obj)
    return obj


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


async def read_input(request, limit):
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        raise InvalidRequest("expected_json", 415)
    if request.headers.get("content-encoding", "identity") != "identity":
        raise InvalidRequest("unsupported_encoding", 415)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            raise InvalidRequest("body_too_large", 413)
        raw.extend(chunk)
    try:
        return _object(raw)
    except (ValueError, RecursionError):
        raise InvalidRequest("invalid_json") from None


def validate(data: dict, model: Model):
    if set(data) - _FIELDS:
        raise InvalidRequest("unsupported_parameter")
    # Metadata can contain provider-specific keys in proxies. Use a session ID locally only.
    meta = data.pop("metadata", None)
    if meta is None:
        meta = {}
    if not isinstance(meta, dict) or set(meta) - {"session_id"}:
        raise InvalidRequest("unsupported_metadata")
    session = meta.get("session_id")
    if session is not None and (not isinstance(session, str) or not 1 <= len(session) <= 256):
        raise InvalidRequest("invalid_session")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("invalid_messages")
    for item in messages:
        if (
            not isinstance(item, dict)
            or item.get("role") not in _ROLES
            or set(item) - _MESSAGE_FIELDS
        ):
            raise InvalidRequest("invalid_message")
        content = item.get("content")
        if isinstance(content, list):
            if not content or any(
                not isinstance(part, dict)
                or set(part) != {"type", "text"}
                or part["type"] != "text"
                or not isinstance(part["text"], str)
                for part in content
            ):
                raise InvalidRequest("text_content_only")
        elif not isinstance(content, str) and not (
            content is None and item["role"] == "assistant" and item.get("tool_calls")
        ):
            raise InvalidRequest("invalid_message_content")
        if item.get("tool_calls") and (
            item["role"] != "assistant" or not isinstance(item["tool_calls"], list)
        ):
            raise InvalidRequest("invalid_tool_calls")
    if "tools" in data and (
        not isinstance(data["tools"], list)
        or any(
            not isinstance(t, dict)
            or t.get("type") != "function"
            or not isinstance(t.get("function"), dict)
            for t in data["tools"]
        )
    ):
        raise InvalidRequest("function_tools_only")
    if type(data.get("n", 1)) is not int or data.get("n", 1) != 1:
        raise InvalidRequest("only_n_1_supported")
    provided = [k for k in ("max_tokens", "max_completion_tokens") if k in data]
    if len(provided) > 1:
        raise InvalidRequest("duplicate_output_limit")
    if not provided:
        data["max_tokens"] = model.default_output_tokens
    elif (
        type(data[provided[0]]) is not int
        or not 1 <= data[provided[0]] <= model.max_output_tokens
    ):
        raise InvalidRequest("invalid_output_limit")
    if type(data.get("stream", False)) is not bool:
        raise InvalidRequest("invalid_stream")
    opts = data.get("stream_options", {})
    if (
        not isinstance(opts, dict)
        or set(opts) - {"include_usage"}
        or type(opts.get("include_usage", False)) is not bool
        or (opts and not data.get("stream"))
    ):
        raise InvalidRequest("invalid_stream_options")
    return session


def check_status(response, stream):
    code = response.status_code
    if code in (400, 413, 422):
        raise UpstreamError(code, "upstream_rejected_input", failed=False)
    if code in (429, 529):
        raise UpstreamError(429, "upstream_busy", retry=True, failed=False)
    if code != 200:
        raise UpstreamError(502, "upstream_unavailable", retry=code in (500, 502, 503, 504))
    mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if mime != ("text/event-stream" if stream else "application/json"):
        raise UpstreamError()
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise UpstreamError()


async def _chunks(response, limit):
    async for block in response.aiter_bytes():
        limit -= len(block)
        if limit < 0:
            raise UpstreamError(code="upstream_response_too_large")
        if block:
            yield block


async def _events(response, limit):
    """Frame multiline SSE data, even across split UTF-8 and CRLF transport chunks."""
    buf = bytearray()
    data = []
    done = False
    async for chunk in _chunks(response, limit):
        buf.extend(chunk)
        start = 0
        while (end := buf.find(b"\n", start)) >= 0:
            line = bytes(buf[start:end]).removesuffix(b"\r")
            start = end + 1
            if done:
                if line.strip() and not line.startswith(b":"):
                    raise UpstreamError(code="unexpected_stream_tail")
            elif line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            elif not line and data:
                event = b"\n".join(data)
                data.clear()
                done = event.strip() == b"[DONE]"
                yield event
        del buf[:start]
    if data or (buf and not (done and (not buf.strip() or buf.startswith(b":")))):
        raise UpstreamError(code="truncated_stream")


def _reply(raw, model):
    try:
        obj = _object(raw)
    except (ValueError, RecursionError):
        raise UpstreamError() from None
    choices = obj.get("choices")
    if (
        "error" in obj
        or not isinstance(choices, list)
        or len(choices) > 1
        or (choices and not isinstance(choices[0], dict))
    ):
        raise UpstreamError()
    reason = choices[0].get("finish_reason") if choices else None
    if reason is not None and reason not in (
        "stop",
        "length",
        "tool_calls",
        "function_call",
        "content_filter",
    ):
        raise UpstreamError(code="upstream_generation_failed")
    obj["model"] = model
    return obj


def _usage(obj, max_output=None):
    usage = obj.get("usage")
    if isinstance(usage, dict):
        counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if max_output is not None and type(counts[1]) is int and counts[1] > max_output:
            # The same count affects both quota settlement and TPOT. An impossible
            # value must not turn a slow or malformed response into an SLO pass.
            raise UpstreamError(code="invalid_upstream_usage")
        if all(type(v) is int and 0 <= v < 2**31 for v in counts) and counts[0] > 0:
            return counts
    return None


def _payload(message):
    if not isinstance(message, dict) or message.get("role") not in (None, "assistant"):
        raise UpstreamError()
    for field in ("content", "refusal", "reasoning", "reasoning_content"):
        if message.get(field) is not None and not isinstance(message[field], str):
            raise UpstreamError()
    tools = message.get("tool_calls")
    if tools is not None and (
        not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)
    ):
        raise UpstreamError()
    return any(
        message.get(k)
        for k in ("content", "reasoning", "reasoning_content", "tool_calls", "refusal")
    )


async def completion(response, limit, model, max_output=None):
    body = bytearray()
    async for block in _chunks(response, limit):
        body.extend(block)
    obj = _reply(body, model)
    if not obj["choices"]:
        raise UpstreamError()
    choice = obj["choices"][0]
    msg = choice.get("message")
    if (
        not _payload(msg)
        and msg.get("content") != ""
        and choice.get("finish_reason") != "content_filter"
    ):
        raise UpstreamError()
    return _encode(obj), _usage(obj, max_output)


async def events(response, limit, model, max_output=None):
    """Commit [DONE] only after a terminal choice and clean HTTP framing."""
    finished = False
    done = False
    async for raw in _events(response, limit):
        if raw.strip() == b"[DONE]":
            if not finished:
                raise UpstreamError(code="truncated_stream")
            done = True
            continue
        obj = _reply(raw, model)
        visible = False
        if obj["choices"]:
            if finished:
                raise UpstreamError(code="unexpected_stream_tail")
            choice = obj["choices"][0]
            visible = _payload(choice.get("delta", {}))
            finished = bool(choice.get("finish_reason"))
        yield b"data: " + _encode(obj) + b"\n\n", visible, _usage(obj, max_output), False
    if not done:
        raise UpstreamError(code="truncated_stream")
    yield b"data: [DONE]\n\n", False, None, True
