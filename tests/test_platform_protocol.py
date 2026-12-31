"""CPU-only OpenAI chat contract tests. No gateway, upstream or model required."""

import json
import unittest

import httpx
from starlette.requests import Request

from infer.platform.config import Model
from infer.platform.protocol import (
    InvalidRequest,
    UpstreamError,
    check_status,
    completion,
    events,
    read_input,
    validate,
)

MODEL = Model("chat", max_output_tokens=256, default_output_tokens=16)
USAGE = {"prompt_tokens": 13, "completion_tokens": 4, "total_tokens": 17}
TOOL_CALL = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "lookup", "arguments": "{}"},
}
DONE = b"data: [DONE]\n\n"


def request(*blocks, mime=b"application/json; charset=utf-8", encoding=b"identity"):
    chunks = iter(blocks)
    left = len(blocks)

    async def receive():
        nonlocal left
        left -= 1
        return {"type": "http.request", "body": next(chunks), "more_body": left > 0}

    return Request(
        {
            "type": "http",
            "headers": [(b"content-type", mime), (b"content-encoding", encoding)],
        },
        receive,
    )


class Segments(httpx.AsyncByteStream):
    def __init__(self, raw, size):
        self.raw = raw
        self.size = size

    async def __aiter__(self):
        for index in range(0, len(self.raw), self.size):
            yield self.raw[index : index + self.size]


def payload(**fields):
    return {
        "model": "chat",
        "messages": [{"role": "user", "content": "你好"}],
        **fields,
    }


def chunk(delta, finish=None, **fields):
    return {
        "model": "upstream",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        **fields,
    }


def frame(obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


async def stream(raw, *, size=23, limit=8192):
    response = httpx.Response(200, stream=Segments(raw, size))
    return [item async for item in events(response, limit, MODEL.id)]


class ClientContract(unittest.IsolatedAsyncioTestCase):
    async def test_body_strict_json_and_incremental_limit(self):
        raw = json.dumps(payload(), ensure_ascii=False).encode()
        self.assertEqual(await read_input(request(raw[:5], raw[5:]), len(raw)), payload())
        for req, expected in [
            (request(raw[:4], raw[4:], b" "), 413),
            (request(raw, mime=b"text/plain"), 415),
            (request(raw, encoding=b"gzip"), 415),
        ]:
            with self.assertRaises(InvalidRequest) as raised:
                await read_input(req, len(raw))
            self.assertEqual(raised.exception.status, expected)
        for invalid in (
            b'{"model":"chat","model":"other"}',
            b'{"usage":{"a":1,"a":2}}',
            b'{"temperature":NaN}',
            b'{"bad":-Infinity}',
            b'{"p":1e999}',
            b'{"text":"\\ud800"}',
            b'{"bad":"\xff"}',
            b"[]",
            b"{",
        ):
            with self.subTest(raw=invalid), self.assertRaises(InvalidRequest) as raised:
                await read_input(request(invalid), 1024)
            self.assertEqual(raised.exception.status, 400)

    def test_session_stays_local_and_budget_is_unambiguous(self):
        body = payload(metadata={"session_id": "turn-4"})
        self.assertEqual(validate(body, MODEL), "turn-4")
        self.assertNotIn("metadata", body)
        self.assertEqual(body["max_tokens"], 16)
        body = payload(
            max_completion_tokens=23, stream=True, stream_options={"include_usage": True}
        )
        self.assertIsNone(validate(body, MODEL))
        self.assertEqual(body["max_completion_tokens"], 23)
        self.assertNotIn("max_tokens", body)

    def test_assistant_replay_with_reasoning_tools_and_structured_text(self):
        for key in ("reasoning", "reasoning_content"):
            body = payload(
                messages=[
                    {"role": "user", "content": [{"type": "text", "text": "查库存"}]},
                    {"role": "assistant", "content": "稍等", key: "需要查询"},
                    {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
                    {"role": "tool", "tool_call_id": "call-1", "content": "2"},
                    {"role": "user", "content": "够吗？"},
                ],
                tools=[{"type": "function", "function": {"name": "lookup"}}],
            )
            with self.subTest(key=key):
                self.assertIsNone(validate(body, MODEL))
                self.assertEqual(body["messages"][2]["tool_calls"], [TOOL_CALL])

    def test_untrusted_extensions_and_invalid_shapes_rejected(self):
        for fields in [
            {"extra_headers": {"Authorization": "private"}},
            {"nvext": {"cache_salt": "untrusted"}},
            {"vllm_xargs": {"di_agent_kv": "untrusted"}},
            {"metadata": {"session_id": "a", "api_base": "private"}},
            {"metadata": {"session_id": "s" * 257}},
            {"messages": []},
            {"messages": [{"role": "user", "content": None}]},
            {"messages": [{"role": "admin", "content": "x"}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            {"messages": [{"role": "user", "content": "hi", "tool_calls": [TOOL_CALL]}]},
            {"tools": [{"type": "other"}]},
            {"max_tokens": 0},
            {"max_tokens": 257},
            {"max_tokens": True},
            {"max_tokens": 1, "max_completion_tokens": 3},
            {"n": 2},
            {"n": True},
            {"stream": 1},
            {"stream_options": {"include_usage": True}},
            {"stream": True, "stream_options": {"include_usage": 1}},
        ]:
            with self.subTest(fields=fields), self.assertRaises(InvalidRequest) as raised:
                validate(payload(**fields), MODEL)
            self.assertNotIn("private", str(raised.exception))


class UpstreamContract(unittest.IsolatedAsyncioTestCase):
    def test_status_retry_and_breaker_classification(self):
        cases = [
            # HTTP status, downstream status, retryable, count as a backend failure
            (400, 400, False, False),
            (413, 413, False, False),
            (422, 422, False, False),
            (429, 429, True, False),
            (529, 429, True, False),
            (301, 502, False, True),
            (401, 502, False, True),
            (500, 502, True, True),
            (502, 502, True, True),
            (503, 502, True, True),
            (504, 502, True, True),
        ]
        for code, status, retry, failed in cases:
            with self.subTest(code=code), self.assertRaises(UpstreamError) as raised:
                check_status(httpx.Response(code, text="private"), stream=False)
            error = raised.exception
            self.assertEqual((error.status, error.retry, error.failed), (status, retry, failed))
            self.assertNotIn("private", str(error))

    def test_mime_and_compression_guard(self):
        for streaming, mime in [(True, "text/event-stream"), (False, "application/json")]:
            headers = {"Content-Type": mime + "; charset=utf-8"}
            check_status(httpx.Response(200, headers=headers), streaming)
            with self.assertRaises(UpstreamError):
                check_status(httpx.Response(200, headers=headers), not streaming)
            headers["Content-Encoding"] = "gzip"
            with self.assertRaises(UpstreamError):
                check_status(
                    httpx.Response(200, headers=headers, stream=Segments(b"", 1)), streaming
                )

    async def test_tool_completion_alias_and_safe_usage(self):
        msg = {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]}
        obj = {
            "model": "upstream",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
            "usage": USAGE,
        }
        raw = json.dumps(obj).encode()
        body, usage = await completion(
            httpx.Response(200, stream=Segments(raw, 3)), len(raw), MODEL.id
        )
        self.assertEqual(json.loads(body), {**obj, "model": MODEL.id})
        self.assertEqual(usage, (13, 4))
        with self.assertRaises(UpstreamError):
            await completion(httpx.Response(200, content=raw), len(raw) - 1, MODEL.id)
        for usage in (
            None,
            {},
            {"prompt_tokens": 0, "completion_tokens": 3},
            {"prompt_tokens": True, "completion_tokens": 4},
            {"prompt_tokens": 1, "completion_tokens": -1},
            {"prompt_tokens": 7, "completion_tokens": 2**31},
        ):
            _, metered = await completion(
                httpx.Response(200, json={**obj, "usage": usage}), 4096, MODEL.id
            )
            self.assertIsNone(metered)

    async def test_split_utf8_crlf_multiline_and_usage_only_tail(self):
        chunks = [
            chunk({"role": "assistant"}),
            chunk({"reasoning": "思考"}),
            chunk({"reasoning_content": "推理"}),
            chunk({"content": "答案"}),
            chunk({"tool_calls": [TOOL_CALL]}),
            chunk({}, "tool_calls"),
            {"choices": [], "usage": USAGE},
        ]
        first = frame(chunks[0]).replace(b', "choices"', b',\ndata: "choices"')
        raw = (b": ping\n\n" + first + b"".join(frame(c) for c in chunks[1:]) + DONE).replace(
            b"\n", b"\r\n"
        )
        for size in (1, 7, len(raw)):
            result = await stream(raw, size=size, limit=len(raw))
            self.assertEqual(
                [item[1] for item in result], [False, True, True, True, True, False, False, False]
            )
            self.assertEqual(result[-2][2], (13, 4))
            self.assertEqual(result[-1], (DONE, False, None, True))
            for (data, _, _, done), expected in zip(result[:-1], chunks, strict=True):
                self.assertFalse(done)
                self.assertEqual(json.loads(data[6:]), {**expected, "model": MODEL.id})
        with self.assertRaises(UpstreamError):
            await stream(raw, size=7, limit=len(raw) - 1)

    async def test_terminal_dynamo_usage_and_supported_finish_reasons(self):
        for finish in ("stop", "length", "content_filter", "tool_calls"):
            data = frame(chunk({"content": "hello"}, finish, usage=USAGE))
            result = await stream(data + DONE)
            self.assertEqual(result[0][1:], (True, (13, 4), False))
            self.assertEqual(result[1], (DONE, False, None, True))

    async def test_error_terminal_does_not_count_as_success_or_escape(self):
        # Dynamo can express a worker failure in a choice on a 200 response.
        for finish in ("error", "error: private", "cancelled", "canceled", "abort", True):
            with self.subTest(finish=finish):
                bad = chunk({"role": "assistant", "content": ""}, finish)
                received = []
                with self.assertRaises(UpstreamError) as raised:
                    async for item in events(
                        httpx.Response(200, content=frame(bad) + DONE), 4096, MODEL.id
                    ):
                        received.append(item)
                self.assertEqual(received, [])
                self.assertTrue(raised.exception.failed)
                self.assertNotIn("private", str(raised.exception))
                choice = bad["choices"][0]
                choice["message"] = choice.pop("delta")
                with self.assertRaises(UpstreamError) as raised:
                    await completion(httpx.Response(200, json=bad), 4096, MODEL.id)
                self.assertTrue(raised.exception.failed)
                self.assertNotIn("private", str(raised.exception))

    async def test_stream_needs_terminal_and_done_and_no_upstream_error(self):
        end = frame(chunk({}, "stop"))
        for raw in [
            b"",
            DONE,
            end,
            end + b"data: [DONE]\n",
            frame(chunk({"content": "partial"})) + DONE,
            frame({"choices": [], "usage": USAGE}) + DONE,
            frame({"error": {"message": "private"}}) + DONE,
            frame(chunk([], "stop")) + DONE,
            b"data: not-json\n\n" + DONE,
            b'data: {"choices": [], "choices": []}\n\n' + DONE,
            b'data: {"choices": [1]}\n\n' + DONE,
        ]:
            with self.subTest(raw=raw), self.assertRaises(UpstreamError) as raised:
                await stream(raw)
            self.assertNotIn("private", str(raised.exception))

    async def test_invalid_nonstream_envelopes(self):
        for obj in (
            {"error": {"message": "private"}},
            {},
            {"choices": []},
            {"choices": [{"message": "text"}]},
            {"choices": [None]},
            {"choices": [{"message": {}}, {"message": {}}]},
        ):
            with self.subTest(obj=obj), self.assertRaises(UpstreamError):
                await completion(httpx.Response(200, json=obj), 1024, MODEL.id)
