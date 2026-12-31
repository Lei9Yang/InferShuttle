"""Minimal loopback client for readiness, OpenAI chat, SSE and KVCR probes."""

import http.client
import json
import time
import uuid

from .config import LOOPBACK


def request(
    port, path, payload=None, *, headers=None, token=None, timeout=15, stream=False, raw=False
):
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        if token:
            headers = {**(headers or {}), "Authorization": f"Bearer {token}"}
        data = None if payload is None else json.dumps(payload).encode()
        conn.request(
            "GET" if data is None else "POST",
            path,
            data,
            {"Content-Type": "application/json", **(headers or {})},
        )
        response = conn.getresponse()
        if response.status != 200:
            error = response.read(600).decode(errors="replace")
            raise RuntimeError(f"{port}{path}: HTTP {response.status}: {error}")
        if raw:
            return response.read().decode()
        if stream:
            if "text/event-stream" not in response.getheader("Content-Type", ""):
                raise RuntimeError("Expected text/event-stream")
            result = read_stream(response)
            deployment = response.getheader("x-litellm-model-id")
            if deployment:
                result["deployment"] = deployment
            return result
        return json.loads(response.read())
    finally:
        conn.close()


def read_stream(lines):
    pieces = []
    count = 0
    first = None
    usage = {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        item = line[5:].strip()
        if item == b"[DONE]":
            if not pieces:
                raise RuntimeError("Stream contained no assistant text or reasoning")
            return {"text": "".join(pieces), "chunks": count, "first": first, **usage}
        obj = json.loads(item)
        if "error" in obj:
            raise RuntimeError(f"Streaming error: {obj['error']}")
        if isinstance(obj.get("usage"), dict):
            for name in ("prompt_tokens", "completion_tokens"):
                value = obj["usage"].get(name)
                if isinstance(value, int) and value >= 0:
                    usage[name] = value
        for choice in obj.get("choices", []):
            value = visible_text(choice.get("delta", {}))
            if value:
                first = first or time.monotonic()
                pieces.append(value)
            count += 1
    raise RuntimeError("Incomplete SSE response (no [DONE])")


def visible_text(delta):
    return delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""


def models(port, timeout=4, token=None):
    return [x["id"] for x in request(port, "/v1/models", timeout=timeout, token=token)["data"]]


def wait_ready(services, port, model, timeout, token=None, *, guard=None):
    began = time.monotonic()
    until = began + timeout
    next_update = began + 30
    next_guard = began + 5
    last = "waiting for a registered model"
    while time.monotonic() < until:
        services.check()
        if guard and time.monotonic() >= next_guard:
            guard()
            next_guard = time.monotonic() + 5
        try:
            found = models(port, token=token)
            if model in found:
                return
            last = f"models={found!r}"
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as e:
            last = str(e)
        now = time.monotonic()
        if now >= next_update:
            print(f"  Waiting {int(now - began)}s for {model!r} on port {port}...", flush=True)
            next_update = now + 30
        time.sleep(1)
    raise TimeoutError(f"Port {port} model {model!r} not ready: {last}. Logs: {services.run}")


def chat(
    port,
    model,
    session,
    *,
    token=None,
    stream=False,
    prompt="Say hello in one sentence. /no_think",
):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 48,
        "stream": stream,
    }
    headers = {"x-litellm-session-id": session}
    start = time.monotonic()
    result = request(
        port,
        "/v1/chat/completions",
        body,
        headers=headers,
        token=token,
        stream=stream,
        timeout=120,
    )
    elapsed = round(1000 * (time.monotonic() - start), 1)
    if stream:
        first = round(1000 * (result["first"] - start), 1)
        return {
            "text": result["text"],
            "chunks": result["chunks"],
            "ttft_ms": first,
            "elapsed_ms": elapsed,
            **({"deployment": result["deployment"]} if "deployment" in result else {}),
        }
    message = result["choices"][0]["message"]
    if not visible_text(message):
        raise RuntimeError("No generated text")
    return {"text": visible_text(message), "elapsed_ms": elapsed}


def smoke(port, model, token=None):
    found = models(port, token=token)
    if model not in found:
        raise RuntimeError(f"Expected {model!r}, found {found}")
    session = uuid.uuid4().hex
    return {
        "model": model,
        "port": port,
        "non_stream": chat(port, model, session, token=token),
        "stream": chat(port, model, session, stream=True, token=token),
    }
