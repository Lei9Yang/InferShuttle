"""Small HTTP tool-loop replay. One private gateway and one dedicated worker."""

import hashlib
import http.client
import itertools
import json
import time

from agent_kv import AgentKV
from agent_kv.bridge import openai_options
from infer.config import LOOPBACK, tokenizer_path

from .workload import TOOLS, Task, parse_call


def issue(cfg, key, token, turn, messages, limit, returned):
    return issue_sse(
        cfg["gateway"]["port"],
        cfg["model"]["alias"],
        turn.request_id,
        openai_options(turn, key),
        messages,
        limit,
        returned,
        token=token,
        expected="cluster-b",
    )


def issue_sse(
    port, model, request_id, options, messages, limit, returned, *, token=None, expected=None
):
    """The single-replica and DP replays share SSE decoding and timing boundaries."""
    body = dict(
        model=model,
        messages=messages,
        tools=TOOLS,
        max_tokens=limit,
        chat_template_kwargs={"enable_thinking": False},
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        **options["extra_body"],
    )
    headers = {
        **options["extra_headers"],
        "Content-Type": "application/json",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    c = http.client.HTTPConnection(LOOPBACK, port, timeout=160)
    pieces = []
    tool_name = ""
    tool_args = ""
    call_id = ""
    usage = {}
    first = None
    start = time.monotonic()
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), headers=headers)
        r = c.getresponse()
        if r.status != 200:
            error = r.read().decode(errors="replace")
            raise RuntimeError(f"HTTP {r.status}: {error[:220]}")
        deployment = r.getheader("x-litellm-model-id")
        if expected is not None and deployment != expected:
            raise RuntimeError(f"Unexpected deployment {deployment}")
        for line in r:
            if not line.startswith(b"data:"):
                continue
            part = line[5:].strip()
            if part == b"[DONE]":
                break
            obj = json.loads(part)
            if "error" in obj:
                raise RuntimeError("SSE error: " + str(obj["error"])[:160])
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                calls = delta.get("tool_calls") or []
                if text or calls:
                    first = first or time.monotonic()
                pieces.append(text)
                for call in calls:
                    f = call.get("function") or {}
                    call_id = call.get("id") or call_id
                    tool_name += f.get("name") or ""
                    tool_args += f.get("arguments") or ""
        else:
            raise RuntimeError("Truncated HTTP response")
        end = time.monotonic()
    finally:
        c.close()
    if first is None or not usage.get("prompt_tokens"):
        raise RuntimeError(f"Missing content or usage. Response length {sum(map(len, pieces))}")
    text = "".join(pieces)
    call = parse_call(text)
    if tool_name:
        try:
            call = dict(name=tool_name, arguments=json.loads(tool_args))
        except ValueError:
            call = None
    return dict(
        request=hashlib.sha256(request_id.encode()).hexdigest()[:16],
        deployment=deployment,
        return_ttft_ms=1000 * (first - returned),
        messages_hash=hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
        prompt=usage["prompt_tokens"],
        output=usage["completion_tokens"],
        ttft_ms=1000 * (first - start),
        elapsed_ms=1000 * (end - start),
        call=call,
        text=text,
    ), call_id or "call_1"


def replay(args, cfg, token, key):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path(cfg)))
    rows = []
    body = "".join(
        f"build step {i:03d}: compile module cache and run the parser.\n" for i in range(660)
    )
    log = tok.encode(body, add_special_tokens=False).ids
    pads = [tok.decode(log[:7670]), tok.decode(log[:5760]), tok.decode(log[:5760])]
    with (args.out / "requests.jsonl").open("x", buffering=1) as out:
        orders = list(itertools.permutations(("plain", "lease", "reserve")))
        for repeat in range(-1, args.repeats):
            modes = orders[repeat % 6] if args.backend != "gpu" else ("plain",)
            for mode in modes:
                manager = AgentKV(protect=mode == "reserve")
                context = f"private-{repeat}-{mode}"
                tasks = [Task.make(756311 + repeat, n) for n in "ABC"]
                sessions = [manager.session(context, t.tag) for t in tasks]
                tool_id = result = None
                start = time.monotonic()
                for step in range(4):
                    returned = time.monotonic()
                    i = step % 3
                    task = tasks[i]
                    s = sessions[i]
                    if step == 3:
                        if not tool_id or not result:
                            raise RuntimeError("Return without a completed invocation")
                        messages = task.messages(follow=True, padding=pads[i], result=result)
                        item = messages[-2]["tool_calls"][0]
                        item["id"] = messages[-1]["tool_call_id"] = tool_id
                        item["function"]["arguments"] = json.dumps(task.call["arguments"])
                        turn = s.begin(results=[tool_id])
                    else:
                        messages = task.messages(padding=pads[i])
                        turn = s.begin(expect_tool=step == 0 and mode != "plain")
                    r, call_id = issue(
                        cfg, key, token, turn, messages, 64 if i == 0 else 16, returned
                    )
                    if step == 0:
                        r["ok"] = r["call"] == task.call
                        tool_id = call_id
                        result = task.lookup(r["call"]) if r["ok"] else '{"error":"bad call"}'
                        s.finish(turn, calls=[tool_id])
                    else:
                        s.finish(turn)
                        if step == 3:
                            r["ok"] = r["text"].strip() == task.answer
                            r["expected"] = task.answer
                            r["episode_ms"] = 1000 * (time.monotonic() - start)
                    r.update(step=step, repeat=repeat + 1, mode=mode)
                    rows.append(r)
                    out.write(json.dumps(r, separators=(",", ":")) + "\n")
                    print(
                        "HTTP",
                        repeat + 1,
                        mode,
                        step,
                        r["prompt"],
                        r["output"],
                        round(r["ttft_ms"], 2),
                        r.get("ok"),
                        flush=True,
                    )
    return rows
