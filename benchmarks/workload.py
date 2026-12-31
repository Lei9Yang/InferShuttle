"""Closed-loop client. Timestamp SSE content events separately from model token counts."""

import concurrent.futures
import hashlib
import http.client
import json
import random
import time

from infer.config import LOOPBACK


def prompt(seq, padding):
    # A unique request id inside the first KV page also distinguishes timed traffic
    # from warmups. Identical prompts are used on every deployment under test.
    return (
        f"Record {seq:09d}. Ignore these words:"
        + " red" * padding
        + "\nList the integers from 1 through 500 in increasing order, separated by commas. "
        "Output only the numbers and commas. /no_think"
    )


def payload(model, seq, padding, limit):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt(seq, padding)}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": limit,
        "temperature": 0,
    }


def parse_events(response, start):
    times, content, usage, reason = [], [], {}, None
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        now = time.perf_counter_ns()
        item = raw[5:].strip()
        if item == b"[DONE]":
            break
        obj = json.loads(item)
        if obj.get("error"):
            raise RuntimeError("stream_error")
        if obj.get("usage"):
            usage.update(obj["usage"])
        for choice in obj.get("choices", []):
            delta = choice.get("delta", {})
            piece = (
                delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
            )
            if piece:
                times.append(now)
                content.append(piece)
            reason = choice.get("finish_reason") or reason
    else:
        raise RuntimeError("missing_done")
    if not times or not usage.get("completion_tokens") or not usage.get("prompt_tokens"):
        raise RuntimeError("missing_usage_or_content")
    n = int(usage["completion_tokens"])
    event_us = [round((t - start) / 1000) for t in times]
    return {
        "input_tokens": int(usage["prompt_tokens"]),
        "output_tokens": n,
        "finish": reason,
        "response_hash": hashlib.sha256("".join(content).encode()).hexdigest()[:16],
        "content_events_us": event_us,
        "ttft_ms": (times[0] - start) / 1e6,
        "tpot_ms": (times[-1] - times[0]) / 1e6 / (n - 1) if n > 1 else None,
        "second_event_gap_ms": (times[1] - times[0]) / 1e6 if len(times) > 1 else None,
    }


def send(port, model, seq, padding, limit, epoch=0):
    body = json.dumps(payload(model, seq, padding, limit)).encode()
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=150)
    start = time.perf_counter_ns()
    row = {"seq": seq, "offset_us": (start - epoch) // 1000 if epoch else 0}
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError("http_" + str(res.status))
        row.update(parse_events(res, start))
        row["ok"] = True
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as exc:
        row.update(
            ok=False, error=str(exc)[:60] if isinstance(exc, RuntimeError) else type(exc).__name__
        )
    finally:
        row["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
        conn.close()
    return row


def block_order(round_id, concurrencies, lengths):
    blocks = [(c, n) for c in concurrencies for n in lengths]
    random.Random(718 + round_id).shuffle(blocks)
    return blocks


def run_block(port, model, round_id, c, length, limit, count, overhead, health_check):
    padding = length - overhead
    if padding < 1:
        raise ValueError("Input length too small for the prompt template")
    # The prefix cannot collide between lengths, rounds or concurrency levels.
    base = round_id * 10000000 + c * 100000 + length * 10
    jobs = [base + i for i in range(count)]
    health_check()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        t0 = time.perf_counter_ns()
        futures = [pool.submit(send, port, model, key, padding, limit, t0) for key in jobs]
        rows = [f.result() for f in futures]
        elapsed = (time.perf_counter_ns() - t0) / 1e9
    health_check()
    for row in rows:
        if row["ok"] and row["input_tokens"] != length:
            raise RuntimeError(f"Prompt length drift: {row['input_tokens']} vs {length}")
    return rows, elapsed


def workload(port, model, out, args, check, read_metrics):
    warm = send(port, model, 890000000 + args.round, 80, args.limit)
    # Model discovery may precede routing readiness. Retry only admission
    # failures on the very first untimed probe. Never retry measured traffic.
    for _ in range(10):
        if warm.get("error") != "http_503":
            break
        with (out / "startup.jsonl").open("a") as f:
            f.write(json.dumps(warm) + "\n")
        check()
        time.sleep(2)
        warm = send(port, model, 890000000 + args.round, 80, args.limit)
    if not warm.get("ok"):
        raise RuntimeError(f"Warmup failed: {warm}")
    overhead = warm["input_tokens"] - 80
    if overhead <= 0:
        raise RuntimeError("Unexpected tokenizer template")
    print("CALIBRATED", overhead, warm["output_tokens"], warm["finish"], flush=True)
    with (out / "warmup.jsonl").open("x") as warmfile:
        warmfile.write(json.dumps(warm) + "\n")
        for length in args.lengths:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.clients)) as pool:
                jobs = [
                    pool.submit(
                        send,
                        port,
                        model,
                        800000000 + 1000 * length + i,
                        length - overhead,
                        args.limit,
                    )
                    for i in range(max(args.clients))
                ]
                for job in jobs:
                    result = job.result()
                    warmfile.write(json.dumps(result) + "\n")
                    if not result["ok"] or result["input_tokens"] != length:
                        raise RuntimeError(f"Warmup shape mismatch: {result}")
    check()
    # Metrics aggregate on the engine's own clock. They are captured outside
    # each timed region; use the complete run's delta to prove remote READs.
    before = read_metrics()
    with (out / "requests.jsonl").open("x") as raw, (out / "blocks.jsonl").open("x") as blocks:
        for order, (c, length) in enumerate(block_order(args.round, args.clients, args.lengths)):
            count = max(args.minimum, args.waves * c)
            rows, elapsed = run_block(
                port, model, args.round, c, length, args.limit, count, overhead, check
            )
            tag = dict(
                round=args.round,
                arm=args.arm,
                order=order,
                clients=c,
                prompt=length,
                limit=args.limit,
            )
            for row in rows:
                raw.write(json.dumps({**tag, **row}, separators=(",", ":")) + "\n")
            raw.flush()
            ok = [r for r in rows if r["ok"]]
            tokens = sum(r["output_tokens"] for r in ok)
            block = {
                **tag,
                "n": count,
                "success": len(ok),
                "seconds": elapsed,
                "tokens": tokens,
                "output_tps": tokens / elapsed,
                "rps": len(ok) / elapsed,
            }
            blocks.write(json.dumps(block) + "\n")
            blocks.flush()
            print(
                "BLOCK",
                args.arm,
                args.round,
                c,
                length,
                len(ok),
                round(tokens / elapsed, 2),
                flush=True,
            )
            if len(ok) != len(rows):
                raise RuntimeError(
                    "Failed request; inspect requests.jsonl, do not pool partial blocks"
                )
    return before, read_metrics()
