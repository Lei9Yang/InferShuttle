"""Fixed-order, single-client GSM8K evaluation on the real PD service."""

import decimal
import hashlib
import json
import re
import time

from infer.client import request

from .corpus import read_row

NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def canonical(value):
    try:
        return format(decimal.Decimal(value.replace(",", "")).normalize(), "f")
    except decimal.InvalidOperation:
        return None


def extract(text):
    # Freeze this heuristic before collecting the comparison. Track fallback separately.
    marker = text.rsplit("####", 1)
    if len(marker) > 1:
        candidates = NUMBER.findall(marker[-1])
        if candidates:
            return canonical(candidates[0]), "marker"
    numbers = NUMBER.findall(text)
    return (canonical(numbers[-1]), "last") if numbers else (None, "none")


def score(port, model, question, uid, cap=384):
    text = (
        f"Problem {uid:06}. Solve the following math word problem. "
        "Give a brief calculation, then give the final numeric answer on a new line "
        "in the form #### number.\n" + question + " /no_think"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": cap,
        "stream": False,
    }
    start = time.perf_counter()
    out = request(port, "/v1/chat/completions", payload=payload, timeout=135)
    choice = out["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    answer, rule = extract(content)
    usage = out["usage"]
    if not content or not usage["completion_tokens"]:
        raise RuntimeError("Empty response")
    return dict(
        seconds=time.perf_counter() - start,
        answer=answer,
        parser=rule,
        digest=hashlib.sha256(content.encode()).hexdigest()[:16],
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        finish=choice["finish_reason"],
    )


def evaluate(port, model, out, source, cmd, svc):
    items = list(read_row(source))[: cmd["count"]]
    if len(items) != cmd["count"]:
        raise RuntimeError("Invalid test split")
    for attempt in range(6):
        try:
            warm = score(port, model, "Add 31 and 11.", 900000, 64)
            break
        except RuntimeError as exc:
            if "HTTP 503" not in str(exc) or attempt == 5:
                raise
            time.sleep(2)
    (out / "calibration.json").write_text(json.dumps(warm) + "\n")
    correct = 0
    with (out / "gsm.jsonl").open("x") as f:
        for idx, row in enumerate(items, 1):
            svc.check()
            result = score(port, model, row["question"], row["i"])
            value = canonical(row["label"])
            result.update(index=row["i"], target=value, correct=result["answer"] == value)
            correct += result["correct"]
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            if idx % 16 == 0 or idx == len(items):
                print("P1_GSM", idx, correct, flush=True)
