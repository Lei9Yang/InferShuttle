"""Small signed hint transport for an explicitly enabled Dynamo aggregate worker."""

import hashlib
import hmac
import json
import time
from dataclasses import asdict

from .lifecycle import Turn

FIELD = "di_agent_kv"
MAX_SIZE = 8192


def encode(turn, key, *, now=None):
    """A private executor supplies this field. No key is sent with the request."""
    if len(key) < 32:
        raise ValueError("Use a worker-specific 32-byte key")
    stamp = int(time.time() if now is None else now)
    data = json.dumps([stamp, asdict(turn)], separators=(",", ":"), sort_keys=True)
    mac = hmac.digest(key, data.encode(), hashlib.sha256).hex()
    if len(data) + 65 > MAX_SIZE:
        raise ValueError("Hint exceeds transport limit")
    return mac + "." + data


def fields(turn, key):
    return {
        "nvext": {"cache_salt": turn.cache_salt},
        "vllm_xargs": {FIELD: encode(turn, key)},
    }


def openai_options(turn, key):
    """Keyword arguments for chat.completions.create on a trusted LiteLLM proxy."""
    return dict(
        extra_headers={"x-litellm-session-id": turn.session_id},
        extra_body={
            "extra_headers": {"X-Dynamo-Session-ID": turn.session_id},
            **fields(turn, key),
        },
    )


class Receiver:
    """Bounded replay detection for one worker process; rotate the key on restart."""

    def __init__(self, key, clock=time.time):
        if len(key) < 32:
            raise ValueError("Use a worker-specific 32-byte key")
        self._key = key
        self._seen = {}
        self.clock = clock

    def receive(self, raw, salt):
        if not isinstance(raw, str) or len(raw) > MAX_SIZE or not raw.isascii():
            raise ValueError("Invalid Agent KV control")
        mac, sep, data = raw.partition(".")
        if not sep or not hmac.compare_digest(
            mac, hmac.digest(self._key, data.encode(), hashlib.sha256).hex()
        ):
            raise ValueError("Untrusted Agent KV control")
        stamp, values = json.loads(data)
        now = self.clock()
        if not now - 120 <= stamp <= now + 10:
            raise ValueError("Stale Agent KV control")
        values["release"] = tuple(values["release"])
        turn = Turn(**values)
        if not salt or turn.cache_salt != salt:
            raise ValueError("Unexpected Agent KV cache namespace")
        if len(self._seen) >= 4096:
            self._seen = {k: v for k, v in self._seen.items() if v >= now}
        if len(self._seen) >= 4096 or turn.request_id in self._seen:
            raise ValueError("Duplicate control or receiver at capacity")
        self._seen[turn.request_id] = stamp + 120
        return turn

    def extract(self, request):
        extra = request.get("extra_args") or {}
        options = extra.get("sampling_options") or {}
        direct = request.get("sampling_options") or {}
        raw = (options.get("vllm_xargs") or direct.get("vllm_xargs") or {}).get(FIELD)
        if raw is None:
            return None
        nvext = extra.get("nvext") or request.get("nvext") or {}
        return self.receive(raw, nvext.get("cache_salt"))
