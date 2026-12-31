"""A deterministic, read-only test fixture. Generated tools never execute code."""

import json
import re
from dataclasses import dataclass

BLOCK = 64
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_test",
            "description": "Return the verdict of one test job.",
            "parameters": {
                "type": "object",
                "properties": {"job": {"type": "string"}},
                "required": ["job"],
            },
        },
    }
]


def common_prefix(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def parse_call(text):
    match = re.fullmatch(r"\s*<tool_call>\s*(\{.*\})\s*</tool_call>\s*", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match[1])
    except ValueError:
        return None


@dataclass(frozen=True)
class Task:
    tag: str
    ticket: str
    job: str
    verdict: str

    @classmethod
    def make(cls, seed, label):
        idx = seed * 7 + ord(label)
        return cls(
            f"trace-{seed:06d}-{label}",
            f"T{(idx * 1229) % 90000 + 10000}",
            f"job_{idx % 9000 + 1000}",
            ("PASS", "FAIL")[idx % 2],
        )

    @property
    def call(self):
        return dict(name="lookup_test", arguments={"job": self.job})

    @property
    def answer(self):
        return self.ticket + " " + self.verdict

    def lookup(self, call):
        if call != self.call:
            raise ValueError("Unrecognized tool invocation")
        return json.dumps({"verdict": self.verdict})

    def messages(self, *, follow=False, changed=False, padding="", result=None):
        system = (
            ("Revision 2. " if changed else "")
            + self.tag
            + ". You are a build assistant. Call lookup_test exactly once. "
            "After the tool result, return the ticket and verdict separated by a space. "
            "Do not include explanations or punctuation."
        )
        user = (
            f"Ticket: {self.ticket}\nBuild log:\n"
            + padding
            + f"\nLook up job {self.job} now. After the tool replies, give the ticket "
            "from the first line and the verdict. Example format: T10000 PASS"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if follow:
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "id": "call_1", "function": self.call}
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "name": "lookup_test",
                        "content": result if result is not None else self.lookup(self.call),
                    },
                ]
            )
        return messages

    def render(self, tok, **kwargs):
        rendered = tok.apply_chat_template(
            self.messages(**kwargs),
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok.encode(rendered, add_special_tokens=False)

    def prepare(self, tok, pages):
        target = pages * BLOCK + 32
        body = "".join(
            f"build step {i:03d}: compile module cache and run the parser.\n"
            for i in range(target // 12)
        )
        tokens = tok.encode(body, add_special_tokens=False)
        count = target - len(self.render(tok))
        # Anchor the last lexical token before measuring. Otherwise a trailing
        # newline can merge with the chat template when padding is empty.
        padding = tok.decode(tokens[: count - 9]) + " checksum"
        remaining = target - len(self.render(tok, padding=padding))
        if remaining < 0:
            raise ValueError("Cannot create aligned build log")
        padding += " ok" * remaining
        first = self.render(tok, padding=padding)
        if len(first) != target or target + 128 > 8448:
            raise ValueError(f"Invalid prompt length {len(first)}")
        return first, padding
