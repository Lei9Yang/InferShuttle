"""Trusted Agent executor SDK for a deployment of vLLM data-parallel replicas."""

import time
from dataclasses import dataclass, field

from infer.client import request


@dataclass(frozen=True)
class Ticket:
    request: str
    index: int
    options: dict = field(repr=False)

    def direct(self):
        """Split the body and headers for a direct call to Dynamo's OpenAI endpoint."""
        body = self.options["extra_body"].copy()
        headers = body.pop("extra_headers")
        return body, headers


class ClusterKV:
    def __init__(self, port, token):
        self.port = port
        self._token = token

    def call(self, action, **fields):
        return request(self.port, "/agent/" + action, fields, token=self._token, timeout=10)

    def health(self):
        return self.call("health")

    def session(self, tenant, name, branch="main", *, mode="lease", ttl_s=30, allow_fetch=True):
        ticket = self.call(
            "open",
            tenant=tenant,
            name=name,
            branch=branch,
            mode=mode,
            ttl_s=ttl_s,
            **({} if allow_fetch is True else {"allow_fetch": allow_fetch}),
        )
        return ClusterSession(self, **ticket)


class ClusterSession:
    """Keep one handle for the tool loop. finish() is safe to retry after a lost response."""

    def __init__(self, client, handle, sid):
        self.client = client
        self.handle = handle
        self.sid = sid
        self.cursor = ""

    def begin(self, *, expect_tool=False, results=()):
        return Ticket(
            **self.client.call(
                "begin",
                handle=self.handle,
                cursor=self.cursor,
                results=results,
                expect_tool=expect_tool,
            )
        )

    def candidate(self, ticket):
        return self.client.call("candidate", handle=self.handle, request=ticket.request)

    def finish(self, ticket, *, calls=(), timeout=8):
        stop = time.monotonic() + timeout
        while True:
            r = self.client.call(
                "finish", handle=self.handle, request=ticket.request, calls=calls
            )
            if r["committed"]:
                self.cursor = ticket.request
                return r
            if time.monotonic() >= stop:
                raise TimeoutError("No completed CPU-tier receipt. Do not repeat a tool.")
            time.sleep(0.025)

    def abort(self, ticket):
        return self.client.call("abort", handle=self.handle, request=ticket.request)

    def cancel(self, ticket=None):
        return self.client.call(
            "cancel", handle=self.handle, cursor=ticket.request if ticket else self.cursor
        )

    def inspect(self, *, renew=False):
        return self.client.call("inspect", handle=self.handle, cursor=self.cursor, renew=renew)
