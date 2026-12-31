"""Dispatch one logical request. A committed stream can only complete or be interrupted."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import suppress

import httpx
from starlette.responses import JSONResponse, Response

from .admission import AdmissionError
from .fleet import FleetError
from .protocol import InvalidRequest, UpstreamError, check_status, completion, events, validate
from .quota import QuotaError


def error(status, code, headers=None):
    kind = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse(
        {"error": {"type": kind, "message": code.replace("_", " "), "code": code}},
        status_code=status,
        headers={"Cache-Control": "no-store", **(headers or {})},
    )


async def _race(work, abort):
    """Wait for one operation or a disconnect/lease loss. Always join both tasks."""
    task = asyncio.create_task(work)
    watch = asyncio.create_task(abort)
    try:
        await asyncio.wait((task, watch), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            await task
            return True
        await watch
        return False
    finally:
        for pending in (task, watch):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, watch, return_exceptions=True)


class Chat:
    """An ASGI response owning the lease through the last byte, including client writes."""

    def __init__(self, runtime, tenant, data, trace, deadline):
        self.rt = runtime
        self.tenant = tenant
        self.data = data
        self.alias = data["model"]
        self.trace = trace
        self.server = runtime.config.server
        self.deadline = deadline
        self.headers = {
            "X-Request-Id": trace.request_id,
            "traceparent": trace.traceparent,
            "Cache-Control": "no-store",
        }
        self.status = 499
        self.outcome = "cancelled"
        self.failure_reason = None
        self.committed = False
        self.delivered = False
        self.usage = None
        self.session = None
        self.attempts = 0

    async def __call__(self, scope, receive, send):
        async def tracked_send(message):
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                self.delivered = True

        async def disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass
            # ASGI servers can return disconnect as soon as the last byte is sent.
            # Let the worker complete connection cleanup and settle accounting.
            if self.delivered:
                await asyncio.Future()

        self.scope, self.receive, self.send = scope, receive, tracked_send
        try:
            await _race(self._run(), disconnect())
        except OSError:
            self.status, self.outcome = 499, "cancelled"
        finally:
            prompt, output = self.usage or (0, 0)
            self.trace.finish(
                self.status,
                self.outcome,
                prompt_tokens=prompt,
                completion_tokens=output,
                reason=self.failure_reason,
                ttft_slo_ms=self.server.ttft_slo_ms,
                tpot_slo_ms=self.server.tpot_slo_ms,
            )

    async def _fail(self, status, outcome, code, retry_after=0):
        self.failure_reason = code
        if self.committed:
            self.status, self.outcome = status, "interrupted"
            await self._chunk(
                b'data: {"error":{"message":"stream interrupted","code":"stream_interrupted"}}\n\n',
                last=True,
            )
        else:
            self.status, self.outcome = status, outcome
            headers = dict(self.headers)
            if retry_after:
                headers["Retry-After"] = str(retry_after)
            await error(status, code, headers)(self.scope, self.receive, self.send)

    async def _run(self):
        try:
            async with asyncio.timeout_at(self.deadline):
                await self._admit()
            return
        except InvalidRequest as exc:
            failure = (exc.status, "rejected", exc.code)
        except AdmissionError as exc:
            failure = (exc.status_code, "rejected", exc.reason, exc.retry_after)
        except UpstreamError as exc:
            outcome = {504: "timeout", 429: "rejected"}.get(exc.status, "error")
            failure = (exc.status, outcome, exc.code, int(exc.status in (429, 503)))
        except TimeoutError:
            if self.delivered:
                return
            failure = (504, "timeout", "request_timeout")
        if self.delivered:
            return
        # Never leave a slow or disconnected client holding upstream reservations.
        with suppress(TimeoutError):
            async with asyncio.timeout(1):
                await self._fail(*failure)

    async def _admit(self):
        model = self.rt.config.models[self.alias]
        start = time.monotonic()
        session = validate(self.data, model)
        self.output_limit = self.data.get("max_completion_tokens") or self.data["max_tokens"]
        if session:
            self.session = (self.tenant.id, hashlib.sha256(session.encode()).digest())
        try:
            self.estimate = await self.rt.routes.estimate(model, self.data)
        except ValueError:
            raise InvalidRequest("context_length_exceeded") from None
        self.trace.stage("validation", time.monotonic() - start)
        if self.rt.draining:
            raise AdmissionError("no_capacity")
        if self.rt.quota and not self.rt.fleet and self.rt.quota.policy_error:
            raise QuotaError(self.rt.quota.policy_error)
        if not self.rt.pools.fits(self.alias, self.estimate.reserved):
            raise InvalidRequest("exceeds_pool_budget")
        eligible = self.rt.routes.compatible(self.alias, self.estimate, self.rt.config.pools)
        if not eligible:
            raise InvalidRequest("no_compatible_pool", 422)
        if not any(self.rt.pools.ready(key) for key in eligible):
            raise AdmissionError("no_capacity")
        tenant = self.tenant
        limits = dict(max_concurrency=tenant.max_concurrency, rpm=tenant.rpm, tpm=tenant.tpm)
        start = time.monotonic()
        try:
            lease = await self.rt.admission.acquire(
                self.alias,
                tenant.id,
                self.estimate.reserved,
                priority=tenant.priority,
                **({} if self.rt.quota else limits),
            )
        except BaseException:
            self.trace.stage("admission", time.monotonic() - start)
            raise
        shared = None
        try:
            try:
                if self.rt.quota:
                    shared = await self.rt.quota.acquire(
                        tenant.id,
                        self.estimate.reserved,
                        **limits,
                        lifetime_s=max(0.001, self.deadline - asyncio.get_running_loop().time()),
                    )
            finally:
                self.trace.stage("admission", time.monotonic() - start)
            if not shared:
                await self._dispatch()
            elif not await _race(self._dispatch(), shared.wait_lost()):
                raise UpstreamError(503, "quota_expired", failed=False)
        finally:
            actual = sum(self.usage) if self.usage and self.outcome == "ok" else None
            if self.attempts:
                lease.release(actual)
            else:
                lease.rollback()
            if shared:
                with suppress(AdmissionError):
                    if self.attempts:
                        await shared.release(actual)
                    else:
                        await shared.rollback()

    async def _dispatch(self):
        tried = set()
        can_retry = self.server.retry_on_failure and not self.estimate.tools
        while True:
            if self.rt.draining:
                raise AdmissionError("no_capacity")
            start = time.monotonic()
            ticket, reason = self.rt.routes.reserve(
                self.rt.pools,
                self.alias,
                self.estimate,
                self.session,
                self.trace.request_id,
                tried,
            )
            health = None
            slot = None
            try:
                if self.rt.fleet:
                    try:
                        slot = await self.rt.fleet.store.reserve(
                            ticket.spec.id,
                            self.estimate.reserved,
                            lifetime_s=max(
                                0.001, self.deadline - asyncio.get_running_loop().time()
                            ),
                        )
                    except FleetError as exc:
                        tried.add(ticket.spec.id)
                        if exc.reason in {"pool_draining", "pool_full", "fleet_mismatch"} and (
                            self.rt.routes.candidates(
                                self.rt.pools, self.alias, self.estimate, tried
                            )
                        ):
                            continue
                        raise
                self.trace.stage("routing", time.monotonic() - start)
                self.trace.attempt(
                    ticket.spec.id, reason if self.attempts or not tried else "fallback"
                )
                self.attempts += 1
                self.usage = None
                try:
                    if slot is None:
                        await self._attempt(ticket.spec)
                    elif not await _race(self._attempt(ticket.spec), slot.wait_lost()):
                        raise UpstreamError(503, "pool_lease_expired", failed=False)
                except (httpx.TimeoutException, TimeoutError):
                    raise UpstreamError(504, "upstream_timeout", retry=True) from None
                except httpx.HTTPError:
                    raise UpstreamError(502, "upstream_transport", retry=True) from None
                health = True
                self.status, self.outcome = 200, "ok"
                return
            except UpstreamError as exc:
                health = False if exc.failed else None
                tried.add(ticket.spec.id)
                if (
                    self.committed
                    or not can_retry
                    or not exc.retry
                    or self.attempts > 1
                    or not self.rt.routes.candidates(
                        self.rt.pools, self.alias, self.estimate, tried
                    )
                ):
                    raise
            finally:
                ticket.release(health)
                self.rt.routes.finish(
                    self.alias,
                    self.trace.request_id,
                    health is True,
                    self.usage[1] if self.usage else None,
                )
                if slot:
                    with suppress(AdmissionError):
                        await slot.release()

    async def _attempt(self, spec):
        headers = {
            "X-Request-Id": self.trace.request_id,
            "traceparent": self.trace.traceparent,
            "Accept": "text/event-stream" if self.data.get("stream") else "application/json",
        }
        if spec.api_key:
            headers["Authorization"] = f"Bearer {spec.api_key}"
        if spec.adapter == "litellm" and self.session:
            digest = hashlib.blake2b(key=self.rt.session_salt, digest_size=24)
            digest.update(self.tenant.id.encode() + b"\x00" + self.session[1])
            headers["x-litellm-session-id"] = digest.hexdigest()
        outbound = {**self.data, "model": spec.upstream_model}
        response_headers = {**self.headers, "X-InferShuttle-Pool": spec.id}
        start = time.monotonic()
        streaming = self.data.get("stream", False)
        first_timeout = self.server.first_token_timeout_s if streaming else None
        async with (
            asyncio.timeout(first_timeout) as first,
            self.rt.client.stream(
                "POST", spec.base_url + "/chat/completions", headers=headers, json=outbound
            ) as upstream,
        ):
            self.trace.stage("upstream_headers", time.monotonic() - start)
            check_status(upstream, streaming)
            if streaming:
                await self._stream(upstream, response_headers, first, start)
            else:
                body, self.usage = await completion(
                    upstream, self.server.max_response_bytes, self.alias, self.output_limit
                )
                self.committed = True
                response = Response(body, media_type="application/json", headers=response_headers)
                await response(self.scope, self.receive, self.send)

    async def _chunk(self, data, *, last=False):
        await self.send({"type": "http.response.body", "body": data, "more_body": not last})

    async def _stream(self, upstream, headers, first, start):
        # Role-only deltas must not defeat the first-token deadline or force a retry boundary.
        pending = bytearray()
        stream_start = None
        try:
            async for chunk, visible, usage, done in events(
                upstream, self.server.max_response_bytes, self.alias, self.output_limit
            ):
                if usage:
                    self.usage = usage
                if not self.committed:
                    if not visible and not done:
                        if len(pending) + len(chunk) > 65536:
                            raise UpstreamError(code="oversized_stream_prelude")
                        pending.extend(chunk)
                        continue
                    first.reschedule(None)
                    stream_start = time.monotonic()
                    self.trace.stage("upstream_first", stream_start - start)
                    response = Response(
                        media_type="text/event-stream",
                        headers={**headers, "X-Accel-Buffering": "no"},
                    )
                    del response.headers["content-length"]
                    self.committed = True
                    await self.send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": response.raw_headers,
                        }
                    )
                    if pending:
                        await self._chunk(bytes(pending))
                if visible:
                    self.trace.token()
                    self.rt.routes.progress(self.alias, self.trace.request_id)
                await self._chunk(chunk, last=done)
        finally:
            if stream_start is not None:
                self.trace.stage("stream", time.monotonic() - stream_start)
