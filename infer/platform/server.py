"""ASGI entry point for multiple independent OpenAI chat pools."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .access import identify, permitted, visible_state
from .chat import Chat, error
from .compat import mismatch
from .config import Config, load_config
from .coordination import member
from .fleet import FleetError
from .protocol import InvalidRequest, read_input
from .routing import Routes
from .runtime import ControlError, Runtime


class DataPlane:
    """Bound active chat calls independently of probes, control and idle sockets."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            return await self.app(scope, receive, send)
        rt = scope["app"].state.rt
        tag = rt.instance_id.encode("ascii")

        async def identify(message):
            if message["type"] == "http.response.start":
                headers = [*message.get("headers", ()), (b"x-infershuttle-instance", tag)]
                message = {**message, "headers": headers}
            await send(message)

        if scope["path"] != "/v1/chat/completions" or scope["method"] != "POST":
            return await self.app(scope, receive, identify)
        if rt.chat_connections >= rt.config.server.max_connections:
            if not _tenant(Request(scope)):
                return await _unauthorized()(scope, receive, identify)
            rt.connection_rejections += 1
            return await error(429, "gateway_busy", {"Retry-After": "1"})(
                scope, receive, identify
            )
        rt.chat_connections += 1
        try:
            await self.app(scope, receive, identify)
        finally:
            rt.chat_connections -= 1


def _bearer(request):
    values = request.headers.getlist("authorization")
    if len(values) == 1:
        scheme, _, value = values[0].partition(" ")
        if scheme.lower() == "bearer" and value.isascii():
            return value
    return ""


def _tenant(request):
    key = _bearer(request)
    if key:
        for tenant in request.app.state.rt.config.tenants:
            if any(hmac.compare_digest(key, candidate) for candidate in tenant.credentials):
                return tenant
    return None


def _unauthorized():
    return error(401, "invalid_api_key", {"WWW-Authenticate": "Bearer"})


async def health(request):
    if request.scope["path"] == "/livez":
        return JSONResponse({"live": True})
    ready = request.app.state.rt.ready
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


async def models(request):
    if not (tenant := _tenant(request)):
        return _unauthorized()
    data = [
        {"id": model, "object": "model", "created": 0, "owned_by": "infershuttle"}
        for model in tenant.models
    ]
    return JSONResponse({"object": "list", "data": data}, headers={"Cache-Control": "no-store"})


async def chat(request: Request):
    rt = request.app.state.rt
    if not (tenant := _tenant(request)):
        return _unauthorized()
    deadline = asyncio.get_running_loop().time() + rt.config.server.request_timeout_s
    try:
        async with asyncio.timeout_at(deadline):
            data = await read_input(request, rt.config.server.max_body_bytes)
    except InvalidRequest as exc:
        return error(exc.status, exc.code)
    except TimeoutError:
        return error(408, "request_body_timeout")
    except ClientDisconnect:
        return Response(status_code=499)
    alias = data.get("model")
    if not isinstance(alias, str) or alias not in tenant.models:
        return error(404, "model_not_found")
    trace = rt.observer.begin(alias, tenant.id, request.headers.get("traceparent"))
    return Chat(rt, tenant, data, trace, deadline)


async def _check_fleet_resume(rt, key, owner, tag):
    # Only the matching maintenance operation should trigger a backend probe.
    # Redis rechecks the original owner and revision atomically after the probe.
    state = await rt.fleet.operate()
    if tag not in (state["revision"], f'"{state["revision"]}"'):
        raise ControlError(412, "stale_revision")
    pool = state["pools"].get(key)
    if not pool:
        raise ControlError(404, "unknown_pool")
    if not pool["compatible"]:
        raise ControlError(409, "fleet_mismatch")
    if not pool["draining"]:
        return  # A retry of an already open pool is a no-op.
    if pool["drain_owner"] != owner:
        raise ControlError(409, "drain_owner_mismatch")
    if reason := await rt.pools.resume_error(key, max_age_s=rt.config.server.stale_s):
        raise ControlError(409, reason)


async def _fleet(request, rt):
    if not rt.fleet:
        raise ControlError(409, "shared_pools_disabled")
    if request.method in ("GET", "HEAD"):
        return await rt.fleet.operate()
    key = request.path_params["pool_id"]
    operation = request.scope["path"].rsplit("/", 1)[1]
    owner = request.headers.get("x-drain-owner", "")
    tag = request.headers.get("if-match")
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", owner):
        raise ControlError(400, "invalid_owner")
    if not tag:
        raise ControlError(428, "revision_required")
    new = None
    if operation == "resume":
        await _check_fleet_resume(rt, key, owner, tag)
    elif operation == "replace":
        spec = next((p for p in rt.config.pools if p.id == key), None)
        if not spec:
            raise ControlError(404, "unknown_pool")
        try:
            async with asyncio.timeout(5):
                body = await read_input(request, 4096)
        except TimeoutError:
            raise ControlError(408, "request_body_timeout") from None
        allowed = {
            "version",
            "slots",
            "token_capacity",
            "contract",
            "context_limit",
            "supports_tools",
        }
        if not body.get("version") or set(body) - allowed:
            raise ControlError(400, "invalid_member")
        try:
            replacement = replace(spec, **body)
            if mismatch(rt.config.models[spec.model], replacement):
                raise ControlError(409, "contract_mismatch")
            new = member(replacement)
        except ValueError:
            raise ControlError(400, "invalid_member") from None
    return await rt.fleet.operate(operation, key, owner=owner, revision=tag, new=new)


async def manage(request):
    rt = request.app.state.rt
    path = request.scope["path"]
    key = _bearer(request)
    operator = identify(rt.config.operators, key)
    if request.method != "POST":
        return await _manage(request, key, operator)
    result = None
    status = 500
    try:
        result = await _manage(request, key, operator)
        status = result.status_code
    except (asyncio.CancelledError, ClientDisconnect):
        status = 499
        raise
    finally:
        audit_id = rt.observer.audit(
            scope="fleet" if path.startswith("/admin/fleet/") else "local",
            operation=path.rsplit("/", 1)[-1],
            status=status,
            instance_id=rt.instance_id,
            pool_id=request.path_params.get("pool_id"),
            pool_ids=(p.id for p in rt.config.pools),
            operator=operator,
        )
    if audit_id:
        result.headers["X-InferShuttle-Audit-Id"] = audit_id
    return result


async def _manage(request, key, operator):
    rt = request.app.state.rt
    path = request.scope["path"]
    is_metrics = path == "/metrics"
    if operator:
        if not permitted(operator, request.method, path, request.path_params.get("pool_id")):
            return error(403, "insufficient_permissions")
    elif not hmac.compare_digest(key, rt.config.admin_key) and not (
        is_metrics and rt.config.metrics_key and hmac.compare_digest(key, rt.config.metrics_key)
    ):
        return _unauthorized()
    headers = {"Cache-Control": "no-store"}
    if path in {"/admin/status", "/admin/fleet"} or request.method == "POST":
        headers["X-InferShuttle-Instance"] = rt.instance_id
    if any(len(request.headers.getlist(h)) > 1 for h in ("if-match", "x-drain-owner")):
        return error(400, "duplicate_control_header")
    if path == "/admin/fleet" or path.startswith("/admin/fleet/"):
        try:
            state = await _fleet(request, rt)
        except (ControlError, InvalidRequest) as exc:
            return error(exc.status, exc.code)
        except FleetError as exc:
            return error(exc.status_code, exc.reason)
        return JSONResponse(
            visible_state(state, operator), headers={**headers, "ETag": f'"{state["revision"]}"'}
        )
    if is_metrics:
        rt.snapshot()
        return Response(
            rt.observer.render(),
            headers={**headers, "Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )
    if path in ("/admin/traces", "/admin/audit"):
        params = request.query_params
        limit = params.get("limit", "50")
        if not re.fullmatch(r"[0-9]{1,3}", limit) or not 1 <= int(limit) <= 256:
            return error(400, "invalid_limit")
        if path == "/admin/audit":
            return JSONResponse({"events": rt.observer.audits(limit=int(limit))}, headers=headers)
        traces = rt.observer.recent(
            trace_id=params.get("trace_id"), request_id=params.get("request_id"), limit=int(limit)
        )
        return JSONResponse({"traces": traces}, headers=headers)
    if request.method == "POST":
        owner = request.headers.get("x-drain-owner")
        etag = request.headers.get("if-match")
        if owner is not None and not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", owner):
            return error(400, "invalid_owner")
        try:
            if path == "/admin/reload":
                await rt.reload(etag)
            else:
                rt.change(
                    path.endswith("/drain"),
                    pool_id=request.path_params.get("pool_id"),
                    owner=owner,
                    if_match=etag,
                )
        except ControlError as exc:
            return error(exc.status, exc.code)
    return JSONResponse(
        visible_state(rt.status(), operator), headers={**headers, "ETag": f'"{rt.revision}"'}
    )


def create_app(config: Config, *, routes=None, runtime=None):
    @asynccontextmanager
    async def lifespan(app):
        rt = runtime or Runtime(config, routes or Routes(config))
        app.state.rt = rt
        try:
            await rt.start()
            yield
        finally:
            await rt.close()

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/livez", health),
            Route("/readyz", health),
            Route("/v1/models", models),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/metrics", manage),
            Route("/admin/status", manage),
            Route("/admin/traces", manage),
            Route("/admin/audit", manage),
            Route("/admin/fleet", manage),
            *(
                Route("/admin/fleet/pools/{pool_id}/" + action, manage, methods=["POST"])
                for action in ("drain", "resume", "replace")
            ),
            *(
                Route("/admin/" + op, manage, methods=["POST"])
                for op in (
                    "drain",
                    "resume",
                    "reload",
                    "pools/{pool_id}/drain",
                    "pools/{pool_id}/resume",
                )
            ),
        ],
    )
    app.add_middleware(DataPlane)
    app.router.redirect_slashes = False
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./di serve", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serve.toml"))
    parser.add_argument("--check", action="store_true", help="validate settings and exit offline")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    routes = Routes(config)
    server = config.server
    if args.check:
        print(
            f"OK  {len(config.models)} models  {len(config.pools)} pools  "
            f"{len(config.tenants)} tenants  {len(routes.estimators)} tokenizers"
        )
        return 0
    uvicorn.run(
        create_app(config, routes=routes),
        host=server.host,
        port=server.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
        server_header=False,
        ws="none",
        timeout_graceful_shutdown=server.shutdown_timeout_s,
    )
    return 0
