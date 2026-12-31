"""Keep the offline OpenAPI document aligned with actual routes and wire examples."""

import dataclasses
import json
import re
import secrets
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from infer.platform import protocol
from infer.platform.config import Config, Model, Operator, Server, Tenant
from infer.platform.fleet import Member
from infer.platform.pools import PoolSpec
from infer.platform.routing import Routes
from infer.platform.runtime import Runtime
from infer.platform.server import create_app

SPEC = Path(__file__).resolve().parents[1] / "docs/platform/openapi.yaml"
CHAT = "/v1/chat/completions"
REPLACE = "/admin/fleet/pools/{pool_id}/replace"
RESTRICTED = ("ViewerBearer", "MaintainerBearer")
KEYS = ("AdminBearer", "TenantBearer", "MetricsBearer", *RESTRICTED)


def _load():
    import yaml

    class Unique(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            data = super().construct_mapping(node, deep)
            if len(data) != len(node.value):
                raise AssertionError(f"Repeated YAML key at {node.start_mark}")
            return data

    return yaml.load(SPEC.read_text(encoding="utf-8"), Loader=Unique)


def _objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def _frames(wire):
    """Decode the one-line data frames in the examples, including the final blank line."""
    assert wire.endswith("\n\n")
    for frame in wire[:-2].split("\n\n"):
        assert frame.startswith("data: ")
        value = frame[6:]
        yield value if value == "[DONE]" else json.loads(value)


@unittest.skipUnless(find_spec("yaml"), "install PyYAML to check the API document")
class OpenAPIContract(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = _load()
        cls.paths = cls.doc["paths"]
        cls.components = cls.doc["components"]
        cls.schemas = cls.components["schemas"]
        cls.chat = cls.paths[CHAT]["post"]
        cls.requests = cls.chat["requestBody"]["content"]["application/json"]["examples"]
        cls.replies = cls.chat["responses"]["200"]["content"]
        cls.sse = cls.replies["text/event-stream"]["examples"]
        cls.ops = {
            (path, method): op
            for path, item in cls.paths.items()
            for method, op in item.items()
            if method != "parameters"
        }

    def resolve(self, node):
        if "$ref" not in node:
            return node
        ref = node["$ref"]
        self.assertTrue(ref.startswith("#/components/"), ref)
        value = self.doc
        for part in ref[2:].split("/"):
            value = value[part]
        return value

    def test_document_tracks_mounted_routes_and_header_contracts(self):
        actual = {
            (route.path, method.lower())
            for route in create_app(None).routes
            for method in route.methods
        }
        self.assertEqual(set(self.ops), actual)
        self.assertEqual(len({op["operationId"] for op in self.ops.values()}), len(actual))
        self.assertEqual(set(self.components["securitySchemes"]), set(KEYS))
        for node in _objects(self.doc):
            if "$ref" in node:
                self.resolve(node)
        for (path, method), op in self.ops.items():
            with self.subTest(path=path, method=method):
                parameters = [
                    self.resolve(p)
                    for p in self.paths[path].get("parameters", []) + op.get("parameters", [])
                ]
                self.assertEqual(
                    set(re.findall(r"{([^}]+)}", path)),
                    {p["name"] for p in parameters if p["in"] == "path" and p["required"]},
                )
                for status, value in op["responses"].items():
                    self.assertRegex(status, r"^[1-5]\d\d$")
                    response = self.resolve(value)
                    self.assertTrue(response["description"])
                    if method == "head":
                        self.assertNotIn("content", response)
                if method != "post" or not path.startswith("/admin/"):
                    continue
                headers = {p["name"]: p["required"] for p in parameters if p["in"] == "header"}
                shared = path.startswith("/admin/fleet/")
                self.assertEqual(headers["If-Match"], shared)
                self.assertEqual("428" in op["responses"], shared)
                self.assertIn("412", op["responses"])
                if "{pool_id}" in path:
                    self.assertEqual(headers["X-Drain-Owner"], shared)
                success = self.resolve(op["responses"]["200"])
                self.assertIn("ETag", success["headers"])
                self.assertIn("X-InferShuttle-Audit-Id", success["headers"])

    def test_request_fields_and_message_roles_match_codec(self):
        for name, fields in (
            ("ChatRequest", protocol._FIELDS),
            ("Message", protocol._MESSAGE_FIELDS),
        ):
            schema = self.schemas[name]
            self.assertEqual(set(schema["properties"]), fields)
            self.assertFalse(schema["additionalProperties"])
        roles = self.schemas["Message"]["properties"]["role"]["enum"]
        self.assertEqual(set(roles), set(protocol._ROLES))
        replacement = self.schemas["FleetReplacement"]
        self.assertEqual(
            set(replacement["properties"]),
            {f.name for f in dataclasses.fields(Member)} - {"id", "model"},
        )
        self.assertFalse(replacement["additionalProperties"])
        for example in self.requests.values():
            data = deepcopy(example["value"])
            session = data.get("metadata", {}).get("session_id")
            self.assertEqual(protocol.validate(data, Model("chat")), session)
            self.assertNotIn("metadata", data)

    def test_streamed_tool_call_matches_the_next_turn(self):
        events = list(_frames(self.sse["tool"]["value"]))
        self.assertEqual(events.pop(), "[DONE]")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        parts = [
            part
            for event in events
            for choice in event["choices"]
            for part in choice["delta"].get("tool_calls", [])
        ]
        self.assertEqual({part["index"] for part in parts}, {0})
        turn = self.requests["toolResult"]["value"]["messages"]
        call = turn[1]["tool_calls"][0]
        self.assertEqual(parts[0]["id"], call["id"])
        self.assertEqual(call["id"], turn[2]["tool_call_id"])
        self.assertEqual(parts[0]["function"]["name"], call["function"]["name"])
        args = "".join(part["function"]["arguments"] for part in parts)
        self.assertEqual(json.loads(args), json.loads(call["function"]["arguments"]))
        self.assertIsInstance(json.loads(turn[2]["content"])["stock"], int)

    @unittest.skipUnless(find_spec("jsonschema"), "install jsonschema for Draft 2020-12 checks")
    def test_all_schemas_and_examples(self):
        from jsonschema import Draft202012Validator

        def check(schema, value):
            # Keep absolute in-document JSON pointers rooted at the API document.
            Draft202012Validator({"components": self.components, "allOf": [schema]}).validate(
                value
            )

        for schema in self.schemas.values():
            Draft202012Validator.check_schema(schema)
        for node in _objects(self.doc):
            if "schema" not in node:
                continue
            if "example" in node:
                check(node["schema"], node["example"])
            for example in node.get("examples", {}).values():
                check(node["schema"], example["value"])
        for example in self.sse.values():
            for event in _frames(example["value"]):
                check(self.schemas["StreamEvent"], event)
        request = self.requests["text"]["value"]
        validator = Draft202012Validator(
            {"components": self.components, **self.schemas["ChatRequest"]}
        )
        for fields in [
            {"n": 2},
            {"extra_headers": {}},
            {"messages": []},
            {"max_completion_tokens": 1},
            {"stream_options": {"include_usage": True}},
            {"metadata": {"session_id": ""}},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            {"messages": [{"role": "assistant", "content": None}]},
        ]:
            with self.subTest(invalid=fields):
                self.assertFalse(validator.is_valid(request | fields))
                with self.assertRaises(protocol.InvalidRequest):
                    protocol.validate(request | fields, Model("chat"))

    async def gateway(self):
        """Use the real ASGI router. Only the model endpoint is an in-memory HTTP mock."""
        tokens = {k: secrets.token_hex(20) for k in KEYS}
        self.auth = {k: {"Authorization": "Bearer " + token} for k, token in tokens.items()}
        cfg = Config(
            server=Server(),
            path=Path("in-memory.toml"),
            tenants=(Tenant("sample", ("chat",), tokens["TenantBearer"]),),
            pools=(
                PoolSpec(
                    "east", "chat", "worker", "http://upstream.invalid/v1", version="release-1"
                ),
            ),
            models={"chat": Model("chat")},
            admin_key=tokens["AdminBearer"],
            metrics_key=tokens["MetricsBearer"],
            operators=(
                Operator("check", "viewer", tokens["ViewerBearer"]),
                Operator("oncall", "maintainer", tokens["MaintainerBearer"], ("east",)),
            ),
        )

        def handle(req):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "worker"}]})
            body = json.loads(req.content)
            self.assertEqual(body["model"], "worker")
            self.assertNotIn("metadata", body)
            if body.get("stream"):
                wire = self.sse[self.wire]["value"].replace('"model":"chat"', '"model":"worker"')
                return httpx.Response(
                    200, text=wire, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(
                200, json=self.replies["application/json"]["example"] | {"model": "worker"}
            )

        def mock():
            return httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False)

        self.enterContext(patch("infer.platform.runtime.load_config", return_value=cfg))
        self.rt = Runtime(cfg, Routes(cfg), client=mock(), probes=mock())
        app = create_app(cfg, runtime=self.rt)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        return await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway.invalid"
            )
        )

    async def test_auth_scopes_match_router_including_head(self):
        client = await self.gateway()
        for (path, method), op in self.ops.items():
            for requirement in op["security"]:
                self.assertEqual(len(requirement), 1, "Each alternative uses one Bearer key")
                self.assertEqual(list(requirement.values()), [[]])
            scopes = {name for entry in op["security"] for name in entry}
            for key in (*KEYS, None):
                with self.subTest(path=path, method=method, role=key):
                    result = await client.request(
                        method, path.replace("{pool_id}", "east"), headers=self.auth.get(key)
                    )
                    forbidden = (
                        key in RESTRICTED and path.startswith("/admin/") and key not in scopes
                    )
                    self.assertEqual(result.status_code == 403, forbidden)
                    self.assertEqual(
                        result.status_code == 401,
                        bool(scopes and key not in scopes and not forbidden),
                    )
                    if forbidden:
                        self.assertNotIn("www-authenticate", result.headers)
                        self.assertNotIn("x-infershuttle-audit-id", result.headers)
                        if method != "head":
                            code = result.json()["error"]["code"]
                            self.assertEqual(code, "insufficient_permissions")
                    self.assertIn(str(result.status_code), op["responses"])
                    if method == "head":
                        self.assertFalse(result.content)
                    if result.status_code == 401:
                        self.assertEqual(result.headers["www-authenticate"], "Bearer")
                        self.assertNotIn("x-infershuttle-audit-id", result.headers)

    async def test_chat_examples_round_trip_through_gateway_and_observation(self):
        client = await self.gateway()
        tenant, admin = self.auth["TenantBearer"], self.auth["AdminBearer"]
        for name, case in self.requests.items():
            self.wire = "tool" if name == "tool" else "text"
            result = await client.post(CHAT, headers=tenant, json=case["value"])
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers["x-infershuttle-pool"], "east")
            if case["value"].get("stream"):
                actual = list(_frames(result.text))
                self.assertEqual(actual, list(_frames(self.sse[self.wire]["value"])))
            else:
                self.assertEqual(result.json(), self.replies["application/json"]["example"])
        self.wire = "interrupted"
        failed = await client.post(CHAT, headers=tenant, json=self.requests["stream"]["value"])
        self.assertEqual(failed.status_code, 200)
        self.assertEqual(
            list(_frames(failed.text)), list(_frames(self.sse["interrupted"]["value"]))
        )
        self.assertNotIn("[DONE]", failed.text)
        await client.post("/admin/drain", headers=admin)
        for route in ("/v1/models", "/admin/status", "/admin/audit", "/admin/traces"):
            result = await client.get(route, headers=tenant if route == "/v1/models" else admin)
            self.assertEqual(result.status_code, 200)
            body = result.json()
            if route == "/admin/traces":
                self.assertEqual(body["traces"][0]["outcome"], "interrupted")
            if route == "/admin/audit":
                self.assertTrue(body["events"])
            if find_spec("jsonschema"):
                from jsonschema import Draft202012Validator

                schema = self.paths[route]["get"]["responses"]["200"]["content"][
                    "application/json"
                ]["schema"]
                Draft202012Validator({"components": self.components, "allOf": [schema]}).validate(
                    body
                )

    async def test_fleet_read_and_replace_examples_require_matching_headers(self):
        client = await self.gateway()
        auth = self.auth["AdminBearer"]
        path = REPLACE.replace("{pool_id}", "east")
        fleet = self.paths["/admin/fleet"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["example"]
        operate = AsyncMock(return_value=fleet)
        with patch.object(self.rt, "fleet", SimpleNamespace(operate=operate)):
            reply = await client.head("/admin/fleet", headers=auth)
            self.assertEqual(reply.headers["x-infershuttle-instance"], self.rt.instance_id)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.headers["etag"], f'"{fleet["revision"]}"')
            operate.assert_awaited_once_with()
            headers = auth | {
                "X-Drain-Owner": self.components["parameters"]["FleetOwner"]["example"]
            }
            missing = await client.post(path, headers=headers, json={"version": "release-2"})
            self.assertEqual(missing.status_code, 428)
            headers["If-Match"] = reply.headers["etag"]
            examples = self.paths[REPLACE]["post"]["requestBody"]["content"]["application/json"][
                "examples"
            ]
            for item in examples.values():
                value = item["value"]
                resp = await client.post(path, headers=headers, json=value)
                self.assertEqual(resp.status_code, 200)
                call = operate.await_args
                self.assertEqual(call.args, ("replace", "east"))
                self.assertEqual(call.kwargs["revision"], headers["If-Match"])
                self.assertEqual(call.kwargs["owner"], headers["X-Drain-Owner"])
                for key, field in value.items():
                    self.assertEqual(getattr(call.kwargs["new"], key), field)
            extra = await client.post(
                path, headers=headers, json={"version": "v2", "base_url": "other"}
            )
            self.assertEqual(extra.status_code, 400)
