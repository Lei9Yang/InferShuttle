"""Gateway telemetry, with no model downloads or calls to external services."""

import asyncio
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from infer.platform.observe import _POOL, _SLOTS, Observer, _Log

_PARENT = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
_DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "observability"


def _value(observer, name, **labels):
    from prometheus_client.parser import text_string_to_metric_families

    for family in text_string_to_metric_families(observer.render().decode()):
        for sample in family.samples:
            if sample.name == "infershuttle_" + name and sample.labels == labels:
                return sample.value
    return None


@unittest.skipUnless(find_spec("prometheus_client"), "requires gateway dependencies")
class ObserveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 100.0
        timer = patch("infer.platform.observe.monotonic", lambda: self.now)
        timer.start()
        self.addCleanup(timer.stop)
        self.o = Observer()
        self.addAsyncCleanup(self.o.close)

    def test_traceparent_and_request_ids(self):
        trace = self.o.begin("chat", "customer", _PARENT)
        self.assertEqual(trace.trace_id, "a" * 32)
        self.assertNotEqual(trace.span_id, "b" * 16)
        self.assertEqual(trace.traceparent, f"00-{trace.trace_id}-{trace.span_id}-01")
        trace.finish(200, "ok")
        other = self.o.begin("chat", "customer", trace.traceparent[:-2] + "00")
        self.assertTrue(other.traceparent.endswith("-00"))
        self.assertEqual(other.trace_id, trace.trace_id)
        self.assertNotEqual(other.request_id, trace.request_id)
        other.finish(404, "rejected")
        history = self.o.recent(trace_id=trace.trace_id)
        self.assertEqual([e["parent_span_id"] for e in history], [trace.span_id, "b" * 16])
        for invalid in (
            "",
            "bad-value",
            _PARENT.upper(),
            _PARENT + "\n",
            _PARENT.replace("a", "0"),
            _PARENT.replace("b", "0"),
            _PARENT.replace("00-", "ff-"),
        ):
            fresh = self.o.begin("chat", "customer", invalid)
            self.assertRegex(fresh.traceparent, r"^00-[a-f0-9]{32}-[a-f0-9]{16}-01$")
            self.assertNotIn(fresh.trace_id, ("a" * 32, "0" * 32))
            fresh.finish(200, "ok")
            self.assertIsNone(self.o.recent(limit=1)[0]["parent_span_id"])

    def test_one_slo_sample_per_logical_request(self):
        trace = self.o.begin("chat", "customer", _PARENT)
        self.assertEqual(self.o.summary()["in_flight"], 1)
        trace.stage("admission", 0.008)
        trace.stage("routing", 0.005)
        trace.attempt("a", "load")
        trace.stage("routing", 0.003)
        trace.attempt("b", "retry")
        self.now += 0.1
        trace.first_token()
        self.now += 0.01
        trace.first_token()  # No duplicate first-token event.
        self.now += 0.03
        trace.token()
        self.now += 0.02
        trace.token()
        self.now = 101.0  # Usage and [DONE] arriving late must not extend TPOT.
        trace.finish(
            200, "ok", prompt_tokens=17, completion_tokens=4, ttft_slo_ms=100, tpot_slo_ms=20
        )
        trace.finish(502, "error")
        trace.stage("stream", 3)
        trace.token()
        trace.attempt("c", "fallback")
        item = self.o.recent(request_id=trace.request_id)[0]
        self.assertEqual(item["ttft_ms"], 100)
        self.assertEqual(item["tpot_ms"], 20)
        self.assertEqual(item["max_gap_ms"], 40)
        self.assertEqual(item["total_ms"], 1000)
        self.assertEqual(item["stages_ms"], {"admission": 8.0, "routing": 8.0})
        self.assertEqual([event["pool"] for event in item["attempts"]], ["a", "b"])
        self.assertEqual(self.o.summary()["goodput_rps"], 1)
        self.assertEqual(self.o.summary()["in_flight"], 0)
        self.assertEqual(self.o.summary()["requests"], 1)
        self.assertEqual(self.o.summary()["slo"], {"met": 1, "missed": 0, "unknown": 0})
        self.assertEqual(_value(self.o, "in_flight", model="chat"), 0)
        self.assertEqual(_value(self.o, "slo_requests_total", model="chat", result="met"), 1)
        self.assertEqual(_value(self.o, "attempts_total", pool="b", reason="retry"), 1)
        self.assertEqual(_value(self.o, "stage_seconds_count", stage="routing"), 2)
        self.assertEqual(_value(self.o, "tpot_seconds_sum", model="chat"), 0.020)
        self.assertEqual(_value(self.o, "tokens_total", model="chat", direction="prompt"), 17)
        metrics = self.o.render().decode()
        for private in ("customer", trace.trace_id, trace.request_id, trace.span_id):
            self.assertNotIn(private, metrics)

    def test_unknown_misses_and_early_stream_failures(self):
        for events, tokens, ttft_limit, tpot_limit, result in (
            (0, 20, 500, 0, "unknown"),  # Non-stream response.
            (1, 1, 500, 100, "unknown"),
            (1, 10, 500, 100, "unknown"),  # One chunk, many tokens.
            (2, 0, 500, 100, "unknown"),  # No usage.
            (2, 2, 0, 0, "unknown"),
            (2, 2, 500, 50, "missed"),
            (1, 0, 50, 100, "missed"),  # One known breach suffices.
            (1, 0, 500, 0, "met"),
            (2, 2, 0, 500, "met"),
        ):
            trace = self.o.begin("chat", "tenant")
            for _ in range(events):
                self.now += 0.1
                trace.token()
            trace.finish(
                200,
                "ok",
                completion_tokens=tokens,
                ttft_slo_ms=ttft_limit,
                tpot_slo_ms=tpot_limit,
            )
            self.assertEqual(self.o.recent(limit=1)[0]["slo"], result)
        for status, outcome in (
            (200, "interrupted"),  # Response headers were already sent.
            (429, "rejected"),
            (499, "cancelled"),
            (504, "timeout"),
            (502, "ok"),
            (503, "error"),
        ):
            trace = self.o.begin("unhappy", "tenant")
            trace.token()
            trace.finish(status, outcome, ttft_slo_ms=1000)
            self.assertEqual(self.o.recent(limit=1)[0]["slo"], "missed")
        self.assertEqual(self.o.summary()["slo"], {"met": 2, "missed": 8, "unknown": 5})
        self.assertEqual(self.o.summary()["outcomes"]["error"], 2)
        self.assertIsNone(_value(self.o, "ttft_seconds_count", model="unhappy"))
        self.assertEqual(_value(self.o, "request_duration_seconds_count", model="unhappy"), 6)

    def test_safe_snapshot_counters_and_stale_series(self):
        admission = {
            "models": {"chat": {"slots": 2, "tokens": 3, "active": 1, "queued": 9}},
            "rejected": {"queue_full": 7, "private": 23},
        }
        pools = {
            "p": {
                "model": "chat",
                "ready": True,
                "slots": 3,
                "metrics_age_s": None,
                "base_url": "https://private.example",
                "api_key": "private",
            }
        }
        for _ in range(2):
            self.o.snapshot(admission=admission, pools=pools)
        self.assertEqual(_value(self.o, "pool_ready", pool="p", model="chat"), 1)
        self.assertIsNone(_value(self.o, "pool_metrics_age_seconds", pool="p", model="chat"))
        self.assertEqual(_value(self.o, "admission_queued", model="chat"), 9)
        self.assertEqual(_value(self.o, "admission_rejected_total", reason="queue_full"), 7)
        self.assertEqual(_value(self.o, "slo_requests_total", model="chat", result="met"), 0)
        self.assertNotIn("private", self.o.render().decode())
        self.o.snapshot(admission={"rejected": {"queue_full": 2}}, pools={})
        self.assertEqual(_value(self.o, "admission_rejected_total", reason="queue_full"), 9)
        self.assertIsNone(_value(self.o, "pool_ready", pool="p", model="chat"))
        self.assertIsNone(_value(self.o, "admission_queued", model="chat"))

    def test_bounded_history_and_untrusted_values(self):
        trace = self.o.begin("https://private.example", "sk-private", "Bearer private")
        for invalid in (-1, float("inf"), float("nan")):
            trace.stage("admission", invalid)
        trace.stage("private", 4)
        for _ in range(40):
            trace.attempt("https://private.example", "private")
        trace.finish(500, "private", prompt_tokens=-1, completion_tokens=True)
        entry = self.o.recent()[0]
        self.assertEqual(entry["outcome"], "error")
        self.assertEqual(entry["completion_tokens"], 0)
        self.assertEqual(entry["prompt_tokens"], 0)
        self.assertEqual(entry["stages_ms"], {})
        self.assertEqual(len(entry["attempts"]), 16)
        entry["attempts"].clear()
        self.assertEqual(len(self.o.recent()[0]["attempts"]), 16)
        self.assertNotIn("private", json.dumps(self.o.recent()) + self.o.render().decode())
        for _ in range(260):
            self.o.begin("chat", "tenant").finish(200, "ok")
        self.assertEqual(len(self.o.recent(limit=500)), 256)
        self.assertEqual(self.o.recent(request_id=trace.request_id), [])
        self.assertEqual(self.o.recent(limit=0), [])

    def test_control_status_tracks_unknown_loss_and_recovery(self):
        state = {"model": "chat", "ready": True, "metrics_enabled": True, "metrics_fresh": False}
        pools = {
            "a": state,
            "b": dict(state, metrics_enabled=False),
            "c": dict(state, ready=False),
        }
        admission = {"rejected": {"quota_unavailable": 3, "quota_expired": 1}}
        self.o.snapshot(admission=admission, pools=pools, quota={"available": None})
        self.assertIsNone(self.o.summary()["control"]["quota_available"])
        self.assertTrue(math.isnan(_value(self.o, "quota_available")))
        for _ in range(2):
            self.o.snapshot(
                admission=admission,
                pools=pools,
                ready=True,
                catalog_enabled=True,
                reload_error="private config error",
                reload_failures=3,
                quota={
                    "active": 5,
                    "available": False,
                    "lost": 1,
                    "failures": 8,
                    "url": "private",
                    "rejected": admission["rejected"],
                },
            )
        status = self.o.summary()["control"]
        self.assertNotIn("private", json.dumps(status) + self.o.render().decode())
        self.assertTrue(status["ready"])
        self.assertTrue(status["reload_error"])
        self.assertFalse(status["quota_available"])
        self.assertEqual(status["stale_pools"], 1)
        for key, value in status.items():
            metric = (
                key + "_total"
                if key in ("quota_lost", "reload_failures", "quota_failures")
                else key
            )
            self.assertEqual(_value(self.o, metric), value)
        self.assertEqual(
            _value(self.o, "admission_rejected_total", reason="quota_unavailable"), 3
        )
        state["metrics_fresh"] = True
        self.o.snapshot(
            admission=admission,
            pools=pools,
            ready=True,
            catalog_enabled=True,
            reload_failures=3,
            quota={"available": True, "lost": 1, "failures": 8},
        )
        self.assertEqual(_value(self.o, "quota_available"), 1)
        self.assertEqual(_value(self.o, "reload_error"), 0)
        self.assertEqual(_value(self.o, "stale_pools"), 0)
        self.assertEqual(_value(self.o, "quota_failures_total"), 8)

    async def test_log_rotation_drain_and_error_isolation(self):
        with TemporaryDirectory() as directory, patch.object(_Log, "max_bytes", 950):
            path = Path(directory) / "requests.jsonl"
            obs = Observer(log_dir=Path(directory))
            for _ in range(16):
                trace = obs.begin("chat", "customer", "Bearer private")
                trace.attempt("a", "load")
                trace.finish(200, "ok")
            await obs.close()
            await obs.close()
            self.assertRaises(RuntimeError, obs.begin, "chat", "customer")
            files = list(path.parent.glob("requests.jsonl*"))
            self.assertEqual(len(files), 4)
            self.assertEqual(_value(obs, "log_dropped_total"), 0)
            self.assertEqual(
                json.loads(path.read_text().splitlines()[-1])["request_id"], trace.request_id
            )
            for file in files:
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)
                self.assertLessEqual(file.stat().st_size, _Log.max_bytes)
                self.assertNotIn("private", file.read_text())
                for line in file.read_text().splitlines():
                    self.assertEqual(json.loads(line)["outcome"], "ok")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            target = Path(directory) / "target"
            target.write_text("unchanged")
            path.symlink_to(target)
            obs = Observer(log_dir=Path(directory))
            obs.begin("chat", "customer").finish(200, "ok")
            await obs.close()
            self.assertEqual(_value(obs, "log_dropped_total"), 1)
            self.assertEqual(target.read_text(), "unchanged")
            self.assertEqual(obs.summary()["requests"], 1)

    def test_otlp_rejects_malformed_configuration(self):
        for endpoint in ("file:///tmp", "http://token@localhost", "https://localhost/?secret"):
            self.assertRaises(ValueError, Observer, otlp_endpoint=endpoint)

    @unittest.skipUnless(os.getenv("DI_LIVE") == "1", "set DI_LIVE=1 for the local collector")
    async def test_loopback_otlp_protobuf(self):
        try:
            from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
                ExportTraceServiceRequest,
            )
        except ImportError:
            self.skipTest("OTLP HTTP exporter not installed")
        sent = []

        class Collector(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                sent.append((self.path, ExportTraceServiceRequest.FromString(body)))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", "0")
                self.end_headers()

        with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}, clear=True):
                    obs = Observer(otlp_endpoint=f"http://127.0.0.1:{server.server_port}")
                    try:
                        trace = obs.begin("chat", "private", _PARENT)
                        trace.attempt("pool", "load")
                        trace.stage("routing", 0.003)
                        self.now += 0.01
                        trace.token()
                        trace.finish(200, "ok", ttft_slo_ms=20)
                        obs.begin("chat", "private", _PARENT[:-2] + "00").finish(200, "ok")
                    finally:
                        await obs.close()
            finally:
                await asyncio.to_thread(server.shutdown)
                thread.join()
        self.assertEqual(len(sent), 1)
        path, request = sent[0]
        self.assertEqual(path, "/v1/traces")
        self.assertNotIn(b"private", request.SerializeToString())
        resource = request.resource_spans[0]
        self.assertEqual(resource.resource.attributes[0].value.string_value, "infershuttle")
        spans = resource.scope_spans[0].spans
        self.assertEqual(len(spans), 1)
        span = spans[0]
        self.assertEqual(span.trace_id.hex(), trace.trace_id)
        self.assertEqual(span.span_id.hex(), trace.span_id)
        self.assertEqual(span.parent_span_id.hex(), "b" * 16)
        self.assertEqual(
            [event.name for event in span.events],
            ["gateway.dispatch", "gateway.routing", "gateway.first_token"],
        )

    @unittest.skipUnless(find_spec("yaml"), "requires PyYAML")
    def test_dashboard_and_alerts_use_exported_metrics(self):
        import yaml
        from prometheus_client.parser import text_string_to_metric_families

        for filename in ("prometheus.yml", "prometheus-kubernetes.yml"):
            config = yaml.safe_load((_DEPLOY / filename).read_text())
            self.assertEqual(config["rule_files"], ["alerts.yml"])
            (scrape,) = config["scrape_configs"]
            self.assertEqual(scrape["job_name"], "infershuttle")
            self.assertEqual(scrape["metrics_path"], "/metrics")
            self.assertFalse(scrape["follow_redirects"])
            self.assertEqual(
                scrape["authorization"],
                {"type": "Bearer", "credentials_file": "/run/secrets/infershuttle-metrics-key"},
            )
        self.o.snapshot(
            admission={"models": {"chat": {"slots": 2, "token_limit": 100}}},
            pools={
                "p": {"model": "chat", "blocked": "fleet_mismatch", **dict.fromkeys(_POOL, 1)}
            },
            ready_by_model={"chat": False},
        )
        self.o.begin("chat", "tenant").finish(503, "rejected", reason="fleet_mismatch")
        trace = self.o.begin("chat", "tenant")
        trace.stage("admission", 0.025)
        trace.attempt("p", "load")
        trace.token()
        self.now += 0.1
        trace.token()
        trace.finish(200, "ok", completion_tokens=4, tpot_slo_ms=500)
        samples = {
            sample.name: set(sample.labels) | {"job", "instance"}
            for family in text_string_to_metric_families(self.o.render().decode())
            for sample in family.samples
        }
        dashboard = json.loads((_DEPLOY / "grafana.json").read_text())
        rules = yaml.safe_load((_DEPLOY / "alerts.yml").read_text())["groups"][0]["rules"]
        expressions = [rule["expr"] for rule in rules]
        occupied = set()
        for panel in dashboard["panels"]:
            expressions.extend(target["expr"] for target in panel["targets"])
            box = panel["gridPos"]
            self.assertLessEqual(box["x"] + box["w"], 24)
            cells = {
                (x, y)
                for x in range(box["x"], box["x"] + box["w"])
                for y in range(box["y"], box["y"] + box["h"])
            }
            self.assertFalse(occupied & cells)
            occupied.update(cells)
        for expr in expressions:
            self.assertIn('job="infershuttle"', expr)
            self.assertEqual(expr.count("("), expr.count(")"))
            found = re.findall(r"(infershuttle_\w+)\{([^}]+)\}", expr)
            self.assertTrue(found or "up{" in expr)
            for metric, matchers in found:
                self.assertIn(metric, samples)
                for label in re.findall(r"(\w+)=~?", matchers):
                    self.assertIn(label, samples[metric], msg=expr)

    @unittest.skipUnless(shutil.which("promtool"), "add Prometheus 3 promtool to PATH")
    def test_promtool(self):
        def run(*args, data=None):
            process = subprocess.run(
                ["promtool", *args],
                cwd=_DEPLOY,
                input=data,
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(
                process.returncode, 0, (args, process.stdout.decode(), process.stderr.decode())
            )

        self.o.snapshot(
            admission={"models": {"chat": dict.fromkeys(_SLOTS, 4)}},
            pools={
                "a": {"model": "chat", "blocked": "policy_mismatch", **dict.fromkeys(_POOL, 1)}
            },
            ready_by_model={"chat": False},
        )
        self.o.begin("chat", "tenant").finish(503, "rejected", reason="policy_mismatch")
        trace = self.o.begin("chat", "tenant")
        trace.stage("routing", 0.002)
        trace.attempt("a", "load")
        trace.token()
        self.now += 0.02
        trace.token()
        trace.finish(200, "ok", prompt_tokens=8, completion_tokens=3, tpot_slo_ms=100)
        run("check", "metrics", data=self.o.render())
        run("check", "config", "--syntax-only", "prometheus.yml", "prometheus-kubernetes.yml")
        run("check", "rules", "alerts.yml")
        run("test", "rules", "alerts.test.yml")
        dashboard = json.loads((_DEPLOY / "grafana.json").read_text())
        for panel in dashboard["panels"]:
            for target in panel["targets"]:
                expr = (
                    target["expr"]
                    .replace("$__rate_interval", "5m")
                    .replace("$instance", ".*")
                    .replace("$model", ".*")
                )
                run("--experimental", "promql", "format", expr)

    @unittest.skipUnless(
        all(find_spec(name) for name in ("httpx", "starlette", "uvicorn")),
        "requires platform dependencies",
    )
    async def test_asgi_headers_status_and_read_only_scrape(self):
        import httpx

        from infer.platform.config import Config, Model, Server, Tenant
        from infer.platform.pools import PoolSpec
        from infer.platform.routing import Routes
        from infer.platform.runtime import Runtime
        from infer.platform.server import create_app

        cfg = Config(
            server=Server(ttft_slo_ms=1000, tpot_slo_ms=100),
            path=Path("unused"),
            tenants=(Tenant("demo", ("chat",), "private-client"),),
            pools=(
                PoolSpec(
                    "a", "chat", "mock", "http://private/v1", metrics_url="http://private/metrics"
                ),
            ),
            models={"chat": Model("chat")},
            admin_key="private-admin",
            metrics_key="private-metrics",
        )
        dispatched = []

        def upstream(req):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "mock"}]})
            if req.url.path == "/metrics":
                return httpx.Response(503)
            dispatched.append(req.headers)
            frames = (
                {"choices": [{"delta": {"content": "private-first"}}]},
                {"choices": [{"delta": {"content": "private-last"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 5}},
            )
            body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
            if len(dispatched) == 1:
                body += "data: [DONE]\n\n"
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=body
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream), trust_env=False)
        rt = Runtime(cfg, Routes(cfg), client=client, probes=client)
        app = create_app(cfg, runtime=rt)
        admin = {"Authorization": "Bearer " + cfg.admin_key}
        reader = {"Authorization": "Bearer " + cfg.metrics_key}
        tenant = {"Authorization": "Bearer " + cfg.tenants[0].key, "traceparent": _PARENT}
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as gateway,
        ):
            data = {
                "model": "chat",
                "messages": [{"role": "user", "content": "private-input"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            response = await gateway.post("/v1/chat/completions", headers=tenant, json=data)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(dispatched), 1)
            for name in ("traceparent", "x-request-id"):
                self.assertEqual(response.headers[name], dispatched[0][name])
            self.assertNotIn("authorization", dispatched[0])
            request_id = response.headers["x-request-id"]
            traces = await gateway.get(
                "/admin/traces", headers=admin, params={"request_id": request_id}
            )
            (entry,) = traces.json()["traces"]
            self.assertEqual(entry["trace_id"], "a" * 32)
            self.assertEqual(entry["slo"], "met")
            self.assertEqual(entry["completion_tokens"], 5)
            # The next response ends after the usage event, with no [DONE].
            interrupted = await gateway.post("/v1/chat/completions", headers=tenant, json=data)
            self.assertEqual(interrupted.status_code, 200)
            self.assertIn("stream_interrupted", interrupted.text)
            status = await gateway.get("/admin/status", headers=admin)
            summary = status.json()["observation"]
            self.assertEqual(summary["outcomes"]["interrupted"], 1)
            self.assertEqual(summary["slo"], {"met": 1, "missed": 1, "unknown": 0})
            control = summary["control"]
            self.assertTrue(control["ready"])
            self.assertEqual(control["stale_pools"], 1)
            metrics = await gateway.get("/metrics", headers=reader)
            self.assertIn("infershuttle_stale_pools 1.0", metrics.text)
            self.assertIn(
                'infershuttle_request_failures_total{model="chat",reason="truncated_stream"} 1.0',
                metrics.text,
            )
            self.assertIn('infershuttle_model_ready{model="chat"} 1.0', metrics.text)
            self.assertNotIn("private", metrics.text + traces.text + status.text)
            self.assertNotIn(request_id, metrics.text)
            for path in ("/admin/status", "/admin/traces"):
                self.assertEqual((await gateway.get(path, headers=reader)).status_code, 401)
            self.assertEqual((await gateway.get("/metrics", headers=tenant)).status_code, 401)

    async def test_unauthorized_writes_are_aggregate_only(self):
        def forbidden_lookup():
            raise AssertionError("Unexpected discovery for an unauthorized write")
            yield

        with TemporaryDirectory() as folder:
            obs = Observer(log_dir=Path(folder))
            try:
                for status in (401, 403) * 140:
                    self.assertIsNone(
                        obs.audit(
                            scope="local",
                            operation="drain",
                            instance_id="a" * 32,
                            pool_id="private",
                            pool_ids=forbidden_lookup(),
                            status=status,
                        )
                    )
                self.assertEqual(obs.audits(), [])
                self.assertEqual(obs.summary()["audit"]["results"]["denied"], 280)
                self.assertEqual(
                    _value(
                        obs,
                        "admin_writes_total",
                        scope="local",
                        operation="drain",
                        result="denied",
                    ),
                    280,
                )
                self.assertNotIn("private", obs.render().decode())
            finally:
                await obs.close()
            self.assertEqual(list(Path(folder).iterdir()), [])

    async def test_audit_rotation_and_safe_targets(self):
        with TemporaryDirectory() as folder, patch.object(_Log, "max_bytes", 500):
            obs = Observer(log_dir=Path(folder))
            args = dict(instance_id="f" * 32, scope="fleet", operation="replace")
            try:
                for _ in range(16):
                    obs.audit(**args, pool_id="east", pool_ids=iter(["east"]), status=200)
                obs.audit(**args, pool_id="private", pool_ids=("east",), status=404)
                obs.audit(
                    **args, pool_id="https://private", pool_ids=("https://private",), status=499
                )
                obs.audit(scope="local", operation="private", instance_id="private", status=200)
                token = obs.audit(
                    scope="local", operation="reload", instance_id="private", status=500
                )
                obs.begin("chat", "customer").finish(200, "ok")
                events = obs.audits(limit=4)
                self.assertEqual(
                    [row["result"] for row in events],
                    ["failed", "cancelled", "rejected", "success"],
                )
                self.assertEqual(
                    [row["target"] for row in events], ["gateway", "unknown", "unknown", "pool"]
                )
                self.assertEqual([row["pool_id"] for row in events], [None, None, None, "east"])
                self.assertEqual(events[0]["audit_id"], token)
                self.assertIsNone(events[0]["instance_id"])
                self.assertEqual(events[-1]["instance_id"], "f" * 32)
                self.assertEqual(events[-1]["scope"], "fleet")
                self.assertEqual(events[-1]["operation"], "replace")
                self.assertRegex(events[-1]["recorded_at"], r"\+00:00$")
                events[0].clear()
                self.assertEqual(obs.audits(limit=1)[0]["audit_id"], token)
            finally:
                await obs.close()
            files = sorted(Path(folder).glob("audit.jsonl*"))
            self.assertEqual(len(files), 4)
            for file in files:
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)
                self.assertLessEqual(file.stat().st_size, _Log.max_bytes)
                for line in file.read_text().splitlines():
                    self.assertIn("audit_id", json.loads(line))
                self.assertNotIn("private", file.read_text())
            self.assertNotIn(token, (Path(folder) / "requests.jsonl").read_text())
            for value in ("private", "east", token, "f" * 32):
                self.assertNotIn(value, obs.render().decode())
            self.assertEqual(_value(obs, "audit_log_dropped_total"), 0)
            self.assertEqual(obs.summary()["requests"], 1)
            self.assertEqual(obs.summary()["audit"]["retained"], 19)

    def test_write_audit_error_limit_and_ring_eviction(self):
        fields = dict(scope="local", operation="resume", instance_id="b" * 32)
        with patch("infer.platform.audit.monotonic", lambda: self.now):
            for _ in range(64):
                self.assertIsNotNone(self.o.audit(**fields, status=409))
            self.assertIsNone(self.o.audit(**fields, status=409))
            self.assertEqual(self.o.summary()["audit"]["suppressed"], 1)
            self.assertEqual(_value(self.o, "audit_suppressed_total"), 1)
            self.assertEqual(
                _value(
                    self.o,
                    "admin_writes_total",
                    scope="local",
                    operation="resume",
                    result="rejected",
                ),
                65,
            )
            self.assertIsNotNone(self.o.audit(**fields, status=200))
            self.now += 60
            self.assertIsNotNone(self.o.audit(**fields, status=409))
        for _ in range(270):
            self.o.audit(**fields, status=200)
        self.assertEqual(len(self.o.audits(limit=900)), 256)
        self.assertEqual(len(self.o.audits()), 50)
        self.assertTrue(all(row["status"] == 200 for row in self.o.audits(limit=256)))
        self.assertEqual(self.o.recent(), [])

    async def test_audit_disk_failure_is_independent_of_request_logs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "test"
            original.write_text("unchanged")
            (root / "audit.jsonl").symlink_to(original)
            observer = Observer(log_dir=root)
            observer.audit(scope="local", operation="drain", instance_id="f" * 32, status=200)
            observer.begin("chat", "demo").finish(200, "ok")
            await observer.close()
            self.assertEqual(original.read_text(), "unchanged")
            self.assertEqual(_value(observer, "audit_log_dropped_total"), 1)
            self.assertEqual(_value(observer, "log_dropped_total"), 0)
            self.assertEqual(len(observer.audits()), 1)
            self.assertEqual(json.loads((root / "requests.jsonl").read_text())["outcome"], "ok")

    def test_per_model_readiness_and_domain_faults_do_not_leak(self):
        admission = {
            "chat_connections": 3,
            "rejected": {"gateway_busy": 2, "policy_mismatch": 1, "domain_changed": 1},
        }
        for failure in (
            "policy_mismatch",
            "domain_changed",
            "domain_incomplete",
            "domain_uninitialized",
        ):
            self.o.snapshot(
                admission=admission,
                pools={"a": {"model": "chat", "blocked": failure, "ready": False}},
                ready=True,
                ready_by_model={"chat": False, "small": True},
                quota={"policy_error": failure, "available": True},
                fleet={"error": failure, "domain_id": "private"},
            )
            self.assertEqual(_value(self.o, "model_ready", model="chat"), 0)
            self.assertEqual(_value(self.o, "model_ready", model="small"), 1)
            self.assertEqual(
                _value(self.o, "pool_blocked", pool="a", model="chat", reason=failure), 1
            )
            self.assertEqual(_value(self.o, failure), 1)
            self.assertTrue(self.o.summary()["control"][failure])
            self.assertEqual(_value(self.o, "quota_available"), 1)
        self.assertEqual(_value(self.o, "chat_connections"), 3)
        self.assertEqual(_value(self.o, "admission_rejected_total", reason="gateway_busy"), 2)
        self.assertEqual(_value(self.o, "admission_rejected_total", reason="policy_mismatch"), 1)
        self.assertEqual(_value(self.o, "admission_rejected_total", reason="domain_changed"), 1)
        self.o.snapshot(
            admission=admission,
            pools={"a": {"model": "chat", "blocked": "private"}},
            ready_by_model={"chat": False},
        )
        self.assertIsNone(_value(self.o, "model_ready", model="small"))
        self.assertIsNone(
            _value(self.o, "pool_blocked", pool="a", model="chat", reason="domain_changed")
        )
        self.assertEqual(_value(self.o, "domain_changed"), 0)
        self.assertEqual(_value(self.o, "fleet_enabled"), 0)
        self.assertNotIn("private", self.o.render().decode() + json.dumps(self.o.summary()))

    def test_terminal_failure_reason_is_normalized_once(self):
        for raw, expected in (
            ("pool_full", "pool_full"),
            ("domain_changed", "domain_changed"),
            ("invalid_message", "invalid_request"),
            ("private", "other"),
        ):
            trace = self.o.begin("chat", "demo")
            trace.finish(429, "rejected", reason=raw)
            trace.finish(503, "error", reason=raw)
            self.assertEqual(self.o.recent(limit=1)[0]["failure_reason"], expected)
            self.assertEqual(
                _value(self.o, "request_failures_total", model="chat", reason=expected), 1
            )
        self.o.begin("chat", "demo").finish(200, "ok", reason="truncated_stream")
        self.assertIsNone(self.o.recent(limit=1)[0]["failure_reason"])
        self.assertIsNone(
            _value(self.o, "request_failures_total", model="chat", reason="truncated_stream")
        )
        self.assertNotIn("private", self.o.render().decode() + json.dumps(self.o.recent()))

    async def test_log_rotation_cannot_be_redirected_after_start(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            moved, target, live = root / "moved", root / "target", root / "logs"
            target.mkdir()
            observer = Observer(log_dir=live)
            try:
                live.rename(moved)
                live.symlink_to(target, target_is_directory=True)
                observer.audit(
                    scope="local", operation="reload", instance_id="d" * 32, status=200
                )
                observer.begin("chat", "demo").finish(200, "ok")
            finally:
                await observer.close()
            self.assertEqual(list(target.iterdir()), [])
            self.assertEqual(
                {file.name for file in moved.iterdir()}, {"audit.jsonl", "requests.jsonl"}
            )


@unittest.skipUnless(os.getenv("DI_LIVE") == "1", "set DI_LIVE=1 for the loopback gateway")
class AuditCommandTest(unittest.TestCase):
    def test_serve_and_admin_audit_do_not_expose_headers_or_unrecognized_ids(self):
        from benchmarks.drill.backend import LocalBackend
        from benchmarks.drill.harness import ROOT, LocalGateway

        owner = secrets.token_hex(16)
        with LocalBackend("east") as engine, LocalGateway([engine]) as gateway:
            path = "/admin/pools/east/drain"
            denied = gateway.request(path, key=gateway.api_key, body={})
            self.assertEqual(denied.status, 401)
            self.assertNotIn("x-infershuttle-audit-id", denied.headers)
            args = dict(key=gateway.admin_key, headers={"X-Drain-Owner": owner})
            drain = gateway.request(path, body={}, **args)
            self.assertEqual(drain.status, 200)
            refusal = gateway.request(
                "/admin/fleet/pools/east/replace", body={"version": "private-marker"}, **args
            )
            self.assertEqual(refusal.status, 409)  # Shared fleet is deliberately disabled.
            unknown = gateway.request("/admin/pools/private-name/drain", body={}, **args)
            self.assertEqual(unknown.status, 404)
            result = subprocess.run(
                ["./di", "admin", "--base-url", gateway.root_url, "audit", "--limit", "5"],
                cwd=ROOT,
                env={
                    **os.environ,
                    "INFER_ADMIN_KEY": gateway.admin_key,
                    "DI_PYTHON": sys.executable,
                },
                capture_output=True,
                timeout=15,
                check=True,
            )
            events = json.loads(result.stdout)["events"]
            self.assertEqual([e["status"] for e in events], [404, 409, 200])
            self.assertEqual([e["pool_id"] for e in events], [None, "east", "east"])
            self.assertEqual([e["scope"] for e in events], ["local", "fleet", "local"])
            self.assertEqual(events[-1]["audit_id"], drain.headers["x-infershuttle-audit-id"])
            self.assertEqual(events[-1]["instance_id"], gateway.status()["instance_id"])
            self.assertNotIn(gateway.root_url.encode(), result.stdout)
        for value in (
            gateway.api_key,
            gateway.admin_key,
            owner,
            "private-name",
            "private-marker",
        ):
            self.assertNotIn(value.encode(), result.stdout + gateway.logs)
