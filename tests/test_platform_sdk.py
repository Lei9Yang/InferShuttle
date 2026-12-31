"""Exercise the documented example against an actual SDK, CLI and loopback server."""

import json
import os
import subprocess
import sys
import tomllib
import unittest
from importlib.util import find_spec

from benchmarks.drill.backend import LocalBackend
from benchmarks.drill.harness import ROOT, LocalGateway, wait_for

EXAMPLE = ROOT / "configs/serve.single.toml"


class ExampleGateway(LocalGateway):
    def _config(self, folder):
        text = EXAMPLE.read_text()
        config = tomllib.loads(text)
        upstream = config["pools"][0]
        return text.replace(upstream["base_url"], self.backends[0].base_url).replace(
            f"port = {config['server']['port']}", f"port = {self.port}"
        )


@unittest.skipUnless(
    os.environ.get("DI_LIVE") == "1" and find_spec("openai"), "needs DI_LIVE=1 and OpenAI SDK"
)
class ExampleClient(unittest.TestCase):
    def test_same_openai_client_across_pool_changes(self):
        import httpx
        from openai import OpenAI

        spec = tomllib.loads(EXAMPLE.read_text())["pools"][0]
        model, upstream = spec["model"], spec["upstream_model"]
        with (
            LocalBackend("a", model=upstream) as east,
            LocalBackend("b", model=upstream) as west,
            ExampleGateway([east]) as gateway,
            OpenAI(
                base_url=gateway.base_url,
                api_key=gateway.api_key,
                http_client=httpx.Client(trust_env=False),
                max_retries=0,
                timeout=5,
            ) as client,
        ):
            cfg = gateway._folder / "gateway.toml"
            env = dict(
                os.environ,
                DI_PYTHON=sys.executable,
                INFER_API_KEY=gateway.api_key,
                INFER_ADMIN_KEY=gateway.admin_key,
                NO_PROXY="127.0.0.1",
            )

            def cli(*args):
                result = subprocess.run(
                    ["./di", *args], cwd=ROOT, env=env, capture_output=True, timeout=15
                )
                self.assertEqual(result.returncode, 0, args)
                for secret in (gateway.api_key, gateway.admin_key):
                    self.assertNotIn(secret.encode(), result.stdout + result.stderr)
                return result.stdout

            def admin(*args):
                return cli("admin", "--base-url", gateway.root_url, *args)

            cli("serve", "--config", str(cfg), "--check")
            cli("verify-pool", "--config", str(cfg), "--pool", "a")
            cli("smoke", "--model", model, "--base-url", gateway.base_url)
            self.assertEqual([m.id for m in client.models.list()], [model])
            options = {
                "model": model,
                "messages": [{"role": "user", "content": "什么是 KV Cache？ /no_think"}],
                "max_tokens": 80,
            }
            reply = client.chat.completions.create(**options)
            self.assertEqual(reply.model, model)
            self.assertEqual(reply.choices[0].message.content, "a says hello")

            cfg.write_text(
                cfg.read_text()
                + '\n[[pools]]\nid = "b"\n'
                + f"model = {json.dumps(model)}\nupstream_model = {json.dumps(upstream)}\n"
                + f"base_url = {json.dumps(west.base_url)}\nslots = 8\n"
            )
            cli("verify-pool", "--config", str(cfg), "--pool", "b")
            admin("reload")
            wait_for(lambda: gateway.status()["pools"]["b"]["ready"], "second pool")
            admin("drain", "--pool", "a", "--wait", "3")
            count = east.requests
            with client.chat.completions.create(
                **options, stream=True, stream_options={"include_usage": True}
            ) as stream:
                events = list(stream)
            choices = [e.choices[0] for e in events if e.choices]
            self.assertTrue(all(e.model == model for e in events))
            self.assertEqual("".join(c.delta.content or "" for c in choices), "b says hello")
            self.assertEqual(choices[-1].finish_reason, "stop")
            self.assertEqual(events[-1].usage.completion_tokens, 3)
            self.assertEqual(east.requests, count)
            admin("resume", "--pool", "a")
            self.assertTrue(json.loads(admin("status"))["pools"]["a"]["ready"])
            admin("audit")
            admin("drain", "--wait", "3")
            self.assertEqual(gateway.request("/readyz").status, 503)
