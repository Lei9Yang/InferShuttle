"""Exercise the local pool source protocol without a running inference backend."""

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from infer.platform import catalog
from infer.platform.config import load_config, parse_pool


def pool(name, port=8000, *, model="chat", upstream="local-chat", slots=2):
    return f"""[[pools]]
id = "{name}"
model = "{model}"
upstream_model = "{upstream}"
base_url = "http://127.0.0.1:{port}/v1"
slots = {slots}
"""


class CatalogCase:
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.directory = self.root / "pools.d"
        self.source = self.root / "input.toml"
        self.source.write_text(pool("east") + pool("west", 8001))

    def run_cli(self, *args, fail=False):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = catalog.main(["--directory", str(self.directory), *map(str, args)])
        self.assertEqual(code, 2 if fail else 0, err.getvalue())
        self.assertNotIn("private-marker", out.getvalue() + err.getvalue())
        if fail:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
            return err.getvalue()
        self.assertEqual(err.getvalue(), "")
        return json.loads(out.getvalue())

    def add(self):
        return self.run_cli("add", "local", "--file", self.source)


class CatalogTests(CatalogCase, unittest.TestCase):
    def test_real_cli_lifecycle_and_deterministic_discovery(self):
        initial = self.add()
        self.assertEqual(initial, self.run_cli("list"))
        self.assertEqual(initial, self.run_cli("validate"))
        self.assertEqual(initial["sources"], {"local.toml": ["east", "west"]})
        self.assertEqual(initial["pool_count"], 2)
        self.assertNotIn("127.0.0.1", json.dumps(initial))
        self.assertEqual(stat.S_IMODE((self.directory / "local.toml").stat().st_mode), 0o600)
        self.source.write_text(pool("alpha", 8002) + "# private-marker\n")
        added = self.run_cli("add", "a", "--file", self.source, "--revision", initial["revision"])
        self.assertNotIn("private-marker", (self.directory / "a.toml").read_text())
        self.assertEqual(
            [item["id"] for item in catalog.read_pools(self.directory)], ["alpha", "east", "west"]
        )
        self.assertNotEqual(added["revision"], initial["revision"])
        self.source.write_text(pool("east", 9000))
        updated = self.run_cli(
            "replace", "local", "--file", self.source, "--revision", added["revision"]
        )
        self.assertEqual(updated["pool_count"], 2)
        removed = self.run_cli("remove", "a", "--revision", updated["revision"])
        self.assertEqual(removed["pool_count"], 1)
        self.assertEqual(
            catalog.read_pools(self.directory)[0]["base_url"], "http://127.0.0.1:9000/v1"
        )
        self.run_cli("remove", "local", "--revision", removed["revision"], fail=True)
        self.assertEqual(removed, self.run_cli("list"))

    def test_invalid_or_stale_changes_leave_original_bytes_intact(self):
        initial = self.add()
        revision = initial["revision"]
        original = (self.directory / "local.toml").read_bytes()
        self.run_cli("add", "local", "--file", self.source, fail=True)
        self.run_cli("add", "second", "--file", self.source, fail=True)
        self.run_cli("remove", "local", fail=True)
        self.run_cli("remove", "missing", "--revision", revision, fail=True)
        self.run_cli("add", "a", "--file", self.source, "--revision", "old", fail=True)
        for source in (
            "",
            "[[pools]]\nid = 'private-marker",
            "[[pools]]\nid = 'x'",
            "pools = []",
            "other = 1\n" + pool("x"),
            pool("x") + pool("x", 8001),
            pool("x", slots=0),
            pool("x") + 'api_key = "private-marker"\n',
            pool("x") + 'api_key_env = "private-marker"\n',
            pool("x") + 'adapter = "unsupported"\n',
            pool("x").replace("127.0.0.1", "user:private-marker@127.0.0.1"),
            pool("x").replace("/v1", "/v1?key=private-marker"),
        ):
            with self.subTest(source=source):
                self.source.write_text(source)
                self.run_cli(
                    "replace", "local", "--file", self.source, "--revision", revision, fail=True
                )
                self.assertEqual(original, (self.directory / "local.toml").read_bytes())
        self.run_cli("add", "local", "--secret", "private-marker", fail=True)
        self.assertEqual(initial, self.run_cli("list"))

    def test_read_never_returns_partial_catalog_and_allows_repair(self):
        self.add()
        broken = self.directory / "broken.toml"
        for data in (
            b"\xff",
            b"[[pool",
            b"",
            pool("east").encode(),
            b"#" * (catalog._MAX_FILE + 1),
        ):
            broken.write_bytes(data)
            broken.chmod(0o600)
            with self.assertRaises(ValueError):
                catalog.read_pools(self.directory)
        broken.write_bytes(b"[[pools]]\nid = ")
        error = self.run_cli("list", fail=True)
        revision = error.split("current revision ")[1].split(")")[0]
        self.run_cli("remove", "broken", "--revision", revision)
        self.assertEqual(len(catalog.read_pools(self.directory)), 2)

    def test_refuses_unsafe_paths_links_and_nonregular_sources(self):
        for name in ("../escape", "with/slash", ".hidden", "west.toml", "a\nb", "A"):
            self.run_cli("add", name, "--file", self.source, fail=True)
        self.assertFalse((self.root / "escape.toml").exists())
        self.directory.symlink_to(self.root, target_is_directory=True)
        self.run_cli("add", "local", "--file", self.source, fail=True)
        self.assertFalse((self.root / "local.toml").exists())
        self.directory.unlink()
        self.add()
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        for directory in (alias / "pools.d", self.directory / ".." / "pools.d"):
            with self.assertRaises(ValueError):
                catalog.read_pools(directory)
        linked = self.directory / "linked.toml"
        for create in (
            lambda: linked.symlink_to(self.source),
            lambda: linked.hardlink_to(self.source),
            lambda: os.mkfifo(linked),
            linked.mkdir,
        ):
            create()
            with self.assertRaises(ValueError):
                catalog.read_pools(self.directory)
            if linked.is_dir():
                linked.rmdir()
            else:
                linked.unlink()
        untrusted = self.root / "untrusted.toml"
        untrusted.symlink_to(self.source)
        self.run_cli("add", "new", "--file", untrusted, fail=True)

    def test_failed_atomic_replace_preserves_prior_snapshot(self):
        initial = self.add()
        self.source.write_text(pool("new"))
        with patch.object(catalog.os, "replace", side_effect=OSError("private-marker")):
            self.run_cli(
                "replace",
                "local",
                "--file",
                self.source,
                "--revision",
                initial["revision"],
                fail=True,
            )
        self.assertEqual(initial, self.run_cli("list"))
        self.assertEqual(os.listdir(self.directory), ["local.toml"])

    def test_repeated_bad_directory_poll_closes_source_descriptors(self):
        self.directory.mkdir()
        (self.directory / "bad.toml").mkdir()
        original = os.open
        descriptors = []

        def track(path, *args, **kwargs):
            fd = original(path, *args, **kwargs)
            if path == "bad.toml":
                descriptors.append(fd)
            return fd

        with patch.object(catalog.os, "open", side_effect=track):
            for _ in range(10):
                with self.assertRaises(ValueError):
                    catalog.read_pools(self.directory)
        for fd in descriptors:
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_out_of_band_edit_between_read_and_write_is_detected(self):
        initial = self.add()
        self.source.write_text(pool("replacement"))
        external = pool("outside")
        encode = catalog._encode

        def edit(pools):
            (self.directory / "local.toml").write_text(external)
            return encode(pools)

        with patch.object(catalog, "_encode", side_effect=edit):
            error = self.run_cli(
                "replace",
                "local",
                "--file",
                self.source,
                "--revision",
                initial["revision"],
                fail=True,
            )
        self.assertIn("Unexpected catalog change", error)
        self.assertEqual((self.directory / "local.toml").read_text(), external)

    def test_keeps_environment_reference_without_resolving_secret(self):
        self.source.write_text(pool("east") + 'api_key_env = "DI_EAST_KEY"\n')
        with patch.dict(os.environ, {"DI_EAST_KEY": "private-marker"}):
            self.add()
            snapshot = self.run_cli("validate")
        text = (self.directory / "local.toml").read_text()
        self.assertIn("DI_EAST_KEY", text)
        self.assertNotIn("private-marker", text)
        self.assertNotIn("DI_EAST_KEY", json.dumps(snapshot))

    def test_rejects_duplicate_endpoints_across_sources_and_preserves_distinct_models(self):
        def spec(base, **values):
            item = {
                "id": "east",
                "model": "chat",
                "upstream_model": "local-chat",
                "base_url": base,
            }
            return parse_pool({**item, **values})

        first = spec("https://CHAT.example.org:443/api/v1/")
        same = spec("https://chat.example.org./api/v1", id="west")
        with self.assertRaisesRegex(ValueError, "Duplicate pool endpoint"):
            catalog.validate_endpoints([first, same])
        with self.assertRaisesRegex(ValueError, "Duplicate pool endpoint"):
            catalog.validate_endpoints(
                [spec("http://[::1]/v1"), spec("http://[0:0:0:0:0:0:0:1]:80/v1", id="west")]
            )
        catalog.validate_endpoints(
            [
                first,
                spec(same.base_url, id="west", upstream_model="different"),
                spec("https://chat.example.org/API/v1", id="north"),
            ]
        )
        before = self.add()
        self.source.write_text(pool("other", 8000))
        error = self.run_cli("add", "second", "--file", self.source, fail=True)
        self.assertIn("Duplicate pool endpoint", error)
        self.assertNotIn("127.0.0.1", error)
        self.assertEqual(self.run_cli("list"), before)

    def test_rejects_group_or_world_writable_catalog(self):
        before = self.add()
        for path in (self.directory, self.directory / "local.toml"):
            mode = stat.S_IMODE(path.stat().st_mode)
            for mask in (0o002, 0o020):
                path.chmod(mode | mask)
                with self.assertRaisesRegex(ValueError, "write permissions"):
                    catalog.read_pools(self.directory)
                self.run_cli("validate", fail=True)
            path.chmod(mode)
        self.assertEqual(self.run_cli("list"), before)

    def test_di_entry_and_config_resolve_slash_models_and_restrict_credentials(self):
        alias = "Qwen/Qwen3-8B"
        self.source.write_text(
            pool("east", model=alias, upstream=alias)
            + 'adapter = "litellm"\napi_key_env = "DI_EAST_KEY"\n'
            + pool("west", 8001, model=alias, upstream=alias)
        )
        result = subprocess.run(
            [
                "./di",
                "catalog",
                "--directory",
                self.directory,
                "add",
                "local",
                "--file",
                self.source,
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "DI_PYTHON": sys.executable},
        )
        self.assertEqual(json.loads(result.stdout)["pool_count"], 2)
        cfg = self.root / "configs" / "serve.local.toml"
        cfg.parent.mkdir()
        config = f"""[server]
catalog_dir = "../pools.d"
[server.catalog_credentials]
DI_EAST_KEY = "http://127.0.0.1:8000/v1"
[[tenants]]
id = "demo"
models = ["{alias}"]
key_env = "TENANT_KEY"
"""
        environment = {
            "INFER_ADMIN_KEY": "a" * 32,
            "TENANT_KEY": "b" * 32,
            "DI_EAST_KEY": "private-marker",
        }
        with patch.dict(os.environ, environment):
            cfg.write_text(config)
            snapshot = load_config(cfg)
            self.assertEqual([spec.upstream_model for spec in snapshot.pools], [alias, alias])
            self.assertEqual([spec.adapter for spec in snapshot.pools], ["litellm", "openai"])
            self.assertEqual(snapshot.pools[0].api_key, "private-marker")
            self.assertNotIn("private-marker", repr(snapshot))
            cfg.write_text(config.replace(":8000/", ":9000/"))
            with self.assertRaisesRegex(ValueError, "not approved"):
                load_config(cfg)
            shadow = pool("shadow", model=alias, upstream=alias)
            cfg.write_text(config + shadow)
            with self.assertRaisesRegex(ValueError, "Duplicate pool endpoint"):
                load_config(cfg)

    def test_competing_writers_one_revision_allows_one_commit(self):
        revision = self.add()["revision"]
        self.source.write_text(pool("new"))
        args = SimpleNamespace(
            directory=self.directory,
            action="replace",
            name="local",
            file=self.source,
            revision=revision,
        )

        def update():
            try:
                return catalog._execute(args)
            except ValueError as error:
                self.assertIn("Revision conflict", str(error))
                return None

        with ThreadPoolExecutor(max_workers=4) as executor:
            winners = [item for item in executor.map(lambda _: update(), range(4)) if item]
        self.assertEqual(winners, [self.run_cli("list")])
