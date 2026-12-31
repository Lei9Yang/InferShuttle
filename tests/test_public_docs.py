"""Offline navigation and copy/paste checks for the published serving guide."""

import ast
import json
import re
import shutil
import subprocess
import tomllib
import unittest
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted(
    [
        *ROOT.glob("*.md"),
        *ROOT.glob("docs/platform/*.md"),
        *ROOT.glob("deploy/**/*.md"),
    ]
)


@lru_cache
def parse(file):
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark").enable("table").parse(file.read_text())


def headings(file):
    tokens = parse(file)
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[i + 1].content.lower().strip()
            yield re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


@unittest.skipUnless(find_spec("markdown_it"), "requires markdown-it-py for offline docs checks")
class PublicDocs(unittest.TestCase):
    def test_internal_links(self):
        for file in GUIDES:
            for token in parse(file):
                for link in token.children or []:
                    if link.type not in ("link_open", "image"):
                        continue
                    uri = urlsplit(link.attrGet("href") or link.attrGet("src"))
                    if uri.scheme == "https":
                        continue
                    with self.subTest(page=file.name, link=uri.geturl()):
                        self.assertFalse(uri.scheme or uri.netloc)
                        path = (file.parent / unquote(uri.path)).resolve() if uri.path else file
                        self.assertTrue(path.is_relative_to(ROOT) and path.exists(), str(path))
                        if path.suffix == ".svg":
                            ElementTree.parse(path)
                        if path.suffix == ".md" and uri.fragment:
                            self.assertIn(unquote(uri.fragment), list(headings(path)))

    def test_snippets_parse_without_execution(self):
        formats = {"python": ast.parse, "toml": tomllib.loads, "json": json.loads}
        if find_spec("yaml"):
            import yaml

            formats["yaml"] = yaml.safe_load
        for file in GUIDES:
            for token in parse(file):
                if token.type != "fence":
                    continue
                with self.subTest(page=file.name, line=token.map[0] + 1):
                    if token.info in formats:
                        formats[token.info](token.content)
                    if token.info in ("bash", "sh") and shutil.which("bash"):
                        result = subprocess.run(
                            ["bash", "-n"], input=token.content, text=True, capture_output=True
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
