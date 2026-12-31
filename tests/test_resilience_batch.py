"""Local validation for the default non-executing fleet-sweep entry point."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from benchmarks.resilience.cli import main
from benchmarks.resilience.exercise import ExerciseError, MissingReceipt
from benchmarks.resilience.fleet import Fleet
from tests.test_resilience import httpx


@unittest.skipIf(httpx is None, "fleet target validation uses HTTP URL parsing")
class BatchPreview(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "new"
        self.argv = [
            "fleet-sweep",
            "--isolated-test",
            "--base-url",
            "http://127.0.0.1:14000/v1",
            "--base-url",
            "http://127.0.0.1:14001/v1",
            "--fleet-revision",
            "a" * 32,
            "--topology-id",
            "pair",
            "--pools",
            "a,b",
            "--model",
            "chat",
            "--source",
            "inference",
            "--hardware",
            "fixture",
            "--config-id",
            "test",
            "--rates",
            "8,12,16,20,24",
            "--seeds",
            "1,2,3",
            "--requests",
            "96",
            "--max-inflight",
            "128",
            "--out",
            str(self.folder),
        ]

    def preview(self, argv):
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("asyncio.run", side_effect=AssertionError("no execution allowed")),
            patch("socket.socket.connect", side_effect=AssertionError("no network allowed")),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            try:
                code = main(argv)
            except SystemExit as exc:
                code = exc.code
        return code, output.getvalue(), errors.getvalue()

    def test_preview_is_read_only_and_checks_each_gateway(self):
        code, out, err = self.preview(self.argv)
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["total_trials"], 15)
        self.assertEqual(result["total_phases"], 45)
        self.assertEqual(result["total_attempts"], 4320)
        self.assertAlmostEqual(result["planned_arrival_seconds"], 313.2)
        self.assertEqual(result["per_phase_by_seed"]["1"]["g0"]["long"], 11)
        self.assertNotIn("a" * 32, out)
        self.assertNotIn("127.0.0.1", out)
        self.assertFalse(self.folder.exists())

    def test_bad_plans_do_not_start_or_write(self):
        for field, value in (
            ("--base-url", "https://example.invalid/v1"),
            ("--base-url", "http://127.0.0.1:14001/v1"),
            ("--base-url", "http://localhost:14000/v1"),
            ("--fleet-revision", "not-a-revision"),
            ("--rates", "8,8"),
            ("--rates", "16,8"),
            ("--seeds", "1,1"),
            ("--seeds", ",".join(map(str, range(21)))),
            ("--pools", ",".join(f"p{i}" for i in range(33))),
            ("--requests", "2223"),
            ("--requests", "20"),
            ("--max-inflight", "1025"),
            ("--config-id", "https://example.invalid"),
        ):
            with self.subTest(field=field, value=value):
                args = self.argv.copy()
                args[args.index(field) + 1] = value
                self.assertEqual(self.preview(args)[0], 2)
        for flags in (
            ["--max-tokens", "1"],
            ["--min-per-workload", "11"],
            ["--long-input", "12"],
            ["--allow-remote"],
            ["--exec"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(self.preview(self.argv + flags)[0], 2)
        self.assertEqual(self.preview([self.argv[0], *self.argv[2:]])[0], 2)
        self.assertFalse(self.folder.exists())
        self.folder.mkdir()
        self.assertEqual(self.preview(self.argv)[0], 2)
        self.assertEqual(list(self.folder.iterdir()), [])


class ResumeReceipt(unittest.IsolatedAsyncioTestCase):
    async def test_lost_resume_ack_cannot_authorize_the_next_round(self):
        node = AsyncMock()
        node.model = "chat"
        node.pools = ["a", "b"]
        fleet = Fleet([node], ["instance"], "a" * 32, {})
        fleet.observe = AsyncMock(return_value={"g0": {"active": 0}})
        fleet._write = AsyncMock(side_effect=MissingReceipt("response missing"))
        node._request.return_value = {"revision": "b" * 32}
        stage = {"drain_acknowledged": True, "complete": False}
        with self.assertRaisesRegex(ExerciseError, "receipt was lost"):
            await fleet._restore("a", "x" * 32, node, stage)
        fleet._write.assert_awaited_once()
        self.assertEqual(fleet.revision, "a" * 32)
        self.assertEqual(stage["recovery"], "observed_without_receipt")
        self.assertTrue(stage["restored"])
        self.assertFalse(stage["complete"])
        fleet.observe.assert_awaited_with(wait=True, readback="b" * 32)
