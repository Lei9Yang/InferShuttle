"""Public result invariants; no GPU, network or full replay bundle required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import results


class PublishedResults(unittest.TestCase):
    def test_recompute_headlines(self):
        self.assertEqual(tuple(round(v, 2) for v in results.scheduling()), (-8.49, 3.66))
        self.assertEqual(tuple(round(v, 2) for v in results.allreduce()), (6.96, 11.47, 1.85))
        self.assertEqual(tuple(round(v, 2) for v in results.transfer()), (14.58, 29.69, -15.77))
        self.assertEqual(tuple(round(v, 1) for v in results.agent_kv()), (865.1, 124.5, 2.7))

    def edit(self, suffix, mutate):
        load = results.rows

        def read(path):
            data = load(path)
            if path.as_posix().endswith(suffix):
                mutate(data)
            return data

        return patch.object(results, "rows", side_effect=read)

    def test_missing_round(self):
        with self.edit("main/rounds.csv", lambda items: items.pop()):
            with self.assertRaisesRegex(ValueError, "incomplete trial matrix"):
                results.scheduling()

    def test_duplicate_round(self):
        with self.edit("tp-holdout.csv", lambda items: items.append(items[0])):
            with self.assertRaisesRegex(ValueError, "Repeated entry"):
                results.allreduce()

    def test_changed_plot(self):
        with patch.object(Path, "read_text", return_value="<svg></svg>"):
            with self.assertRaisesRegex(ValueError, "Chart differs"):
                results.allreduce()

    def test_wrong_throughput_control(self):
        def mutate(items):
            for row in items:
                if row["input_tokens"] == "4096" and row["arm"] == "stock":
                    row["goodput"] = str(2 * float(row["goodput"]))

        with self.edit("pool-service-rounds.csv", mutate):
            with self.assertRaisesRegex(ValueError, "goodput"):
                results.transfer()

    def test_incomplete_remote_transfer(self):
        def mutate(items):
            for row in items:
                if row["arm"] == "agent" and row["switched"] == "1":
                    row["verified_pages"] = "122"

        with self.edit("waves56-rounds.csv", mutate):
            with self.assertRaisesRegex(ValueError, "page counts"):
                results.agent_kv()

    def test_partial_bundle_is_not_treated_as_summary(self):
        from benchmarks.ops import report

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text("{}")
            with patch.object(report, "OUTPUT", root), self.assertRaises(FileNotFoundError):
                report.build(root, check=True)
