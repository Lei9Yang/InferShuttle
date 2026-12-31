import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.agent_kv.audit import archive, audit, restore
from benchmarks.agent_kv.headroom import check_profile
from benchmarks.agent_kv.report import aggregate, paired
from benchmarks.agent_kv.workload import Task
from benchmarks.pressure.serve import BLOCK_BYTES, MODEL


def gpu_run():
    task = Task.make(7123, "A")
    return {
        "config": dict(
            backend="gpu",
            cpu_bytes=0,
            model=MODEL,
            cases="hot",
            seed=7123,
            page_bytes=BLOCK_BYTES,
            repeats=1,
            first=1,
        ),
        "episodes": [
            dict(
                case="hot",
                mode="plain",
                repeat=1,
                seed=7123,
                render_ms=2.0,
                return_ttft_ms=32.0,
                resume_ms=201.0,
                episode_ms=500.0,
                wait_ms=50.0,
                requests=[
                    dict(
                        prompt=8096,
                        computed=8096,
                        gpu=0,
                        cpu=0,
                        output=25,
                        valid_call=True,
                        ttft_ms=100.0,
                        elapsed_ms=200.0,
                        label="A",
                        phase="open",
                        text="<tool_call>" + json.dumps(task.call) + "</tool_call>",
                        prompt_hash="first",
                        output_hash="call",
                    ),
                    dict(
                        prompt=8140,
                        computed=76,
                        gpu=8064,
                        cpu=0,
                        output=8,
                        answer_ok=True,
                        eligible=8064,
                        common=8092,
                        ttft_ms=30.0,
                        elapsed_ms=100.0,
                        label="A",
                        phase="resume",
                        text=task.answer,
                        expected=task.answer,
                        prompt_hash="second",
                        output_hash="answer",
                    ),
                ],
            )
        ],
        "events": [],
    }


class Report(unittest.TestCase):
    def test_archived_receipts_and_tampering(self):
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            trial = gpu_run()
            (base / "config.json").write_text(json.dumps(trial["config"]))
            (base / "episodes.jsonl").write_text(json.dumps(trial["episodes"][0]) + "\n")
            raw = base / "test.json.gz"
            rows = archive(base, raw)
            self.assertEqual(audit(restore(raw)), rows)
            self.assertEqual(aggregate(rows)["task_ok"], 1)
            self.assertEqual(aggregate(rows)["first_ms_p95"], 32.0)
            with self.assertRaises(FileExistsError):
                archive(base, raw)
            broken = restore(raw)
            broken["episodes"][0]["requests"][-1]["cpu"] = 64
            with self.assertRaisesRegex(ValueError, "prefill"):
                audit(broken)

    def test_impossible_lookup_or_order(self):
        run = gpu_run()
        run["episodes"][0]["requests"][-1].update(common=60, eligible=0)
        with self.assertRaisesRegex(ValueError, "non-prefix"):
            audit(run)
        run = gpu_run()
        run["episodes"][0]["repeat"] = 5
        with self.assertRaisesRegex(ValueError, "order"):
            audit(run)
        run = gpu_run()
        run["episodes"][0]["requests"][0]["text"] = "not a tool"
        with self.assertRaisesRegex(ValueError, "tool receipt"):
            audit(run)

    def test_compare_unchanged_generation_and_workload(self):
        a = audit(gpu_run())
        b = audit(gpu_run())
        self.assertEqual(paired(a, b)["changed_outputs"], 0)
        b[0]["requests"][1]["output_hash"] = "changed"
        self.assertEqual(paired(a, b)["changed_answers"], 1)
        b[0]["requests"][1]["prompt_hash"] = "reordered"
        with self.assertRaisesRegex(ValueError, "unmatched inputs"):
            paired(a, b)

    def test_capacity_comparison_requires_identical_non_capacity_options(self):
        original = {**gpu_run()["config"], "gpu_blocks": 136}
        run = dict(original, gpu_blocks=4096, repeats=24, cases="pressure")
        check_profile(run, original)
        for changed in (
            dict(gpu_blocks=544),
            dict(seed=73),
            dict(backend="native"),
            dict(repeats=20),
            dict(cases="wrong"),
            dict(cpu_bytes=1234),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check_profile({**run, **changed}, original)
