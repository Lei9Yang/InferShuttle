import asyncio
import json
import unittest
from unittest.mock import patch

from benchmarks.agent_kv.parallel import DEFAULT_CASES, RETURNS, episode, schedule
from benchmarks.agent_kv.parallel_report import aggregate, check_batch
from benchmarks.agent_kv.report import quality
from benchmarks.agent_kv.workload import Task
from tests.test_agent_report import gpu_run


class Engine:
    tokenizer = None

    async def reset(self):
        self.seed = 7123

    async def generate(self, turn, ids, limit):
        await asyncio.sleep(0)
        task = Task.make(self.seed, chr(ids[0]))
        text = (
            task.answer
            if ids[-1] == 1
            else "<tool_call>" + json.dumps(task.call) + "</tool_call>"
        )
        return text, dict(
            ref=turn.request_id,
            ttft_ms=1e-8,
            elapsed_ms=2e-8,
            output=6,
            prompt=len(ids),
            cpu=0,
            gpu=0,
            computed=len(ids),
            text=text,
            prompt_hash=str((ids[0], len(ids))),
            output_hash=text,
        )


def prepare(task, tok, pages):
    return [ord(task.tag[-1])] * (pages * 64 + 32), str(pages)


def render(task, tok, *, padding, follow, result):
    return [ord(task.tag[-1])] * (int(padding) * 64 + 32) + [1] * 44


class Parallel(unittest.IsolatedAsyncioTestCase):
    async def test_overlap_and_signals(self):
        with patch.object(Task, "prepare", prepare), patch.object(Task, "render", render):
            for case in RETURNS:
                for mode in ("plain", "lease", "reserve"):
                    batch = await episode(Engine(), case, mode, 7123)
                    check_batch(batch, [], 0)
                    rows = batch["requests"]
                    self.assertEqual("".join(r["label"] for r in rows[-4:]), RETURNS[case])
                    self.assertTrue(all(r["answer_ok"] for r in rows[-4:]))
                    rows[1]["submitted_ms"] = rows[0]["done_ms"] + 1
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        check_batch(batch, [], 0)

    def test_balanced_orders_and_equal_inputs(self):
        cfg = dict(backend="native", seed=998, first=1, repeats=6, cases=DEFAULT_CASES)
        plans = list(schedule(cfg))
        for case in RETURNS:
            modes = [p[2] for p in plans if p[1] == case]
            self.assertEqual(len({tuple(modes[j : j + 3]) for j in range(0, len(modes), 3)}), 6)
        self.assertEqual(
            [p for p in plans if p[2] == "plain"], list(schedule(dict(cfg, backend="gpu")))
        )
        for rep in range(1, 7):
            self.assertEqual(len({p[-1] for p in plans if p[0] == rep}), 1)

    def test_detect_unpaired_batches(self):
        sample = dict(
            case="mixed",
            backend="int8",
            mode="lease",
            repeat=1,
            requests=[dict(phase="tool", wave=0, prompt_hash="a", output_hash="t")],
        )
        other = dict(sample, requests=[dict(sample["requests"][0], prompt_hash="b")])
        with self.assertRaisesRegex(ValueError, "different prompts"):
            aggregate([sample], [other])

    def test_distinct_failed_inputs(self):
        from benchmarks.agent_kv.audit import audit

        (r,) = audit(gpu_run())
        data = []
        for mode in ("plain", "lease", "reserve"):
            base = dict(r, backend="native", mode=mode)
            q = list(base["requests"])
            q[-1] = dict(q[-1], answer_ok=False, text="wrong")
            data.extend([base, dict(base, backend="int8", requests=q)])
        stats, failures = quality(data)
        self.assertEqual(len(failures), 3)
        compressed = next(row for row in stats if row["backend"] == "int8")
        self.assertEqual(compressed["inputs_with_any_failure"], 1)
        self.assertEqual(compressed["different_text_vs_native"], 3)
