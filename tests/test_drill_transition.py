"""Offline attribution checks and an opt-in local HTTP run with offline replay."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.drill.harness import ROOT
from benchmarks.drill.transition import POLICY, RATE, REQUESTS, SCHEMA, analyze


def samples():
    rows = []
    for seq in range(REQUESTS):
        planned = seq * 1000 / RATE
        via_a = planned < 800 or planned >= 2400
        rows.append(
            dict(
                seq=seq,
                planned_count=REQUESTS,
                planned_ms=planned,
                sent_ms=planned + 1,
                end_ms=planned + 110,
                rate=RATE,
                window="continuous",
                phase="transition",
                model="chat",
                profile="short",
                pool="all",
                source="simulation",
                hardware="cpu",
                config_id="drill-transition-v1",
                status=200,
                outcome="ok",
                ttft_ms=5,
                tpot_ms=50,
                prompt_tokens=4,
                completion_tokens=3,
                input_size=16,
                max_tokens=8,
                via_a=int(via_a),
                via_b=int(not via_a),
                cut=False,
            )
        )
    rows[20].update(cut=True, outcome="interrupted", tpot_ms=None, completion_tokens=None)
    return dict(
        schema=SCHEMA,
        source="simulation",
        rows=rows,
        policy=POLICY,
        cut_connections=1,
        events_ms=dict(fault=800, isolated=820, repair=1520, first_slot=2200, full=2400),
        attempts={k: sum(r["via_" + k] for r in rows) for k in ("a", "b")},
    )


class TransitionReport(unittest.TestCase):
    def test_crossing_stream_is_charged_once(self):
        data = samples()
        data["rows"].reverse()
        result = analyze(data)
        self.assertTrue(result["ok"] and result["no_replay"])
        stages = result["phases"]
        self.assertEqual(sum(w["offered"] for w in stages.values()), REQUESTS)
        self.assertEqual(stages["healthy"]["interrupted"], 0)
        self.assertEqual(stages["cut"]["interrupted"], 1)
        self.assertEqual(result["timing_ms"]["fault_to_isolation"], 20)
        self.assertEqual(result["timing_ms"]["repair_to_full"], 880)
        self.assertEqual(result["worst"]["attainment"]["phase"], "cut")
        self.assertEqual(result["total"]["attainment"], (REQUESTS - 1) / REQUESTS)

    def test_dropped_and_failed_stay_in_denominator(self):
        data = samples()
        for i, (outcome, status) in enumerate(
            (("timeout", None), ("rejected", 429), ("error", 502), ("dropped", None)), 25
        ):
            data["rows"][i].update(
                outcome=outcome, status=status, ttft_ms=None, tpot_ms=None, completion_tokens=None
            )
        data["rows"][28].update(sent_ms=None, via_b=0)
        data["attempts"]["b"] -= 1
        result = analyze(data)
        self.assertFalse(result["ok"])
        self.assertIn("client_overload", result["issues"])
        self.assertFalse(result["worst"])
        self.assertEqual(result["total"]["met"], REQUESTS - 5)
        for field in ("timed_out", "error", "rejected", "not_sent", "interrupted"):
            self.assertEqual(result["total"][field], 1)

    def test_replay_or_unattributed_post_prevents_success(self):
        data = samples()
        data["attempts"]["b"] += 1
        self.assertFalse(analyze(data)["no_replay"])
        data["rows"][20]["via_b"] = 1
        result = analyze(data)
        self.assertIn("possible_replay", result["issues"])
        self.assertFalse(result["ok"] or result["no_replay"])

    def test_invalid_runs_are_not_measured(self):
        for edit in (
            lambda x: x["rows"].pop(),
            lambda x: x["events_ms"].update(repair=0),
            lambda x: x.update(source="inference"),
            lambda x: x["rows"][20].update(cut=False),
        ):
            data = samples()
            edit(data)
            with self.assertRaises(ValueError):
                analyze(data)


@unittest.skipUnless(os.getenv("DI_LIVE") == "1", "set DI_LIVE=1 for local HTTP")
class TransitionLive(unittest.TestCase):
    def test_cli_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "run"
            replay = root / "replay"
            path = original / "samples.json"

            def run(folder, *args):
                proc = subprocess.run(
                    ["./di", "drill", "transition", "--out", folder, *args],
                    cwd=ROOT,
                    env={**os.environ, "DI_PYTHON": sys.executable},
                    capture_output=True,
                    timeout=30,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                return json.loads((folder / "report.json").read_text())

            measured = run(original)
            self.assertTrue(measured["no_replay"])
            self.assertEqual(measured["inference_gate"], "unknown")
            self.assertEqual(measured["affected"], measured["total"]["interrupted"])
            self.assertGreater(measured["affected"], 0)
            self.assertEqual(run(replay, "--replay", path), measured)
            self.assertFalse((replay / "samples.json").exists())
            for key in ("127.0.0.1", "request_id", "traceparent", "Ignore these words", "Bearer"):
                self.assertNotIn(key, path.read_text())
