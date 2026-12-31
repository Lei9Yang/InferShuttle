"""Small negative tests for the experiment accounting. No GPU or server required."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from benchmarks.ops import archive, counters, metrics, receipt, report, rsag
from benchmarks.ops.serving import (
    FIELDS,
    check_deployment_blocks,
    check_pd_run,
    matched_blocks,
    pd_target,
    summarize_pairs,
)
from benchmarks.p1.stats import RAW
from infer import __main__ as command
from infer.operators.push import CUSTOM_TP, READY_KIB, dispatch


class Account(unittest.TestCase):
    def test_zero_control_kept(self):
        items = []
        for before, after in ((0, 1), (3, 5), (2, 1)):
            r = dict(
                arm="adaptive",
                control="fused",
                input_tokens=4096,
                rate=5,
                pairs=40,
                length_mismatch=0,
                hash_mismatch=1,
            )
            for field in FIELDS:
                r[field + "_pct"] = metrics.change(after, before)
                r[field + "_delta"] = after - before
            items.append(r)
        row = next(summarize_pairs(items, "pd"))
        self.assertIsNone(row["goodput_pct"])
        self.assertEqual(row["goodput_delta"], 1)
        self.assertEqual(row["goodput_wins"], 2)
        self.assertEqual(row["ttft_p95_ms_wins"], 1)
        self.assertEqual(row["hash_mismatch"], 3)
        self.assertEqual(row["pairs"], 120)

    def test_identical_response_subset_omits_block_across_all_arms(self):
        pairs = []
        for rnd in (11, 12):
            for n in (128, 1024):
                for arm, ref in (("tail", "stock"), ("fused", "stock"), ("tail", "fused")):
                    row = dict(
                        arm=arm,
                        control=ref,
                        round=rnd,
                        input_tokens=n,
                        rate=5,
                        pairs=40,
                        length_mismatch=0,
                        hash_mismatch=0,
                    )
                    if rnd == 12 and n == 1024 and arm == "tail":
                        row["hash_mismatch"] = 1
                    for f in FIELDS:
                        row[f + "_pct"] = row[f + "_delta"] = rnd
                    pairs.append(row)
        subset = list(matched_blocks(pairs))
        self.assertEqual(len(subset), 6)
        for r in subset:
            dropped = r["input_tokens"] == 1024
            self.assertEqual(r["excluded_rounds"], "12" if dropped else "")
            self.assertEqual(r["rounds"], 1 if dropped else 2)
            self.assertEqual(r["goodput_pct"], 11 if dropped else 11.5)
        self.assertEqual(len(pairs), 12)

    def test_two_phase_probe_has_disjoint_input_and_result_storage(self):
        for widths in (None, (32, 64, 128)):
            layouts = rsag.plans(widths)
            regions = []
            for batch, arms in layouts.items():
                size = batch * 2048
                self.assertEqual(arms["push-auto"], dispatch("push-auto", size))
                for name, plan in arms.items():
                    if name == "push-auto":
                        continue
                    self.assertEqual(plan.blocks * plan.threads * 16, size)
                    self.assertGreaterEqual(plan.offset, rsag.AllReduce.scratch)
                    end = plan.offset + size * 2
                    self.assertLessEqual(end, rsag.Probe.scratch)
                    self.assertTrue(all(hi <= plan.offset or lo >= end for lo, hi in regions))
                    regions.append((plan.offset, end))
            self.assertEqual(len(regions), 3 if widths else 12)
        for bad in ((128,), (32, 64, 65)):
            with self.assertRaises(ValueError):
                rsag.plans(bad)

    def test_experimental_rounding_uses_main_geometry(self):
        for kib in READY_KIB:
            prod = dispatch("push-auto", kib * 1024)
            alt = metrics.expected_plan("push-bf16", kib * 1024)
            self.assertEqual(alt, prod._replace(name="push_serial4"))
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            metrics.expected_plan("push-bf16", 1024)

    def test_threshold_comparison_preserves_workloads_and_local_references(self):
        def records(path):
            return [dict(pages=64, trial=0, position=0, mode="fused", chunk=0)]

        def values(raw, label):
            return [
                dict(
                    pages=64,
                    mode="fused",
                    chunk_pages=64,
                    total_median_ms=100 if "1024" in label else 90,
                    total_delta_pct=0,
                )
            ]

        with (
            patch.object(metrics, "kv_network", side_effect=values),
            patch.object(metrics, "records", side_effect=records),
        ):
            rows = metrics.pool_thresholds(Path("."))
        self.assertEqual([row["split_batch_size"] for row in rows], [1024, 224, 112])
        self.assertAlmostEqual(rows[1]["same_mode_vs_1024_pct"], -10)
        self.assertEqual(rows[1]["total_delta_pct"], 0)
        a = records(None)
        with (
            patch.object(metrics, "kv_network", side_effect=values),
            patch.object(metrics, "records", side_effect=[a, [dict(a[0], position=1)]]),
            self.assertRaisesRegex(ValueError, "order"),
        ):
            metrics.pool_thresholds(Path("."))

    def test_service_threshold_cannot_leak_between_groups(self):
        self.assertEqual(pd_target("pool", "stock"), ("stock", "fused"))
        self.assertEqual(pd_target("pool", "fused"), ("pool", "fused"))
        self.assertEqual(pd_target("pd", "fused"), ("replay", "fused"))
        for role in ("prefill", "decode"):
            default = dict(arm="fused", role=role)
            tuned = dict(default, ucx_split_batch_size=224)
            check_pd_run(default, "pool", "stock")
            check_pd_run(tuned, "pool", "fused")
            for cfg, name in (
                (default, "fused"),
                (tuned, "stock"),
                (dict(tuned, ucx_split_batch_size=112), "fused"),
            ):
                with self.assertRaisesRegex(ValueError, "threshold"):
                    check_pd_run(cfg, "pool", name)
            with self.assertRaisesRegex(ValueError, "threshold"):
                check_pd_run(tuned, "tail", "fused")
            with self.assertRaisesRegex(ValueError, "observation"):
                check_pd_run(dict(tuned, trace_reads=True), "pool", "fused")

    def test_ucx_diagnostics_use_bulk_and_require_decode_timing(self):
        for n in (1024, 224):
            name = "inspect" + str(n)
            self.assertEqual(pd_target("inspect", name), (name, "fused"))
            options = dict(role="decode", arm="fused", trace_reads=True, ucx_split_batch_size=n)
            check_pd_run(options, "inspect", name)
            check_pd_run(dict(options, role="prefill", trace_reads=False), "inspect", name)
            for overrides in [
                dict(role="prefill"),
                dict(trace_reads=False),
                dict(arm="tail"),
                dict(verify_kv=True),
                dict(ucx_split_batch_size=None),
            ]:
                with self.assertRaises(ValueError):
                    check_pd_run(dict(options, **overrides), "inspect", name)
        with self.assertRaises(ValueError):
            pd_target("inspect", "fused")

    def test_mixed_chat_excludes_the_long_generation_requests(self):
        from benchmarks.p1.load import workloads

        rows = [dict(prompt=p, limit=q) for p, q in workloads("mixed", 40, 11)]
        self.assertEqual(list(metrics.cohorts("mixed", rows, mixed=False)), [])
        self.assertEqual(list(metrics.cohorts("chat", rows, mixed=True)), [])
        groups = dict(metrics.cohorts("mixed", rows, mixed=True))
        self.assertEqual(len(groups["all"]), 40)
        self.assertEqual(len(groups["chat"]), 20)
        self.assertEqual(sum(x["prompt"] == 128 for x in rows), 25)
        self.assertEqual(groups["chat"], [x for x in rows if x["prompt"] == x["limit"] == 128])
        self.assertEqual(pd_target("mixed", "stock"), ("stock", "fused"))
        self.assertEqual(pd_target("mixed", "tail"), ("pool", "tail"))
        with self.assertRaisesRegex(ValueError, "count"):
            list(metrics.cohorts("mixed", rows[:-1], mixed=True))

    @unittest.skipUnless((RAW / "services/decode").is_dir(), "Needs P1 decode service traces")
    def test_offered_rate_order_and_calibration_are_checked(self):
        from benchmarks.p1.load import PROFILES
        from benchmarks.p1.stats import ROOT, records

        rows = records(ROOT / "raw/services/decode/sweep-fused-1/blocks.jsonl")
        check_deployment_blocks(rows, PROFILES, 1)
        for key in ("base", "rate", "overhead"):
            other = [dict(rows[0], **{key: rows[0][key] + 1}), *rows[1:]]
            with self.assertRaisesRegex(ValueError, "traffic"):
                check_deployment_blocks(other, PROFILES, 1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_deployment_blocks(
                [rows[0], dict(rows[1], epoch_ns=rows[0]["epoch_ns"]), *rows[2:]], PROFILES, 1
            )

    @unittest.skipUnless((RAW / "services/decode").is_dir(), "Needs P1 decode service traces")
    def test_existing_p1_mixed_streams_and_denominators(self):
        from benchmarks.p1.audit import check_request
        from benchmarks.p1.stats import ROOT, blocks, reduce_requests

        with (ROOT / "summary/boundary-runs.csv").open() as source:
            expected = {
                (x["run"], float(x["rate"])): x
                for x in csv.DictReader(source)
                if x["profile"] == "mixed" and x["arm"] in ("fused", "pipeline")
            }
        self.assertEqual(len(expected), 18)
        for run in sorted({key[0] for key in expected}):
            for header, records in blocks(ROOT / "raw/services/decode" / run):
                if header["profile"] != "mixed":
                    continue
                check_request(header, records)
                reference = expected.pop((run, header["rate"]))
                groups = dict(metrics.cohorts("mixed", records, mixed=True))
                results = {
                    name: reduce_requests(dict(header, count=len(subset)), subset)
                    for name, subset in groups.items()
                }
                for field in FIELDS:
                    self.assertAlmostEqual(results["all"][field], float(reference[field]))
                short = results["chat"]
                self.assertEqual(short["seconds"], results["all"]["seconds"])
                self.assertEqual(short["goodput"], short["slo"] / header["seconds"])
                self.assertLessEqual(short["slo"], results["all"]["slo"])
        self.assertFalse(expected)

    def test_distinct_traffic_rejected(self):
        ref = dict(seq=42, planned_us=105, output_tokens=8, response_hash="a", ok=True)
        bad = dict(ref, planned_us=123)
        for stage in ("pd", "confirm", "trace", "tail", "pool", "mixed", "verify"):
            with self.assertRaises(ValueError):
                metrics.paired([ref], [bad], stage)
        with self.assertRaises(ValueError):
            metrics.paired([ref], [dict(ref, seq=43)], "tp")
        self.assertEqual(
            metrics.paired([ref], [dict(ref, response_hash="b")], "tp"),
            dict(pairs=1, length_mismatch=0, hash_mismatch=1),
        )

    def test_receipts_ignore_unrelated_lines_and_reject_duplicates(self):
        record = '{\n  "pages": 4\n}\n'
        self.assertEqual(receipt.item("started\n" + record + "done", "pages"), {"pages": 4})
        with self.assertRaises(ValueError):
            receipt.item(record * 2, "pages")

    def test_no_unlisted_files_or_local_configuration(self):
        for field in (
            "/home/worker/example",
            "/Users/person/configs",
            "private key",
            "192.168.22.9",
        ):
            with self.assertRaises(ValueError):
                archive.validate("meta.json", ('{"example":"' + field + '"}').encode())
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "raw.zip"
            with zipfile.ZipFile(file, "x") as z:
                z.writestr("configs/local.toml", "example")
            with self.assertRaises(ValueError), archive.unpack(file):
                self.fail("unexpected archive extracted")

    def test_names_are_unique_between_studies(self):
        items = archive.expected()
        self.assertIn("graph-push-auto-11/requests.jsonl", items)
        self.assertIn("decode/replay-selective-7/evidence.json", items)
        self.assertIn("decode/trace-adaptive-8/evidence.json", items)
        self.assertIn("decode/stock-fused-11/blocks.jsonl", items)
        self.assertIn("prefill/pool-fused-14/config.json", items)
        self.assertIn("decode/pool-tail-14/samples.jsonl", items)
        self.assertNotIn("decode/stock-tail-14/config.json", items)
        self.assertIn("decode/verify-fused-2/evidence.json", items)
        self.assertIn("decode/peer-ucx112-r1/samples.jsonl", items)
        self.assertIn("serial-r5/tactics.jsonl", items)
        self.assertIn("graph-push-bf16-3/requests.jsonl", items)
        self.assertNotIn("pd-hosts.json", items)
        self.assertNotIn("graph-push-auto-1.log", items)

    def test_validated_application_ranges(self):
        data = dict(version="NCU", capture_sha256="0" * 64, series=[])
        for size in counters.READY_SIZES:
            for name in counters.READY_MODES:
                launch = dispatch(name, size)
                units = {k: ("byte" if k.startswith("pcie__") else "%") for k in counters.METRICS}
                values = dict.fromkeys(units, 1)
                values.update(launch__grid_size=launch.blocks, launch__block_size=launch.threads)
                data["series"].append(
                    dict(
                        index=len(data["series"]),
                        backend=name,
                        size=size,
                        gpu=0,
                        units=units,
                        values=values,
                    )
                )
        self.assertEqual(len(counters.summarize(data)), 15)
        data["series"][0]["values"]["launch__block_size"] += 1
        with self.assertRaisesRegex(ValueError, "launch"):
            counters.summarize(data)
        data["series"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            counters.summarize(data)

    def test_user_entry_point_requires_every_rank_and_mode(self):
        sizes = [n * 1024 for n in READY_KIB]
        row = {m + "_us": 1 for m in ("nccl", *CUSTOM_TP)}
        result = dict(
            all_ranks_verified=True,
            native_p2p_atomics=True,
            ranks=[0, 1, 2, 3],
            trials=9,
            skipped=[],
            custom_bf16_rounding_checked_bytes=[16, 4080, *sizes],
            results=[dict(bytes=n, **row) for n in sizes],
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            file = folder / "direct.json"
            file.write_text(json.dumps(result))
            self.assertEqual(len(report.direct(folder)), 9)
            for change in (
                dict(skipped=["push-auto"]),
                dict(ranks=[0, 1, 2]),
                dict(native_p2p_atomics=False),
            ):
                file.write_text(json.dumps(dict(result, **change)))
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    report.direct(folder)

    def test_real_transfer_requires_matching_geometry(self):
        receipt_data = dict(
            transfer="selective",
            model="Qwen/Qwen3-0.6B",
            chunks=17,
            pages=16,
            received_bytes=112 * report.MIB,
            uncompressed_bytes=112 * report.MIB,
            read_plans=[dict(pages=16, reads=4, width=4, window=2)],
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            file = folder / "pd-cli-selective.json"
            file.write_text(json.dumps(receipt_data))
            self.assertEqual(report.cli(folder, "selective")[0]["reads"], 4)
            receipt_data["read_plans"][0]["reads"] = 2
            file.write_text(json.dumps(receipt_data))
            with self.assertRaisesRegex(ValueError, "geometry"):
                report.cli(folder, "selective")

    def test_ucx_readback_requires_both_live_backends(self):
        config = dict(split_batch_size=224, num_threads=4)
        valid = dict(prefill=config, decode=config)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            record = folder / "pd-cli-current-fused.json"
            for observed in [
                None,
                dict(decode=config),
                dict(valid, prefill=dict(config, num_threads=1)),
                dict(valid, decode=dict(config, split_batch_size=1024)),
                valid,
            ]:
                record.write_text(
                    json.dumps(
                        dict(
                            transfer="fused",
                            model="Qwen/Qwen3-0.6B",
                            chunks=17,
                            pages=16,
                            received_bytes=112 * report.MIB,
                            uncompressed_bytes=112 * report.MIB,
                            read_plans=[dict(pages=16, reads=1, width=16, window=1)],
                            ucx_split_batch_size=224,
                            observed_ucx=observed,
                        )
                    )
                )
                if observed == valid:
                    (row,) = report.cli(folder, "fused", batch=224, readback=True)
                    self.assertEqual((row["p_threads"], row["d_threads"]), (4, 4))
                else:
                    with self.assertRaisesRegex(ValueError, "worker readback"):
                        report.cli(folder, "fused", batch=224, readback=True)

    def test_user_cli_keeps_report_offline(self):
        with (
            patch("sys.argv", ["di", "operators", "report"]),
            patch.object(command, "load") as config,
            patch.object(report, "build") as build,
        ):
            command.main()
            config.assert_not_called()
            build.assert_called_once_with(report.OUTPUT, check=True)
        for args in (
            ["allreduce"],
            ["kv"],
            ["report", "--gpus", "0"],
            ["report", "--trials", "7"],
        ):
            with (
                patch("sys.argv", ["di", "operators", *args]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                command.arguments()
        with patch("sys.argv", ["di", "operators", "--gpus", "0", "kv"]):
            self.assertEqual(command.arguments().trials, 7)

    def test_real_kv_order_and_multiplicity(self):
        def rec(h, d):
            return dict(direction=d, pages=2, bytes=14 * report.MIB, sha256=h * 64)

        p = [rec(k, "d2h") for k in "aab"]
        d = [rec(k, "h2d") for k in "baa"]
        totals = metrics.verified_transfers(p, d)
        self.assertEqual(totals, dict(matches=3, distinct=2, checked_bytes=42 * report.MIB))
        for bad in ("aaa", "aba0", "abb", "ab", "abc"):
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                metrics.verified_transfers(p, [rec(k, "h2d") for k in bad])
        with self.assertRaisesRegex(ValueError, "invalid real"):
            metrics.verified_transfers(p, p)
