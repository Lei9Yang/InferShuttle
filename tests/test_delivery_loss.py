"""Offline safeguards for the externally induced, disposable-node experiment."""

import unittest

from deploy.e2e.node_loss import ROUTES, check_tail, placement, summarize


def report():
    rows = []
    attempts = {"control": 1, "worker": 1}
    for name, (count, interval, offset) in ROUTES.items():
        for i in range(count):
            key = f"{name}-{i}"
            started = i * interval + offset
            if name == "service" and i in (1, 3):
                rows.append([started, started + 1, key, None, "timeout_connect"])
                continue
            rows.append([started, started + 0.01, key, "survivor", "ok"])
            attempts[key] = 1
    return {
        "rows": rows,
        "attempts": {"a": {"held": 1}, "b": attempts},
        "held": "timeout_body",
        "held_end": 25,
        "released": 4,
        "unreachable": 1.5,
    }


class NodeLoss(unittest.TestCase):
    def test_service_loss_is_not_a_lost_backend_completion(self):
        result = summarize(report(), True)
        service = result["service"]
        self.assertEqual(service["outcomes"], {"ok": 158, "timeout_connect": 2})
        self.assertEqual(service["executed"], 158)
        self.assertEqual(service["failed_but_executed"], 0)
        self.assertEqual(service["last_failed_send_s"], 1.5)
        self.assertEqual(service["last_failure_observed_s"], 2.5)
        self.assertEqual(service["final_success_run"], 156)
        self.assertEqual(service["slowest_success_ms"], 10)
        self.assertEqual(service["errors_per_10s"], [2, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(result["direct"]["served_by"], {"survivor": 40})
        self.assertEqual(result["proxy"]["outcomes"], {"ok": 160})

    def test_count_failed_request_even_when_backend_ran(self):
        sample = report()
        sample["attempts"]["b"]["service-1"] = 1
        sample["rows"][1][-1] = "timeout_body"
        s = summarize(sample, True)["service"]
        self.assertEqual(s["executed"], 159)
        self.assertEqual(s["failed_but_executed"], 1)
        self.assertEqual(s["outcomes"]["ok"], 158)

    def test_late_failure_or_remote_receipt_cannot_pass_with_a_long_tail(self):
        rows = report()["rows"]
        check_tail(rows, 45, "service")
        with self.assertRaises(RuntimeError):
            check_tail(rows, 73, "service")
        rows[100][-1] = "timeout_connect"
        with self.assertRaises(RuntimeError):
            check_tail(rows, 45, "service")
        rows[100][-2:] = ["worker", "ok"]
        with self.assertRaises(RuntimeError):
            check_tail(rows, 45, "service")

    def test_replay_missing_receipt_or_bad_interruption_is_never_a_pass(self):
        for mutation in (
            lambda d: d.update(held="ok"),
            lambda d: d.update(held="timeout_connect"),
            lambda d: d.update(held_end=-1),
            lambda d: d.update(released=None),
            lambda d: d["rows"].pop(0),
            lambda d: d["rows"][0].__setitem__(0, 3),
            lambda d: d["rows"][0].__setitem__(3, "different"),
            lambda d: d["attempts"]["b"].pop("proxy-0"),
            lambda d: d["attempts"]["b"].update(held=1),
            lambda d: d["attempts"]["b"].update({"service-0": 2}),
            lambda d: d["attempts"]["a"].update(held=2),
        ):
            with self.subTest(line=mutation.__code__.co_firstlineno):
                sample = report()
                mutation(sample)
                with self.assertRaises(RuntimeError):
                    summarize(sample, True)

    def test_worker_must_be_distinct_ready_and_not_the_control_plane(self):
        def node(name, **labels):
            return {
                "metadata": {
                    "name": name,
                    "labels": {"kubernetes.io/hostname": name, **labels},
                },
                "status": {"conditions": [{"type": "Ready", "status": "True"}]},
            }

        core = node("core", **{"node-role.kubernetes.io/control-plane": ""})
        data = node("worker")
        self.assertEqual(placement([core, data], "worker"), ("core", "core"))
        for nodes, target in (
            ([core, data], "core"),
            ([core, data], "absent"),
            ([core, data, node("extra")], "worker"),
            ([core, node("worker", **{"kubernetes.io/hostname": "core"})], "worker"),
        ):
            with self.assertRaises(RuntimeError):
                placement(nodes, target)
        data["status"]["conditions"][0]["status"] = "Unknown"
        with self.assertRaises(RuntimeError):
            placement([core, data], "worker")
