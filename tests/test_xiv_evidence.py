"""Replay exported Xinference reports without the worker, server or model."""

import json
import runpy
import unittest
from collections import Counter
from pathlib import Path

from kvretrace import render_service_html

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/xinference_vllm"
compare_runs = runpy.run_path(str(EXPERIMENT / "compare_runs.py"))["compare_runs"]


def read(model, name):
    return json.loads((EXPERIMENT / "evidence" / model / f"{name}.json").read_bytes())


class EvidenceTests(unittest.TestCase):
    def test_controls_and_replay(self):
        for model in ("qwen3-0.6b", "qwen3-8b"):
            for i in (1, 2):
                with self.subTest(model=model, round=i):
                    control = read(model, f"control-{i}")
                    probe = read(model, f"probe-{i}")
                    self.assertTrue(compare_runs(control, probe)["passed"])
                    order = [1, 2, 4] if i == 1 else [1, 4, 2]
                    self.assertEqual(probe["plan"]["concurrency"], order)
                    for report in (control, probe):
                        self.assertEqual(report["total"]["requests"], 48)
                        self.assertIn("kvretrace-qwen3", render_service_html(report))

    def test_published_counts_from_individual_replies(self):
        for model, layers, steps, splits, limited, correct in (
            ("qwen3-0.6b", 28, 4400, {("bicycle", 2, 19): 4}, 44, 12),
            (
                "qwen3-8b",
                36,
                4148,
                {
                    ("water", 2, 42): 2,
                    ("water", 4, 42): 8,
                    ("zh-summary", 2, 26): 2,
                    ("zh-summary", 4, 11): 8,
                },
                26,
                24,
            ),
        ):
            with self.subTest(model=model):
                cases = [c for i in (1, 2) for c in read(model, f"probe-{i}")["cases"]]
                serial = [r for c in cases for r in (c["reference"], c["control"])]
                pairs = [
                    (c, w["concurrency"], r)
                    for c in cases
                    for w in c["waves"]
                    for r in w["outputs"]
                ]
                self.assertEqual(len(pairs), 72)
                sampled = sum(r["tokens"] for r in serial) + sum(r["tokens"] for _, _, r in pairs)
                self.assertEqual(sampled, steps)
                self.assertEqual(read(model, "audit")["observer"]["steps"], sampled)
                observed = Counter()
                capped = 0
                grades = []
                for case, width, reply in pairs:
                    native = reply["native"]
                    self.assertEqual(native["layers"], layers)
                    self.assertIsNotNone(native["first_kv"])
                    if reply["status"] == "changed":
                        observed[case["id"], width, reply["first_token"]] += 1
                        self.assertLess(native["first_kv"]["step"], reply["first_token"])
                    elif "length" in (reply["finish_reason"], case["reference"]["finish_reason"]):
                        capped += 1
                    if "expected" in case:
                        self.assertEqual(reply["correct"], case["reference"]["correct"])
                        grades.append(reply["text"].strip() == case["expected"])
                self.assertEqual(observed, splits)
                self.assertEqual(capped, limited)
                self.assertEqual((len(grades), sum(grades)), (24, correct))

    def test_water_pairs_in_same_wave(self):
        for i in (1, 2):
            case = next(c for c in read("qwen3-8b", f"probe-{i}")["cases"] if c["id"] == "water")
            wave = next(w for w in case["waves"] if w["concurrency"] == 2)
            events = []
            for reply in wave["outputs"]:
                kv = reply["native"]["first_kv"]
                self.assertEqual((kv["step"], kv["layer"]), (2, 1))
                events.append((kv["batches"], kv["parts"], reply["first_token"]))
            self.assertCountEqual(events, [([1, 43], ["V"], 42), ([1, 2], ["K"], None)])
