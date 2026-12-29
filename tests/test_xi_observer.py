"""Paired-wave and fixed-shape checks, with no endpoint or GPU required."""

import unittest
from collections import Counter

from experiments.xinference_native.p0.analyze import (
    analyze,
    analyze_fixed,
    compare,
    trace_comparison,
    validate_wave,
)
from experiments.xinference_native.p0.run import CASES, ORDER, digest, plan


def wave(block, case, tag):
    width, cap, prompt = CASES[case]
    ms = {"stock": 80, "A": 90, "B": 110, "L": 100, "F": 130}[tag]
    replies = []
    for slot in range(width):
        r = dict(
            start_ms=0,
            end_ms=ms,
            text=digest("reply"),
            tokens=cap,
            finish="length",
            prompt_tokens=20,
        )
        if tag in ("F", "L"):
            r.update(shapes=[[1, width, slot]], ids_hash=digest("ids"), prompt_hash=digest(prompt))
        replies.append(r)
    return dict(case=case, block=block, tag=tag, ms=ms, replies=replies, skew_ms=0)


def fixed_rows():
    rows = []
    for i in range(2):
        for case in ("solo", "four", "burst") if i == 0 else ("burst", "four", "solo"):
            for t in ("stock", "A", "L", "F") if i == 0 else ("F", "L", "A", "stock"):
                w = wave(i + 1, case, t)
                w["width"] = len(w["replies"])
                for r in w["replies"]:
                    r.update(
                        ids_hash=digest("ids"),
                        prompt_hash=digest(CASES[case][2]),
                        kv_hash=digest("kv"),
                    )
                w["matches_first_stock"] = dict(ids_hash=True, tokens=True, text=True, kv_hash=True)
                rows.append(w)
    return rows


class ObserverTest(unittest.TestCase):
    def test_balanced_positions_and_predecessors(self):
        for position in zip(*ORDER, strict=True):
            self.assertEqual(set(position), set("ABLF"))
        transitions = Counter(s[i : i + 2] for s in ORDER for i in range(3))
        self.assertEqual(len(transitions), 12)
        self.assertEqual(set(transitions.values()), {1})

    def test_timing_normalized_within_block(self):
        main = [wave(*p) for p in plan(False, 4)]
        stock = [wave(*p) for p in plan(True, 2)]
        result = analyze(main, stock, stock)
        self.assertEqual(result["main_requests"], 400)
        for case in result["cases"].values():
            self.assertAlmostEqual(case["paired_pct"]["full"]["median"], 30)
            self.assertEqual(case["paired_pct"]["aa_abs"]["median"], 20)
            self.assertEqual(case["shape_matches"], 4)
        with self.assertRaisesRegex(ValueError, "wave order"):
            analyze(main[1:] + main[:1], stock, stock)
        main[2]["replies"][0]["prompt_hash"] = digest("altered")
        with self.assertRaisesRegex(ValueError, "prompt drift"):
            analyze(main, stock, stock)

    def test_reordering_does_not_change_bag_but_multiplicity_does(self):
        light = wave(1, "four", "L")
        full = wave(1, "four", "F")
        for w in (light, full):
            w["replies"][0]["text"] = digest("another")
        full["replies"].reverse()
        self.assertEqual(compare(light, full), 0)
        self.assertIs(trace_comparison(light, full), True)
        full["replies"][0]["text"] = digest("another")
        self.assertEqual(compare(light, full), 1)
        full["replies"][0]["ids_hash"] = digest("alternative")
        self.assertIs(trace_comparison(light, full), False)
        full["replies"][0]["shapes"] = [[1, 1, 0], [18, 4, 3]]
        self.assertIsNone(trace_comparison(light, full))

    def test_invalid_or_absent_evidence(self):
        w = wave(1, "four", "L")
        w["replies"][0]["shapes"].append([1, 3, 1])
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_wave(w)
        w = wave(1, "solo", "B")
        w["replies"][0]["ids_hash"] = digest("false precision")
        with self.assertRaisesRegex(ValueError, "evidence"):
            validate_wave(w)

    def test_fixed_excludes_self_and_rechecks_summary(self):
        main = [wave(*p) for p in plan(False, 4)]
        rows = fixed_rows()
        rows[7]["replies"][1]["kv_hash"] = digest("different")
        with self.assertRaisesRegex(ValueError, "fixed summary"):
            analyze_fixed(rows, main)
        rows[7]["matches_first_stock"]["kv_hash"] = False
        result = analyze_fixed(rows, main)
        self.assertEqual(result["burst"]["rows"], 112)
        self.assertEqual(result["four"]["comparisons"], 7)
        self.assertEqual(result["four"]["mismatches"]["kv_hash"], 1)
        self.assertEqual(result["four"]["aligned_http_waves"], 8)
