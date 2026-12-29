"""Regression checks for the archived trace, CLI and standalone report."""

import io
import json
import re
import unittest
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvretrace import recorded_batch, render_batch_html
from kvretrace.cli import main


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with patch.multiple("sys", stdout=out, stderr=err):
        code = main(["batch", *map(str, argv)])
    return code, out.getvalue(), err.getvalue()


class BatchTests(unittest.TestCase):
    def test_recorded_panel(self):
        report = recorded_batch()
        self.assertEqual(report["reference_width"], 16)
        cases = report["cases"]
        self.assertEqual(len({c["id"] for c in cases}), 14)
        widths = [15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12]
        outcomes, first = Counter(), Counter()
        totals = Counter()
        for case in cases:
            self.assertEqual([r["width"] for r in case["runs"]], widths)
            for run in case["runs"]:
                summary = run["summary"]
                for k in ("first_forward", "first_kv", "first_score", "first_choice"):
                    totals[k] += summary[k] is not None
                first[(summary["first_forward"] or {}).get("step")] += 1
                if summary["first_choice"]:
                    outcomes[summary["reference_correct"], summary["observed_correct"]] += 1
                for s in run["steps"]:
                    hits = s["different_elements"]
                    keys = [k for k in hits if k.endswith((".K", ".V"))]
                    self.assertEqual(next((k for k in hits if k not in keys), None), s["first"])
                    self.assertEqual(next(iter(keys), None), s["first_kv"])
                    self.assertEqual(sum(hits[k] for k in keys), s["kv_elements"])
                last = run["steps"][-1]
                for field, key in (("reference", "ref"), ("observed", "test")):
                    best = min(last["scores"], key=lambda v, key=key: (-v[key], v["id"]))
                    self.assertEqual(best["id"], last[field])
        self.assertEqual(
            totals, dict(first_forward=132, first_kv=130, first_score=118, first_choice=57)
        )
        self.assertEqual(first, {1: 112, 2: 16, 3: 4, None: 22})
        self.assertEqual(outcomes, {(True, False): 27, (False, True): 9, (False, False): 21})

    def test_first_observation_does_not_imply_a_changed_answer(self):
        cases = recorded_batch(widths=[15])["cases"]
        add, second, maximum, lookup = [case["runs"][0] for case in cases[:4]]
        self.assertEqual([s["input"] for s in add["steps"]], ["\n", "Answer", ":"])
        self.assertEqual(
            add["summary"]["first_forward"],
            dict(step=3, layer=3, point="L3.input_norm", elements=20),
        )
        self.assertEqual(
            add["summary"]["first_kv"], dict(step=3, layer=3, point="L3.K", elements=131)
        )
        self.assertEqual(add["steps"][2]["different_elements"]["L3.V"], 190)
        self.assertEqual(add["summary"]["first_choice"], 3)
        for step in add["steps"][:2]:
            self.assertIsNone(step["observed"])
            self.assertIsNone(step["logit_elements"])
            self.assertEqual(step["scores"], [])
        self.assertEqual(second["summary"]["first_forward"]["point"], "L22.block")
        self.assertEqual(second["summary"]["first_forward"]["step"], 2)
        self.assertEqual(second["summary"]["first_kv"]["point"], "L23.K")
        self.assertIsNone(second["summary"]["first_choice"])
        self.assertEqual(second["summary"]["first_score"], 3)
        self.assertEqual(
            maximum["summary"]["first_forward"],
            dict(step=3, layer=None, point="final_norm", elements=42),
        )
        self.assertIsNone(maximum["summary"]["first_kv"])
        self.assertIsNone(maximum["summary"]["first_score"])
        self.assertIsNone(lookup["summary"]["first_forward"])

    def test_cli_exports_selection_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "one.json"
            dest = Path(tmp) / "one.html"
            args = ["--case", "addition-129", "--widths", "15,2", "--json", report, "--html", dest]
            status, text, err = cli(*args)
            self.assertEqual((status, err), (0, ""))
            self.assertIn("step 3 L3.input_norm (20)", text)
            self.assertIn("79 -> 89 (gold 79)", text)
            self.assertEqual(
                json.loads(report.read_bytes()), recorded_batch(case="addition-129", widths=[15, 2])
            )
            self.assertIn("28.625", dest.read_text(encoding="utf-8"))
            self.assertEqual(cli(*args)[0], 2)

    def test_input_errors(self):
        for args in [
            ("--widths", "0"),
            ("--widths", "16"),
            ("--widths", "3,3"),
            ("--widths", "x"),
            ("--case", "absent"),
            ("--model", "missing"),
            ("--prompt", "unused"),
            ("--steps", "2"),
        ]:
            with self.subTest(args=args):
                self.assertEqual(cli(*args)[0], 2)

    def test_escaped_data_and_script_integrity(self):
        report = recorded_batch(case="addition-129", widths=[15])
        attack = "</script><script>alert(9)</script>"
        report["cases"][0]["prompt"] = report["model"] = attack
        page = render_batch_html(report)
        self.assertNotIn(attack, page)
        self.assertNotIn(".innerHTML", page)
        script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
        digest = b64encode(sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", page)
        self.assertIn("default-src 'none'", page)
        data = re.search(r'id="data">(.*?)</script>', page, re.S)[1]
        self.assertEqual(json.loads(data), report)
