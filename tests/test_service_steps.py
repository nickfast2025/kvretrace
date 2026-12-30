"""The service timeline can be regenerated from exported comparisons alone."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kvretrace import inspect_service, render_service_html
from kvretrace.cli import main
from kvretrace.service_view import render_saved_inspection


def _report(reference, other, *, finish="stop", include_text=False, repeat=None):
    def reply(ids, text):
        return {
            "text": text,
            "token_ids": ids,
            "finish_reason": finish,
            "prompt_token_ids": [11],
            "cached_tokens": None,
        }

    ref = reply(reference, "wrong")
    answers = [ref, repeat or ref, reply(other, "<correct>"), ref]
    with patch("kvretrace.service.ServiceClient.generate", side_effect=answers):
        return inspect_service(
            "http://localhost:9997/v1",
            "<name>",
            [{"id": "<case>", "prompt": "private prompt", "expected": "<correct>"}],
            concurrency=(1, 2),
            max_tokens=256,
            token_ids=True,
            include_text=include_text,
        )


class StepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "report.json"

    def save(self, report):
        self.path.write_text(json.dumps(report), encoding="utf-8")

    def test_view_is_offline_recounts_and_refuses_to_overwrite(self):
        report = _report([1, 2, 3], [1, 5, 3])
        report["total"] = {"changed": 123456789}
        self.save(report)
        out = self.path.with_suffix(".html")
        args = ["view", str(self.path), "--html", str(out)]
        with (
            patch("socket.create_connection", side_effect=AssertionError),
            patch("sys.stderr", new=io.StringIO()),
            patch("sys.stdout", new=io.StringIO()),
        ):
            self.assertEqual(main(args), 0)
            html = out.read_text(encoding="utf-8")
            out.write_text("keep", encoding="utf-8")
            self.assertEqual(main(args), 2)
            self.assertEqual(out.read_text(encoding="utf-8"), "keep")
        self.assertNotIn("123456789", html)
        self.assertNotIn("private prompt", html)
        self.assertNotIn("<correct>", html)
        self.assertIn("&lt;case&gt;", html)
        self.assertIn("&lt;name&gt;", html)
        self.assertIn("KV unmeasured", html)
        self.assertIn('class="step-change first-split">2</span>', html)
        # Token 3 agrees again, but the prefixes still differ. Exact grading is independent.
        self.assertIn('class="step-change">3</span>', html)
        self.assertIn('class="step-tag step-match"><span class="en" lang="en">Match', html)

    def test_no_invented_steps_for_text_only_or_unstable_control(self):
        for report in (
            _report(None, None),
            _report(
                [1],
                [2],
                repeat={
                    "text": "different",
                    "token_ids": [7],
                    "prompt_token_ids": [11],
                    "finish_reason": "stop",
                    "cached_tokens": None,
                },
            ),
        ):
            self.save(report)
            self.assertNotIn('<div class="step-grid"', render_saved_inspection(self.path))

    def test_stop_boundary_is_labeled_without_a_phantom_token(self):
        html = render_service_html(_report([1, 2, 3], [1, 2], include_text=True))
        self.assertIn("Stop boundary 3", html)
        self.assertNotIn('class="step-change first-split"', html)
        self.assertIn("&lt;correct&gt;", html)
        self.assertNotIn("<correct>", html)

    def test_capped_late_split_and_first_token(self):
        for pos in (1, 180):
            test = [1] * 192
            test[pos - 1] = 2
            self.save(_report([1] * 192, test, finish="length"))
            html = render_saved_inspection(self.path)
            self.assertIn(f'class="step-change first-split">{pos}</span>', html)
            self.assertIn("Match in window", html)
            self.assertIn("Ungraded", html)
            self.assertEqual(
                html.count('<span class="step-change') + html.count('<span class="step-match'), 128
            )

    def test_corrupt_or_ambiguous_import_is_rejected(self):
        for key, value in (
            ("first_token", 3),
            ("first_token", 0),
            ("first_token", {"id": "<bad>"}),
            ("elapsed_ms", "<img>"),
            ("text", "private"),
            ("status", "matched"),
        ):
            report = _report([1], [2])
            row = next(r for r in report["cases"][0]["waves"][0]["outputs"] if r["first_token"])
            row[key] = value
            self.save(report)
            with self.subTest(key=key), self.assertRaises(ValueError):
                render_saved_inspection(self.path)
        self.save({"schema": "kvretrace.other"})
        with self.assertRaises(ValueError):
            render_saved_inspection(self.path)

    def test_real_worker_cases_and_imported_html_agree(self):
        root = Path(__file__).resolve().parents[1] / "experiments/xinference_vllm/evidence"
        for model, count in (("qwen3-8b", 10), ("qwen3-0.6b", 2)):
            for path in (root / model).glob("*-?.json"):
                html = render_saved_inspection(path)
                self.assertEqual(
                    html, render_service_html(json.loads(path.read_text(encoding="utf-8")))
                )
                probe = path.name.startswith("probe")
                self.assertEqual(html.count('class="step-row"'), 36 if probe else 0)
                self.assertEqual(html.count(' first-split">'), count if probe else 0)
                if model == "qwen3-8b" and probe:
                    self.assertIn('class="step-match first-kv">2</span>', html)
                    self.assertIn('class="step-change first-split">42</span>', html)
