"""Check public CLI behavior without optional model dependencies."""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvretrace.cli import main

BASE = [53172, 2, 3, 4]
ROW = {
    "model": "tiny",
    "id": "q1",
    "restore_after": 2,
    "base": BASE,
    "copy": BASE,
    "pulse": [53172, 2, 3, 5],
}
LOSS = {**ROW, "base_ok": True, "pulse_ok": False}


def invoke(*args, stdin=""):
    out, err = io.StringIO(), io.StringIO()
    with patch.multiple("sys", stdin=io.StringIO(stdin), stdout=out, stderr=err):
        code = main([str(arg) for arg in args])
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_stdin_gates(self):
        for row, mode, window, expected in [
            (LOSS, "divergence", 2, 1),
            (LOSS, "missed", 1, 1),
            (LOSS, "missed", 2, 0),
            (LOSS, "loss", 2, 1),
            ({**LOSS, "pulse_ok": True}, "loss", 1, 0),
            (ROW, "loss", 1, 3),
            ({**ROW, "copy": [1]}, "divergence", 1, 3),
            ({**ROW, "pulse": [53172]}, "missed", 1, 3),
        ]:
            with self.subTest(row=row, mode=mode, window=window):
                code, _, err = invoke(
                    "audit", "-", "--fail-on", mode, "--window", window, stdin=json.dumps(row)
                )
                self.assertEqual(code, expected)
                if expected == 3:
                    self.assertIn("inconclusive", err.lower())

    def test_invalid_input(self):
        for argv, data in [
            (["audit", "-"], "\n{"),
            (["audit", "-"], "{}"),
            (["demo", "--window", "-1"], ""),
        ]:
            with self.subTest(args=argv, data=data):
                code, _, err = invoke(*argv, stdin=data)
                self.assertEqual(code, 2)
                self.assertTrue(err)

    def test_file_reports_written_even_on_regression(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rows, report, html = folder / "input.jsonl", folder / "a.json", folder / "b.html"
            rows.write_text(json.dumps(LOSS) + "\n", encoding="utf-8-sig")
            code, out, _ = invoke(
                "audit", rows, "--json", report, "--html", html, "--fail-on", "loss"
            )
            self.assertEqual(code, 1)
            data = report.read_text(encoding="utf-8")
            doc = html.read_text(encoding="utf-8")
            self.assertEqual(json.loads(data)["total"]["lost"], 1)
            self.assertIn("KV Retrace", doc)
            self.assertNotIn("53172", out + data + doc)

    def test_no_clobber_or_partial_output_on_path_conflict(self):
        with TemporaryDirectory() as temp:
            old, new = Path(temp) / "old", Path(temp) / "new"
            old.write_bytes(b"untouched")
            for target in (old, new):
                self.assertEqual(invoke("demo", "--html", new, "--json", target)[0], 2)
                self.assertFalse(new.exists())
                self.assertEqual(old.read_bytes(), b"untouched")

    @patch("kvretrace.cli.run_probe", return_value=ROW)
    def test_mock_probe_trace_opt_in(self, probe):
        with TemporaryDirectory() as temp:
            trace = Path(temp) / "raw.jsonl"
            args = ["probe", "checkpoint", "--prompt", "secret", "--start", 1, "--duration", 1]
            code, out, _ = invoke(*args, "--save-trace", trace)
            self.assertEqual(code, 0)
            self.assertNotIn("secret", out)
            self.assertEqual(json.loads(trace.read_text(encoding="utf-8")), ROW)
            self.assertEqual(invoke(*args, "--save-trace", trace)[0], 2)
            probe.assert_called_once()
