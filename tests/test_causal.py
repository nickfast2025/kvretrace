"""Packaged demo, CLI modes and privacy boundaries for intervention reports."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kvretrace import archive_causal, recorded_causal
from kvretrace.cli import main


class CausalTests(unittest.TestCase):
    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            rc = main(["causal", *map(str, args)])
        return rc, output.getvalue()

    def test_recording_observations_and_denominators(self):
        report = recorded_causal()
        self.assertFalse(report["answer_graded"])
        self.assertEqual(len({r["key"] for r in report["rows"]}), 32)
        self.assertEqual(
            report["summary"],
            dict(
                questions=32,
                cache_change=31,
                eligible=20,
                locked=5,
                confirmed=5,
                donor_token=5,
                donor_output=4,
                delayed_reverse=1,
                statuses=dict(eligible=20, same=11, prefill=1),
            ),
        )
        obs = report["observations"]
        self.assertEqual(obs["single_without_full"], ["reason-04", "reason-08"])
        self.assertEqual(obs["same_candidates"], 20)
        self.assertEqual(obs["tied"], {"one": 10, "four": 10})
        self.assertEqual(obs["delayed_verified"], 1)
        self.assertEqual(obs["full_changed"], 13)
        for row in report["rows"]:
            selected = recorded_causal(case=row["key"])
            self.assertEqual(selected["rows"], [row])
            self.assertEqual(selected["summary"]["questions"], 1)
            if row["status"] != "eligible":
                self.assertEqual(selected["observations"]["screened"], 0)

    def test_first_split_and_reverse_are_different_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            html, js = Path(tmp) / "a.html", Path(tmp) / "a.json"
            rc, out = self.cli("--case", "reason-08", "--html", html, "--json", js)
            self.assertEqual(rc, 0, out)
            self.assertIn("first change 52", out)
            d = json.loads(js.read_bytes())
            self.assertEqual(d["summary"]["delayed_reverse"], 1)
            (row,) = d["rows"]
            self.assertEqual(row["step"], 31)
            self.assertEqual(row["delay"]["lag"], 21)
            self.assertTrue(row["delay"]["same_step_logits"])
            self.assertEqual([row["labels"][str(t)] for t in row["delay"]["pair"]], [" and", " ("])
            self.assertEqual(row["position_token"], "<think>")
            self.assertEqual(row["words"], ["bce1", "bce2"])
            self.assertIn("reason-08", html.read_text(encoding="utf8"))
            self.assertEqual(self.cli("--html", html)[0], 2)
            self.assertEqual(self.cli("--case", "bad", "--json", Path(tmp) / "x.json")[0], 2)
            self.assertFalse((Path(tmp) / "x.json").exists())

    def test_invalid_combinations_stop_before_inference(self):
        with patch("kvretrace.cli.probe_causal") as run:
            for args in [
                ("--steps", "12"),
                ("--delay", "x.json"),
                ("--prompt", "x"),
                ("--model", "missing"),
                ("--case", "reason-08", "--model", "missing"),
            ]:
                self.assertEqual(self.cli(*args)[0], 2)
            run.assert_not_called()

    def test_private_inputs_are_opt_in(self):
        row = recorded_causal(case="reason-08")["rows"][0]
        with patch(
            "kvretrace.causal_archive.load_archive", return_value=([row], {"model": "Test"})
        ):
            masked = archive_causal("example.zip")["rows"][0]
            shown = archive_causal("example.zip", include_text=True)["rows"][0]
            for field in ("labels", "prompt", "position_token"):
                self.assertNotIn(field, masked)
                self.assertIn(field, shown)
        with patch(
            "kvretrace.causal_probe.probe_case",
            return_value=(
                dict(key="local", step=None, status="short"),
                dict(model="Qwen3", groups=111),
            ),
        ) as probe:
            rc, out = self.cli("--model", "test", "--prompt", "secret", "--steps", "8")
            self.assertEqual(rc, 3, out)
            self.assertNotIn("secret", out)
            self.assertEqual(probe.call_args.kwargs["steps"], 8)
            self.assertFalse(probe.call_args.kwargs["include_text"])
