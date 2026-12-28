"""Offline panel aggregation, error handling and CLI integration."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvretrace import audit_panel, recorded_panel, render_panel_html
from kvretrace.cli import main


def sample():
    # Clean and disturbed B split on the last token. The two F paths agree
    # with disturbed B. Changing the clean head changes the answer here.
    arm = {
        "status": "eligible",
        "old_kv_linf": 0,
        "new_kv_linf": 0.5,
        "first": {"BB": 16, "BF": 16, "FB": None, "FF": None},
        "pulse_change": None,
        "pulse_lengths": [16, 16],
        "BB_gaps": [[1, 1, 0], [0, 0.125, 0.25]],
        "FF_gaps": [[1, 1, 0], [1, 1, 0]],
    }
    return {
        "prompt": "custom",
        "identity": True,
        "clean_change": 16,
        "clean_lengths": [16, 16],
        "arms": {"4": arm, "8": deepcopy(arm)},
    }


class PanelTests(unittest.TestCase):
    def test_recorded(self):
        r = recorded_panel()
        self.assertEqual(
            (r["identity_checked"], r["clean_changed"], r["both_eligible_prompts"]), (128, 53, 106)
        )
        self.assertEqual([r["by_bits"][b]["n"] for b in ("4", "8")], [110, 123])
        self.assertEqual(
            r["matched"],
            dict(
                n=212,
                BB=105,
                BF=122,
                FB=109,
                FF=82,
                both=60,
                native_only=45,
                fp_only=22,
                neither=85,
            ),
        )
        b, f = r["observations"]["BB"], r["observations"]["FF"]
        self.assertEqual(b["ties_at_split"], dict(clean=38, pulse=49, neither=18))
        self.assertEqual((b["missed"], f["missed"]), (75, 57))
        self.assertEqual(b["same_step"], dict(steps=7572, events=105, alerts=437, hits=91))
        self.assertEqual(b["one_step_ahead"], dict(steps=7360, events=102, alerts=344, hits=5))
        self.assertEqual(f["one_step_ahead"]["hits"], 2)
        self.assertEqual(recorded_panel(window=32)["observations"]["BB"]["missed"], 28)
        self.assertEqual(sum(len(c[k + "_gaps"]) for c in r["cases"] for k in ("BB", "FF")), 15713)
        self.assertEqual(
            sum(
                c["first"]["BB"] is not None
                and c["first"]["FF"] is None
                and 0 in c["BB_gaps"][-1][:2]
                for c in r["cases"]
            ),
            45,
        )

    def test_eligibility(self):
        a = sample()
        b = sample()
        b.update(prompt="early")
        b["arms"]["4"] = {"status": "early_flip", "step": 14}
        c = {
            "prompt": "short",
            "arms": {k: {"status": "clean_eos_before_pulse"} for k in ("4", "8")},
        }
        r = audit_panel([a, b, c], window=1)
        self.assertEqual(
            (r["n_prompts"], r["identity_checked"], r["both_eligible_prompts"]), (3, 2, 1)
        )
        self.assertEqual(
            r["statuses"]["4"], dict(eligible=1, early_flip=1, clean_eos_before_pulse=1)
        )
        self.assertEqual(r["by_bits"]["8"]["BB"], 2)
        self.assertEqual(r["matched"]["native_only"], 2)
        self.assertEqual(r["observations"]["BB"]["missed"], 2)
        self.assertIn("No jointly eligible", render_panel_html(audit_panel([b, c])))

    def test_boundary_and_warning(self):
        a = sample()
        b = audit_panel([a], window=2)["observations"]["BB"]
        self.assertEqual(b["missed"], 0)
        self.assertEqual(b["same_step"]["hits"], 2)
        self.assertEqual(b["one_step_ahead"]["hits"], 0)
        self.assertEqual(audit_panel([a], margin=0)["observations"]["BB"]["same_step"]["hits"], 0)
        for arm in a["arms"].values():
            for head in ("BB", "FF"):
                arm[head + "_gaps"].pop(0)
        r = audit_panel([a], restore_after=15)
        self.assertEqual(
            r["observations"]["BB"]["one_step_ahead"], dict(steps=0, events=0, hits=0, alerts=0)
        )

    def test_inconsistent(self):
        for r in ([], [sample(), sample()], [None], [{"prompt": "one"}]):
            with self.assertRaises(ValueError):
                audit_panel(r)
        for opts in (dict(margin=float("inf")), dict(window=True), dict(restore_after=0)):
            with self.assertRaises(ValueError):
                audit_panel([sample()], **opts)
        for key, value in (
            ("identity", 1),
            ("clean_lengths", [16, 15]),
            ("clean_change", None),
            ("prompt", "bad\n"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_panel([{**sample(), key: value}])
        for key, value in (
            ("old_kv_linf", 1),
            ("new_kv_linf", False),
            ("status", "bad"),
            ("first", {"BB": 16}),
            ("BB_gaps", []),
            ("BB_gaps", [[0, 0, 0], [1, 1, 0]]),
            ("FF_gaps", [[1, 1, 1], [1, 1, float("nan")]]),
            ("pulse_lengths", [16, True]),
        ):
            a = sample()
            a["arms"]["4"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_panel([a])

    def test_cli_and_escaping(self):
        a = sample()
        a.update(prompt="</script><img src=x>", extra="private text")
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            dest = Path(tmp) / "out.html"
            data = Path(tmp) / "out.json"
            args = ["panel", "-", "--html", str(dest), "--json", str(data)]
            with patch("sys.stdin", io.StringIO(json.dumps(a))):
                self.assertEqual(main(args), 0)
            html = dest.read_text(encoding="utf-8")
            self.assertNotIn("<img src=x>", html)
            self.assertNotIn("private text", html)
            self.assertEqual(json.loads(data.read_bytes()), audit_panel([a]))
            self.assertEqual(main(args), 2)
            self.assertEqual(main(["panel", "--restore-after", "13"]), 2)
            self.assertEqual(main(["panel", "--margin", "nan"]), 2)
            self.assertEqual(main(["panel"]), 0)
            inp = Path(tmp) / "example.ndjson"
            inp.write_text("bad json", encoding="utf-8")
            self.assertEqual(main(["panel", str(inp)]), 2)
            a["arms"]["8"] = {"status": "early_flip", "step": 13}
            inp.write_text(json.dumps(a), encoding="utf-8")
            self.assertEqual(main(["panel", str(inp)]), 3)
            self.assertEqual(dest.read_text(encoding="utf-8"), html)
