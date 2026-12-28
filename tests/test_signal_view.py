"""The single-trace panel compares only observed post-restore logit gaps."""

import unittest
from xml.etree import ElementTree

from kvretrace.signal_view import signal_panel


def panel(gaps, *, boundary=40, changed=False, tied=False):
    return signal_panel(
        {
            "model": "test",
            "id": "private",
            "restore_after": boundary,
            "signal": [
                {
                    "step": 40 + i,
                    "linf": value,
                    "margin": 0 if tied else 0.125,
                    "flip": changed and i == len(gaps) - 1,
                }
                for i, value in enumerate(gaps)
            ],
        }
    )


class SignalViewTests(unittest.TestCase):
    def test_peak_excludes_perturbation_and_includes_flip(self):
        out = panel([5, 0.25, 0.1, 0.625], changed=True)
        svg = ElementTree.fromstring(out[out.index("<svg ") : out.rindex("</svg>") + 6])
        self.assertEqual(svg.get("role"), "img")
        self.assertIn("Restored after 40", out)
        self.assertIn("2.5×", out)
        self.assertIn("First different token at step 43", out)
        self.assertIn("Clean margin 0.125", out)
        self.assertNotIn("private", out)
        self.assertNotIn("<script", out)

    def test_zero_initial_gap_has_no_ratio(self):
        out = panel([2, 0, 0.1], changed=True, tied=True)
        self.assertNotIn("Peak / first", out)
        self.assertIn("Peak after restore", out)
        self.assertIn("Clean top two tied", out)
        self.assertIn("Tie without change", out)

    def test_flat_and_missing(self):
        self.assertEqual(signal_panel({}), "")
        self.assertEqual(signal_panel({"signal": []}), "")
        out = panel([0] * 80)
        self.assertIn("None observed", out)
        self.assertNotIn("Peak / first", out)
        self.assertNotIn("nan", out)
        self.assertNotIn("inf%", out)

    def test_early_flip_or_single_sample(self):
        early = panel([0.1], changed=True)
        self.assertIn("Unobserved", early)
        self.assertNotIn("Restored after", early)
        self.assertNotIn("Peak after restore", early)
        late = panel([0.1], boundary=39)
        self.assertIn("Step 40", late)
        self.assertNotIn("Peak / first", late)

    def test_decreasing_error(self):
        out = panel([0.1, 1, 0.5, 0.25])
        self.assertIn("1×", out)
        self.assertNotIn("amplified", out)
        self.assertIn("Through step 43", out)
