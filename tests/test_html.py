"""Offline reports must be safe to open and explicit about missing data."""

import unittest
from html.parser import HTMLParser

from kvretrace import audit
from kvretrace.html import render_html


class Markup(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.tags = []
        self.feed(page)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def example(*delays, window=8, model="Model"):
    counts = dict.fromkeys(
        "n unstable eligible diverged missed lost gained scored back_tested back_restored".split(),
        0,
    )
    counts.update(
        n=len(delays),
        eligible=len(delays),
        diverged=sum(d is not None for d in delays),
        missed=sum(d is not None and d > window for d in delays),
    )
    cases = [
        {
            "model": model,
            "id": str(i),
            "delay": delay,
            "eligible": True,
            "control_ok": True,
            "tied": None,
            "outcome": "unscored",
            "back": None,
        }
        for i, delay in enumerate(delays)
    ]
    return {
        "version": 1,
        "window": window,
        "total": counts,
        "models": {model: counts},
        "cases": cases,
        "source": "fixture",
    }


class ReportTest(unittest.TestCase):
    def test_real_input_excludes_early_or_ended_pairs(self):
        base = [554433, 123, 234]
        rows = [
            {
                "id": str(i),
                "model": "tiny",
                "restore_after": 2,
                "base": base,
                "copy": base,
                "pulse": pulse,
            }
            for i, pulse in enumerate(([554433, 123], [554433, 999, 234], [554433, 123, 888]))
        ]
        page = render_html(audit(rows))
        self.assertIn("1 ended", page)
        self.assertIn("1 continued", page)
        self.assertNotIn("554433", page)
        self.assertEqual(page.count('class="caseid"'), 1)

    def test_missed_is_strictly_after_window_among_divergences(self):
        page = render_html(example(1, 8, 9, None))
        self.assertIn("1 of 3", page)
        self.assertIn("33.3%", page)
        self.assertIn("Unscored", page)
        self.assertIn("Not tested", page)
        self.assertIn("Check 9 tokens · 0.0% missed", page)
        self.assertLess(page.index("<td>+9"), page.index("<td>+8"))
        self.assertEqual(page.count('class="caseid"'), 3)
        self.assertEqual(page.count('class="bar active"'), 1)

    def test_scope_and_counterfactual(self):
        data = example(9, 10)
        data["total"].update(lost=1, gained=1, scored=2, back_tested=2, back_restored=1)
        data["cases"][0].update(outcome="loss", back=True, tied=False)
        data["cases"][1].update(outcome="gain", back=False, tied=True)
        for field in ("eligible", "control_ok"):
            data["cases"].append({**data["cases"][0], "id": "exclude", field: False})
        data["total"].update(n=4, unstable=1)
        page = render_html(data)
        self.assertIn("Right → wrong", page)
        self.assertIn("Wrong → right", page)
        self.assertIn("Excluded 1", page)
        self.assertNotIn("exclude", page)
        self.assertEqual(page.count('data-flags="late flip"'), 2)

    def test_source_and_identifier_are_text_only(self):
        text = '<img src=x onerror="alert(1)"></script>'
        data = example(5, model=text)
        data["cases"][0]["id"] = data["source"] = text
        page = render_html(data)
        self.assertIn("&lt;img", page)
        tags = Markup(page).tags
        self.assertFalse(any(t in {"img", "link", "iframe"} for t, _ in tags))
        self.assertEqual([attrs for t, attrs in tags if t == "script"], [{}])
        self.assertEqual(page.count("</script>"), 1)
        self.assertNotIn(text, page)

    def test_empty_and_no_divergence_differ(self):
        empty = render_html(example())
        self.assertIn("No eligible pairs", empty)
        same = render_html(example(None, None))
        self.assertIn("No divergence observed", same)
        for page in (empty, same):
            self.assertNotIn('id="filters"', page)
            self.assertNotIn("0.0%", page)

    def test_zero_window(self):
        page = render_html(example(1, 1, window=0))
        self.assertIn("2 of 2", page)
        self.assertIn("100.0%", page)
        self.assertEqual(page.count('class="bar active"'), 1)
