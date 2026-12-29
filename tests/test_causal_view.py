"""The offline intervention report treats all case names and token text as data."""

import json
import re
import unittest
from base64 import b64encode
from hashlib import sha256

from kvretrace.causal_view import render_causal_html


class CausalViewTests(unittest.TestCase):
    def test_no_script_breakout_and_pinned_script(self):
        attack = '</script><script>alert("hello")</script><img src="x">'
        report = {
            "model": attack,
            "source": "archive",
            "cap": 12,
            "rows": [
                {
                    "key": attack,
                    "status": "prefill",
                    "step": 1,
                    "pair": [9, 42],
                    "labels": {"9": attack, "42": "\n<token>"},
                    "prompt": "汉字 \u2028 <think>",
                }
            ],
        }
        page = render_causal_html(report)
        self.assertNotIn(attack, page)
        self.assertNotIn(".innerHTML", page)
        self.assertIn("default-src 'none'", page)
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(len(scripts), 1)
        digest = b64encode(sha256(scripts[0].encode()).digest()).decode("ascii")
        self.assertIn(f"script-src 'sha256-{digest}'", page)
        data = re.search(r'id="data">(.*?)</script>', page, re.S)[1]
        self.assertEqual(json.loads(data), report)

    def test_local_export_does_not_embed_a_recorded_example(self):
        report = {
            "model": "local",
            "source": "local",
            "cap": 5,
            "rows": [{"key": "test", "step": None, "status": "short"}],
        }
        page = render_causal_html(report)
        self.assertIn('lang="en"', page)
        self.assertIn('id="lang"', page)
        self.assertNotIn("reason-08", page)
        self.assertNotIn("Qwen3-8B", page)
        self.assertEqual(json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1]), report)
        with self.assertRaises(ValueError):
            render_causal_html(dict(report, cap=float("nan")))
