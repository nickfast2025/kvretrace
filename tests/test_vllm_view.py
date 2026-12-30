"""Check the packed-token view with synthetic worker records and no server."""

import unittest
from unittest.mock import patch

from kvretrace import inspect_service, render_service_html


def _reply(loaded=False):
    ids = [7, 8, 10 if loaded else 9]
    steps = []
    for i in range(3):
        # One decode row precedes the eight prompt rows on the loaded worker.
        width = 8 if i == 0 else 1
        extra = int(loaded and i < 2)
        key = "c" if loaded and i == 1 else "a"
        steps.append(
            {
                "batch": width + extra,
                "row": width + extra - 1,
                "requests": 1 + extra,
                "request_row": extra,
                "position": 7 + i,
                "kv": [[key * 32, "b" * 32]],
            }
        )
    return {
        "text": "abd" if loaded else "abc",
        "token_ids": ids,
        "prompt_token_ids": list(range(8)),
        "finish_reason": "length",
        "cached_tokens": None,
        "vllm": {"ids": ids, "steps": steps, "dtype": "torch.bfloat16"},
    }


class VllmViewTests(unittest.TestCase):
    def report(self):
        replies = [_reply(), _reply(), _reply(True), _reply()]
        with patch("kvretrace.service.ServiceClient.generate", side_effect=replies):
            return inspect_service(
                "http://localhost:8000/v1",
                "test",
                [{"id": "<case>", "prompt": "private input"}],
                concurrency=(1, 2),
                token_ids=True,
                vllm_trace_dir=".",
            )

    def test_packed_indices_kv_and_output_have_distinct_meanings(self):
        html = render_service_html(self.report())
        example = html.split('<div class="example">', 1)[1].split("</div></div>", 1)[0]
        self.assertIn("vLLM", html)
        self.assertIn("8[7] → 9[8]", example)
        self.assertIn("1[0] → 2[1]", example)
        self.assertIn("第 2 步 · 第 1 层", example)
        self.assertIn("第 3 个词元", example)
        self.assertIn("输入位置</span> 8", html)
        self.assertIn("last prompt token", html)
        self.assertIn("不能证明", html)
        self.assertNotIn("Widths include padding", html)
        self.assertNotIn("private input", html)
        self.assertNotIn("a" * 32, html)
        self.assertIn("&lt;case&gt;", example)

    def test_missing_worker_data_is_not_an_aligned_path(self):
        report = self.report()
        case = report["cases"][0]
        for reply in [case["control"], *case["waves"][0]["outputs"]]:
            del reply["native"]
        html = render_service_html(report)
        self.assertIn("No matched worker traces", html)
        self.assertNotIn("No difference seen", html)
        report["vllm_trace"] = False
        self.assertNotIn("No matched worker traces", render_service_html(report))
