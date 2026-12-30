"""Selected-token logprobs are optional evidence, independent of output gates."""

import io
import json
import threading
import unittest
from unittest.mock import patch

from kvretrace import inspect_service, render_service_html
from kvretrace.cli import main
from kvretrace.service import _compare, _totals
from kvretrace.service_http import _parse


def reply(ids=(812345, 823456), scores=(-0.1234567, -0.2345678), text="private-reply"):
    return _parse(
        {
            "choices": [
                {
                    "text": text,
                    "token_ids": list(ids) if ids else None,
                    "logprobs": {"token_logprobs": list(scores) if scores else None},
                    "finish_reason": "stop",
                }
            ],
            "prompt_token_ids": [834567],
        },
        chat=False,
    )


class LogprobTests(unittest.TestCase):
    def test_shared_tokens_only(self):
        ref = reply()
        same = _compare(ref, reply())
        self.assertEqual(same["logprob_steps"], 2)
        self.assertIsNone(same["first_logprob"])
        self.assertEqual(same["max_logprob_delta"], 0)

        drift = _compare(ref, reply(scores=(-0.2, -0.9)))
        self.assertEqual(drift["first_logprob"], 1)
        self.assertAlmostEqual(drift["max_logprob_delta"], 0.9 - 0.2345678)

        # A different score for a different selected token is not evidence of earlier drift.
        split = _compare(ref, reply((812345, 3), (-0.1234567, -0.4), "other"))
        self.assertEqual(split["first_token"], 2)
        self.assertEqual(split["logprob_steps"], 1)
        self.assertIsNone(split["first_logprob"])
        self.assertEqual(split["max_logprob_delta"], 0)

        first = _compare(ref, reply((1, 823456), (-0.8, -0.2), "other"))
        self.assertEqual(first["logprob_steps"], 0)
        self.assertIsNone(first["first_logprob"])
        self.assertIsNone(first["max_logprob_delta"])

        stop = _compare(ref, reply((812345,), (-0.5,), "private"))
        self.assertEqual(stop["logprob_steps"], 1)
        self.assertEqual(stop["first_logprob"], 1)

    def test_missing_evidence_is_not_agreement(self):
        for partial in (reply(ids=None), reply(scores=None), reply(scores=(-0.1,))):
            for a, b in ((partial, reply()), (reply(), partial)):
                result = _compare(a, b)
                self.assertEqual(result["status"], "matched")
                self.assertIsNone(result["logprob_steps"])
                self.assertIsNone(result["first_logprob"])
                self.assertIsNone(result["max_logprob_delta"])
        self.assertIsNone(_compare(reply(), reply(), allow_ids=False)["logprob_steps"])

    def test_totals_exclude_invalid_pairs_and_separate_control_drift(self):
        ref = reply()
        drift = reply(scores=(-0.1234567, -0.5))
        split = reply((812345, 3), (-0.5, -0.4), "other")
        invalid = {**drift, "finish_reason": "length"}
        outputs = [
            {**_compare(ref, item), "finish_reason": item["finish_reason"], "correct": None}
            for item in (ref, drift, split, reply((1, 2)), reply(scores=None), invalid)
        ]
        outputs.append({"status": "error"})
        row = {
            "reference": {"finish_reason": "stop", "correct": None},
            "control": _compare(ref, drift),
            "waves": [{"concurrency": 7, "client_peak": 7, "outputs": outputs}],
        }
        unstable = {
            **row,
            "control": {**_compare(ref, split), "status": "unstable"},
            "waves": [],
        }
        totals = _totals([row, unstable])
        self.assertEqual(totals["comparisons"], 5)
        self.assertEqual(totals["changed"], 2)
        self.assertEqual(totals["logprob"]["measured"], 3)
        self.assertEqual(totals["logprob"]["changed"], 2)
        self.assertEqual(totals["logprob"]["changed_with_matching_output"], 1)
        self.assertEqual(totals["logprob"]["no_shared_tokens"], 1)
        self.assertEqual(totals["logprob"]["unavailable"], 1)
        self.assertEqual(totals["logprob"]["control_drift"], 1)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_report_separates_missing_equal_and_disjoint_scores(self, generate):
        generate.side_effect = [
            reply(),
            reply(scores=(-0.5, -0.6)),
            reply(),
            reply(scores=None),
            reply((1, 2)),
        ]
        report = inspect_service(
            "http://localhost:8000/v1",
            "test",
            [{"id": "p", "prompt": "q"}],
            concurrency=[3],
            token_ids=True,
            logprobs=True,
        )
        html = render_service_html(report)
        self.assertIn("无共同词元", html)
        self.assertIn("未测得", html)
        self.assertIn("共比对 2 步", html)
        self.assertIn("串行复测时已出现同词不同分", html)
        self.assertEqual(report["total"]["logprob"]["changed"], 0)
        del report["total"]["logprob"]
        for r in report["cases"][0]["waves"][0]["outputs"]:
            del r["logprob_steps"], r["max_logprob_delta"]
        self.assertNotIn("Of 0 measured pairs", render_service_html(report))

    @patch("kvretrace.service.ServiceClient.generate")
    def test_report_example_uses_one_reply(self, generate):
        generate.side_effect = [
            reply(),
            reply(),
            reply(scores=(-0.3, -0.6)),
            reply((812345, 31), (-0.5, -0.4), "other"),
        ]
        report = inspect_service(
            "http://localhost:8000/v1",
            "test",
            [{"id": "<x>", "prompt": "q"}],
            concurrency=[2],
            token_ids=True,
            logprobs=True,
        )
        html = render_service_html(report)
        self.assertIn("&lt;x&gt;", html)
        self.assertIn("第 1 步分数首次不同", html)
        self.assertIn("第 2 步词元 ID 首次不同", html)
        self.assertIn("其中 1 组返回输出仍然一致", html)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_score_only_drift_preserves_gate_and_privacy(self, generate):
        barrier = threading.Barrier(2)
        serial = threading.current_thread()

        def answer(_):
            if threading.current_thread() == serial:
                return reply()
            barrier.wait(timeout=4)
            return reply(scores=(-0.1234567, -0.3456789))

        generate.side_effect = answer
        endpoint = "http://127.0.0.1:8000/v1"
        prompt = "private-prompt"
        report = inspect_service(
            endpoint,
            "test",
            [{"id": "one", "prompt": prompt}],
            api="completions",
            concurrency=[2],
            token_ids=True,
            logprobs=True,
        )
        self.assertEqual(report["total"]["logprob"]["changed_with_matching_output"], 2)
        self.assertEqual(report["total"]["changed"], 0)
        args = ["inspect", "--endpoint", endpoint, "--model", "test", "--prompt", prompt]
        args += ["--api", "completions", "--concurrency", "2", "--token-ids", "--logprobs"]
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.multiple("sys", stdout=stdout, stderr=stderr):
            code = main([*args, "--fail-on", "divergence"])
        self.assertEqual(code, 0)
        exports = json.dumps(report) + render_service_html(report)
        exports += stdout.getvalue() + stderr.getvalue()
        for secret in (
            prompt,
            "private-reply",
            "812345",
            "823456",
            "834567",
            "-0.1234567",
            "-0.2345678",
            "-0.3456789",
        ):
            self.assertNotIn(secret, exports)
