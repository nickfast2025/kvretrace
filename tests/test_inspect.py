"""Service behavior, exact-position comparisons and privacy, without a GPU."""

import io
import json
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvretrace import inspect_service, render_service_html
from kvretrace.cli import main
from kvretrace.service import _compare
from kvretrace.service_http import ServiceError

ENDPOINT = "http://localhost:9997/v1"
CASES = [{"id": "one", "prompt": "secret-prompt", "expected": "79"}]


def response(text="79", ids=None, finish="stop", prompt=None, logprobs=None):
    return dict(
        text=text,
        token_ids=ids,
        prompt_token_ids=prompt,
        finish_reason=finish,
        cached_tokens=0,
        logprobs=logprobs,
    )


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with patch.multiple("sys", stdout=out, stderr=err):
        code = main(["inspect", "--model", "test", "--endpoint", ENDPOINT, *map(str, args)])
    return code, out.getvalue(), err.getvalue()


def stable_then_wave():
    # Neither client has finished when the other enters the HTTP call.
    gate = threading.Barrier(2)
    serial = threading.current_thread()

    def answer(_):
        if threading.current_thread() == serial:
            return response("79", [7, 9])
        gate.wait(timeout=4)
        return response("89", [8, 9])

    return answer


class CompareTests(unittest.TestCase):
    def test_positions_and_logprobs(self):
        a = response("老师好", [11, 12, 13], logprobs=[-0.3, -0.1, -0.9])
        b = response("老师早", [11, 12, 14], logprobs=[-0.3, -0.2, -0.7])
        compared = _compare(a, b)
        self.assertEqual(compared["first_token"], 3)
        self.assertEqual(compared["first_char"], 3)
        self.assertEqual(compared["first_logprob"], 2)
        b["logprobs"][1] = -0.1
        self.assertIsNone(_compare(a, b)["first_logprob"])
        self.assertIsNone(_compare(a, b, allow_ids=False)["first_token"])
        b["text"] = a["text"]
        self.assertEqual(_compare(a, b)["status"], "changed")
        self.assertIsNone(_compare(a, b)["first_char"])

    def test_text_only_and_unobserved_tail(self):
        x = response("水🌊")
        y = response("水🌊A", [299])
        self.assertEqual(_compare(x, y)["first_char"], 3)
        self.assertIsNone(_compare(x, y)["first_token"])
        self.assertEqual(_compare(response("水🌊", finish="length"), y)["reason"], "cut_short")
        self.assertEqual(_compare(response(" ", None), x)["status"], "inconclusive")
        self.assertEqual(
            _compare(response(finish="length"), response())["reason"], "finish_mismatch"
        )
        self.assertEqual(
            _compare(response(prompt=[1]), response(prompt=[2]))["reason"], "prompt_ids_differ"
        )
        self.assertEqual(_compare(response(finish="content_filter"), x)["status"], "inconclusive")

    @patch("kvretrace.service.ServiceClient.generate")
    def test_unstable_and_failed_controls(self, generate):
        generate.side_effect = [response(), response("89"), ServiceError("HTTP 400")]
        data = inspect_service(
            ENDPOINT,
            "test",
            CASES + [{"id": "two", "prompt": "test"}, {"id": "three", "prompt": "test"}],
        )
        self.assertEqual(len(data["cases"]), 2)
        self.assertEqual(data["total"]["requests"], 3)
        self.assertEqual(data["total"]["unstable"], 1)
        self.assertEqual(data["total"]["errors"], 1)
        self.assertFalse(any(row["waves"] for row in data["cases"]))
        self.assertIn("HTTP 400", render_service_html(data))

    @patch("kvretrace.service.ServiceClient.generate")
    def test_partial_and_unsupported_evidence(self, generate):
        generate.side_effect = [
            response(ids=[1]),
            response(),
            response("89", [2]),
            ServiceError("failed"),
        ]
        data = inspect_service(ENDPOINT, "test", CASES, concurrency=[2])
        self.assertEqual(data["total"]["changed"], 1)
        self.assertEqual(data["total"]["errors"], 1)
        self.assertEqual(data["total"]["token_pairs"], 0)
        self.assertEqual(data["total"]["comparisons"], 1)
        self.assertEqual(data["total"]["lost"], 1)
        self.assertIn("failed", render_service_html(data))

    @patch("kvretrace.service.ServiceClient.generate")
    def test_failed_waves_are_not_counted_as_unchanged_prompts(self, generate):
        generate.side_effect = [response()] * 2 + [ServiceError("HTTP 503")] * 2
        data = inspect_service(ENDPOINT, "test", CASES, concurrency=[2])
        self.assertEqual(data["total"]["stable"], 1)
        self.assertEqual(data["total"]["compared_cases"], 0)
        self.assertEqual(data["total"]["comparisons"], 0)
        self.assertEqual(data["total"]["errors"], 2)
        self.assertIn("0 / 0", render_service_html(data))

    @patch("kvretrace.service.ServiceClient.generate")
    def test_window_and_exact_match_are_not_semantic_grades(self, generate):
        generate.side_effect = [response("39 + 40 = **79**.")] * 4 + [
            response("seen prefix", finish="length")
        ] * 4
        data = inspect_service(
            ENDPOINT,
            "test",
            CASES + [{"id": "two", "prompt": "x"}],
            concurrency=[2],
            include_text=True,
        )
        self.assertEqual(data["total"]["compared_cases"], 2)
        self.assertEqual(data["total"]["capped_pairs"], 2)
        self.assertEqual(data["total"]["graded"], 2)
        self.assertEqual(data["cases"][0]["expected"], "79")
        self.assertFalse(data["cases"][0]["reference"]["correct"])
        html = render_service_html(data)
        self.assertIn("窗口内一致", html)
        self.assertIn("2 / 4", html)
        self.assertIn("不匹配", html)
        self.assertNotIn("答错", html)
        del data["total"]["capped_pairs"], data["total"]["compared_cases"]
        self.assertEqual(render_service_html(data), html)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_report_opt_in_and_safe_html(self, generate):
        generate.side_effect = [response("sensitive")] * 2 + [
            response("<script>trigger()</script>")
        ] * 2
        data = inspect_service(ENDPOINT, "test", CASES, concurrency=[2], api_key="secret-key")
        both = json.dumps(data) + render_service_html(data)
        self.assertNotIn("expected", data["cases"][0])
        for private in ["secret-prompt", "secret-key", "trigger()", "sensitive", ENDPOINT]:
            self.assertNotIn(private, both)
        generate.side_effect = [response("sensitive")] * 2 + [
            response("<script>trigger()</script>")
        ] * 2
        html = render_service_html(
            inspect_service(ENDPOINT, "test", CASES, concurrency=[2], include_text=True)
        )
        self.assertIn("secret-prompt", html)
        self.assertIn("<mark>s</mark>ensitive", html)
        self.assertIn("trigger()", html)
        self.assertNotIn("<script>", html)
        self.assertIn("default-src 'none'", html)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_dry_run_before_network(self, generate):
        code, out, _ = cli("--dry-run", "--prompt", "secret", "--concurrency", "1,2,4,8,16")
        self.assertEqual(code, 0)
        self.assertIn("32 requests", out)
        self.assertNotIn("secret", out)
        for levels in ("1", "-5", "1,2,2", "x", "1,65"):
            self.assertEqual(cli("--prompt", "x", "--concurrency", levels)[0], 2)
        with self.assertRaises(ValueError):
            inspect_service(ENDPOINT, "test", CASES * 2)
        with self.assertRaises(ValueError):
            inspect_service(ENDPOINT, "test", CASES + [{"prompt": "bad"}])
        self.assertFalse(generate.called)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_cli_exports_on_loss_and_refuses_overwrite(self, generate):
        generate.side_effect = stable_then_wave()
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"KVR_TEST": "private-key"}):
            folder = Path(tmp)
            inp, html, raw = folder / "input.ndjson", folder / "report.html", folder / "report.json"
            inp.write_text(json.dumps(CASES[0]) + "\n", encoding="utf-8")
            args = (
                "--prompts",
                inp,
                "--concurrency",
                "2",
                "--html",
                html,
                "--json",
                raw,
                "--fail-on",
                "loss",
                "--api-key-env",
                "KVR_TEST",
            )
            code, out, _ = cli(*args)
            self.assertEqual(code, 1)
            self.assertIn("first token 1", out)
            data = json.loads(raw.read_bytes())
            self.assertEqual(data["total"]["changed_cases"], 1)
            self.assertEqual(data["total"]["lost"], 2)
            self.assertEqual(data["total"]["requests"], 4)
            self.assertNotIn("private-key", html.read_text(encoding="utf-8"))
            self.assertEqual(cli(*args)[0], 2)
            self.assertEqual(generate.call_count, 4)

    @patch("kvretrace.service.ServiceClient.generate")
    def test_cli_gates(self, generate):
        generate.side_effect = stable_then_wave()
        args = ["--prompt", "x", "--concurrency", "2", "--fail-on"]
        self.assertEqual(cli(*args, "divergence")[0], 1)
        self.assertEqual(cli(*args, "loss")[0], 3)
        generate.side_effect = [response(), response("89")]
        self.assertEqual(cli(*args, "divergence")[0], 3)
