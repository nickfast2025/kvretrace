"""Compare synthetic inspection reports without starting clients or engines."""

import io
import json
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/xinference_vllm/compare_runs.py"
MODULE = runpy.run_path(str(SCRIPT))
compare_runs = MODULE["compare_runs"]


def report(probe):
    def reply(text="private-answer", pair=True):
        engine = dict(replica=0, name="vLLM", input_tokens=10, output_tokens=3)
        if probe:
            engine["optional"] = "private-credential"
        data = dict(
            text=text,
            chars=len(text),
            finish_reason="stop",
            tokens=3 if probe else None,
            xi_engine=engine,
        )
        if pair:
            data.update(
                status="matched" if text == "private-answer" else "changed",
                scope="token_ids" if probe else "text",
                prompt_ids_checked=probe,
            )
            if probe:
                data["native"] = {"shared_steps": 3}
        return data

    def case(i):
        return {
            "id": f"private-id-{i}",
            "prompt": f"private-prompt-{i}",
            "reference": reply(pair=False),
            "control": reply(),
            "waves": [
                dict(concurrency=2, client_peak=2, outputs=[reply(), reply()]),
                dict(
                    concurrency=3, client_peak=3, outputs=[reply(), reply("private-other"), reply()]
                ),
            ],
        }

    cases = [case(1), case(2)]
    cases[0]["expected"] = "private-expected"
    return dict(
        schema="kvretrace.inspect.v1",
        model="private-model",
        api="chat",
        temperature=0,
        include_text=True,
        requested_token_ids=False,
        xinference_vllm=True,
        xinference_trace=False,
        vllm_trace=probe,
        cases=cases,
        plan=dict(
            cases=2,
            concurrency=[1, 2, 3],
            serial_per_case=2,
            max_tokens=8,
            max_requests=14,
            max_output_tokens=112,
        ),
        total=dict(requests=14, stable=2, comparisons=10, errors=0, unstable=0, inconclusive=0),
    )


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.control, self.probe = report(False), report(True)

    def check_status(self, status):
        result = compare_runs(self.control, self.probe)
        self.assertEqual(result["status"], status)
        self.assertIs(result["passed"], status == "matched")
        self.assertNotIn("private", json.dumps(result, allow_nan=False))
        return result

    def test_pair_by_case_and_width_and_ignore_arrival_order(self):
        self.probe["cases"].reverse()
        row = self.probe["cases"][0]
        row["waves"].reverse()
        row["waves"][0]["outputs"].sort(key=lambda r: r["text"])
        row["control"]["native"]["timing"] = 99
        result = self.check_status("matched")
        self.assertEqual(result["requests_per_run"], 14)
        self.assertIn("Visible text", result["scope"])
        self.assertIn("performance", result["scope"])
        self.assertEqual([r["case"] for r in result["cases"]], [1, 2])

    def test_partial_overlap_cannot_verify_observer(self):
        self.control["cases"][0]["waves"][0]["client_peak"] = 1
        self.check_status("invalid")

    def test_multiplicity_matters_even_when_unique_outputs_match(self):
        outputs = self.probe["cases"][0]["waves"][1]["outputs"]
        outputs[2] = deepcopy(outputs[1])
        rows = self.check_status("different")["cases"]
        self.assertEqual([w["matched"] for w in rows[0]["waves"]], [True, False])
        self.assertTrue(all(w["matched"] for w in rows[1]["waves"]))

    def test_compare_both_serial_replies_and_exact_untrimmed_text(self):
        row = self.probe["cases"][0]
        for role in ("reference", "control"):
            row[role]["text"] += " "
            row[role]["chars"] += 1
        case = self.check_status("different")["cases"][0]
        self.assertFalse(case["reference"])
        self.assertFalse(case["control"])
        row["control"]["finish_reason"] = "length"
        self.check_status("invalid")

    def test_compare_finish_and_both_counts_as_part_of_each_reply(self):
        for field in ("finish_reason", "input_tokens", "output_tokens"):
            with self.subTest(field=field):
                self.probe = report(True)
                reply = self.probe["cases"][0]["waves"][0]["outputs"][0]
                if field == "finish_reason":
                    reply[field] = "length"
                else:
                    reply["xi_engine"][field] += 1
                    if field == "output_tokens":
                        reply["tokens"] += 1
                self.check_status("different")

    def test_reject_mismatched_settings_modes_and_workload(self):
        for key, value in (
            ("schema", "other"),
            ("model", "private-other"),
            ("api", "completions"),
            ("temperature", False),
            ("include_text", False),
            ("vllm_trace", False),
            ("xinference_trace", True),
            ("xinference_vllm", False),
            ("requested_token_ids", True),
        ):
            with self.subTest(field=key), patch.dict(self.probe, {key: value}):
                self.check_status("invalid")
        for key in ("id", "prompt", "expected"):
            with self.subTest(field=key), patch.dict(self.probe["cases"][0], {key: "private-new"}):
                self.check_status("invalid")
        with patch.dict(self.probe["plan"], max_tokens=7, max_output_tokens=98):
            self.check_status("invalid")
        with patch.dict(self.probe["total"], errors=1):
            self.check_status("invalid")
        self.control["cases"].pop()
        self.check_status("invalid")

    def test_duplicate_ids_or_waves_and_truncated_waves_fail_even_on_both_sides(self):
        for target in ("case", "wave", "missing_wave", "missing_output"):
            with self.subTest(target=target):
                self.control, self.probe = report(False), report(True)
                for run in (self.control, self.probe):
                    rows = run["cases"]
                    waves = rows[0]["waves"]
                    if target == "case":
                        rows[1] = deepcopy(rows[0])
                    elif target == "wave":
                        waves[1] = deepcopy(waves[0])
                    elif target == "missing_wave":
                        waves.pop()
                    else:
                        waves[1]["outputs"].pop()
                self.check_status("invalid")

    def test_evidence_required_for_every_response(self):
        for run in (self.control, self.probe):
            case = run["cases"][0]
            for reply in (case["reference"], case["control"], case["waves"][1]["outputs"][0]):
                for change in (
                    dict(name="other"),
                    dict(replica=1),
                    dict(replica=False),
                    dict(input_tokens=0),
                    dict(output_tokens=True),
                ):
                    with self.subTest(change=change), patch.dict(reply["xi_engine"], change):
                        self.check_status("invalid")
                for change in (dict(error="private-credential"), dict(xi_engine=None)):
                    with patch.dict(reply, change):
                        self.check_status("invalid")
            with patch.dict(case["control"], status="unstable"):
                self.check_status("invalid")
            with patch.dict(case["waves"][0]["outputs"][0], status="inconclusive"):
                self.check_status("invalid")
        row = self.probe["cases"][0]
        for pair in (row["control"], row["waves"][0]["outputs"][0]):
            with patch.dict(pair, native={}):
                self.check_status("invalid")
            with patch.dict(pair, prompt_ids_checked=False):
                self.check_status("invalid")
        self.control["cases"][0]["control"]["native"] = {"unexpected": True}
        self.check_status("invalid")

    def test_cli_only_prints_sanitized_json_including_errors(self):
        for payload, expected_code in (
            (json.dumps(self.probe).encode(), 0),
            (b"{}", 1),
            (b'{"private":1,"private":2}', 2),
            (b'{"private":NaN}', 2),
            (b"private-broken", 2),
            (FileNotFoundError("private-filename"), 2),
        ):
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                self.subTest(code=expected_code),
                patch.object(
                    Path, "read_bytes", side_effect=[json.dumps(self.control).encode(), payload]
                ),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = MODULE["main"](["private-control", "private-probe"])
                self.assertEqual(code, expected_code)
                self.assertEqual(stderr.getvalue(), "")
                self.assertNotIn("private", stdout.getvalue())
                self.assertIs(json.loads(stdout.getvalue())["passed"], code == 0)
