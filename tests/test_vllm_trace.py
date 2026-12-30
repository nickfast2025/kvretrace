"""Synthetic vLLM 0.16.0 worker traces and HTTP replies. No GPU or server required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from kvretrace.service import _compare
from kvretrace.service_http import ServiceClient, ServiceError, _parse
from kvretrace.vllm_trace import attach_trace

_LOCAL = "http://127.0.0.1:8000/v1"


def _sample(request_id, chat=True):
    response_id = ("chatcmpl-" if chat else "cmpl-") + request_id
    choice = {"finish_reason": "stop", "token_ids": [7, 151645]}
    payload = {
        "id": response_id,
        "choices": [choice],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    if chat:
        choice["message"] = {"content": "hi"}
        payload["prompt_token_ids"] = [0, 1]
    else:
        choice.update(text="hi", prompt_token_ids=[0, 1])
    common = {
        "schema": "kvretrace.vllm.v1",
        "engine_id": response_id + ("" if chat else "-0") + "-1234abcd",
        "dtype": "torch.bfloat16",
        "kv": [["a" * 32, "b" * 32]],
    }
    # A foreign request precedes prefill. On decode this request moves to the front.
    return payload, [
        dict(
            common,
            step=1,
            position=1,
            input_id=1,
            token=7,
            prompt_ids=[0, 1],
            batch=5,
            row=4,
            requests=2,
            request_row=1,
            query=2,
        ),
        dict(
            common,
            step=2,
            position=2,
            input_id=7,
            token=151645,
            batch=3,
            row=0,
            requests=3,
            request_row=0,
            query=1,
        ),
    ]


def _lines(steps):
    return "".join(json.dumps(step) + "\n" for step in steps)


class VllmTraceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.request_id = "kvr-" + uuid4().hex
        self.path = self.folder / (self.request_id + ".jsonl")

    def attach(self, payload, steps=None):
        if steps is not None:
            self.path.write_text(_lines(steps), encoding="utf-8")
        reply = _parse(payload, True)
        attach_trace(reply, payload, self.folder, self.request_id, True)
        return reply

    def test_client_requires_one_local_worker_and_native_ids(self):
        for endpoint, opts in (
            ("https://example.org", {"token_ids": True}),
            (_LOCAL, {"token_ids": True, "xi_trace_dir": self.folder}),
            (_LOCAL, {"token_ids": False}),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                ServiceClient(endpoint, "model", vllm_trace_dir=self.folder, **opts)
        with self.assertRaises(ValueError):
            ServiceClient(_LOCAL, "model", token_ids=True, vllm_trace_dir=self.folder / "missing")

    @patch("http.client.HTTPConnection")
    def test_client_correlates_both_protocols_including_eos(self, connection):
        conn = connection.return_value
        response = conn.getresponse.return_value.__enter__.return_value
        response.status, response.length = 200, 0
        seen = set()

        def respond(_limit):
            params = json.loads(conn.request.call_args.args[2])
            self.assertIs(params["return_token_ids"], True)
            self.assertIs(params["stream"], False)
            request_id = params["request_id"]
            self.assertRegex(request_id, r"^kvr-[0-9a-f]{32}$")
            self.assertNotIn(request_id, seen)
            seen.add(request_id)
            payload, steps = _sample(request_id, "messages" in params)
            (self.folder / (request_id + ".jsonl")).write_text(_lines(steps), encoding="utf-8")
            return json.dumps(payload).encode()

        response.read.side_effect = respond
        for api in ("chat", "completions"):
            client = ServiceClient(
                _LOCAL, "model", api=api, token_ids=True, vllm_trace_dir=self.folder
            )
            trace = client.generate("hello")["vllm"]
            self.assertEqual(trace["dtype"], "torch.bfloat16")
            self.assertEqual(trace["ids"], [7, 151645])
            self.assertEqual([s["row"] for s in trace["steps"]], [4, 0])
            self.assertEqual(trace["steps"][-1]["token"], 151645)

    def test_packed_prefill_kv_drift_precedes_choice_change(self):
        payload, steps = _sample(self.request_id)
        steps[0].update(batch=2, row=1, requests=1, request_row=0)
        steps[1].update(batch=1, row=0, requests=1, request_row=0)
        reference = self.attach(payload, steps)
        payload, steps = _sample(self.request_id)
        steps[0]["kv"] = [["a" * 32, "c" * 32]]
        steps[1]["token"] = 8
        payload["choices"][0].update(
            token_ids=[7, 8], finish_reason="length", message={"content": "hi!"}
        )
        result = _compare(reference, self.attach(payload, steps), include_text=True)
        self.assertEqual(result["first_token"], 2)
        self.assertTrue(result["native"]["packed"])
        first = result["native"]["first_kv"]
        self.assertEqual((first["step"], first["layer"], first["parts"]), (1, 1, ["V"]))
        self.assertEqual(first["batches"], [2, 5])
        self.assertEqual(first["requests"], [1, 2])
        self.assertNotIn(self.request_id, json.dumps(result))

    def test_reject_stale_incomplete_or_malformed_records(self):
        for index, key, value in (
            (0, "schema", "kvretrace.vllm.v2"),
            (0, "engine_id", "chatcmpl-kvr-" + "a" * 32 + "-1234abcd"),
            (1, "engine_id", "chatcmpl-" + self.request_id + "-aaaa1111"),
            (0, "prompt_ids", [0, True]),
            (0, "prompt_ids", [8, 1]),
            (1, "prompt_ids", [0, 1]),
            (1, "other", None),
            (0, "dtype", "torch.float16"),
            (0, "step", True),
            (1, "step", 3),
            (1, "position", 1),
            (0, "input_id", 0),
            (1, "input_id", 8),
            (1, "token", 151644),
            (0, "query", 1),
            (1, "query", 2),
            (0, "row", 5),
            (0, "row", 3),
            (1, "row", 1),
            (0, "batch", 2),
            (1, "requests", 4),
            (1, "request_row", -1),
            (1, "request_row", 3),
            (1, "kv", []),
            (1, "kv", [["x" * 32, "b" * 32]]),
            (1, "kv", [["a" * 32, "b" * 32]] * 2),
        ):
            payload, steps = _sample(self.request_id)
            steps[index][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ServiceError):
                self.attach(payload, steps)

    def test_reject_untrusted_response(self):
        for part, field, value in (
            ("payload", "id", "cmpl-" + self.request_id),
            ("payload", "prompt_token_ids", None),
            ("choice", "token_ids", None),
            ("choice", "token_ids", [7, 8]),
            ("choice", "index", 1),
            ("choice", "finish_reason", "abort"),
            ("usage", "prompt_tokens_details", {"cached_tokens": 1}),
            ("usage", "prompt_tokens", 3),
            ("usage", "completion_tokens", None),
            ("usage", "total_tokens", 3),
            ("usage", "completion_tokens_details", {"reasoning_tokens": 1}),
            ("message", "reasoning", "private"),
            ("message", "tool_calls", [{"name": "private"}]),
        ):
            payload, steps = _sample(self.request_id)
            choice = payload["choices"][0]
            objects = dict(
                payload=payload, choice=choice, usage=payload["usage"], message=choice["message"]
            )
            objects[part][field] = value
            with self.subTest(field=field), self.assertRaises(ServiceError):
                self.attach(payload, steps)

    def test_missing_oversized_incomplete_or_extra_lines(self):
        payload, steps = _sample(self.request_id)
        with self.assertRaises(ServiceError):
            self.attach(payload)
        with patch("kvretrace.vllm_trace._MAX_TRACE", 128), self.assertRaises(ServiceError):
            self.attach(payload, steps)
        for content in (
            "private\n",
            _lines(steps[:1]),
            _lines(steps[::-1]),
            _lines(steps * 2),
            _lines(steps).replace('{"schema"', '{"step":1, "schema"', 1),
        ):
            self.path.write_text(content, encoding="utf-8")
            with self.assertRaises(ServiceError) as error:
                self.attach(payload)
            self.assertNotIn("private", str(error.exception))
            self.assertNotIn(self.request_id, str(error.exception))
