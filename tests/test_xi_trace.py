"""Synthetic Xinference responses and matching local traces. No model or server needed."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from kvretrace.service import _compare
from kvretrace.service_http import ServiceClient, ServiceError, _parse
from kvretrace.service_view import _token_windows
from kvretrace.xi_trace import attach_trace


def _sample(*, chat=True, changed=False, batch=1):
    chunk = str(uuid4())
    word = "blue" if changed else "gold"
    text = f"颜色 {word}!"
    choice = {"message": {"content": text}} if chat else {"text": text}
    payload = {
        "id": ("chat" if chat else "") + chunk,
        "choices": [dict(choice, finish_reason="length")],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }
    trace = {
        "schema": "kvretrace.xi.v1",
        "request_id": "kvr-" + uuid4().hex,
        "chunk_id": chunk,
        "prompt_ids": [47111, 47112],
        "ids": [301, 85222 if changed else 85111, 303],
        "pieces": ["颜色", "Ġ" + word, "!"],
        "decoded": ["颜色", " " + word, "!"],
        "text_sha256": sha256(text.encode()).hexdigest(),
        "steps": [
            {"batch": n, "row": n - 1, "kv": [["a" * 32, "b" * 32], ["c" * 32, "d" * 32]]}
            for n in (1, batch, 1)
        ],
        "dtype": "torch.bfloat16",
    }
    return payload, trace


class XinferenceTraceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def attach(self, payload, trace, *, chat=True, request_id=None):
        request_id = request_id or trace["request_id"]
        path = self.folder / f"{request_id}.json"
        path.write_text(json.dumps(trace), encoding="utf-8")
        reply = _parse(payload, chat)
        attach_trace(reply, payload, self.folder, request_id, chat)
        return reply

    def test_chat_and_text_response_ids(self):
        for chat in (True, False):
            with self.subTest(chat=chat):
                payload, trace = _sample(chat=chat)
                reply = self.attach(payload, trace, chat=chat)
                self.assertEqual(reply["token_ids"], trace["ids"])
                self.assertEqual(reply["prompt_token_ids"], trace["prompt_ids"])
                self.assertIn("xi", reply)
                payload["id"] = ("" if chat else "chat") + trace["chunk_id"]
                with self.assertRaises(ServiceError):
                    self.attach(payload, trace, chat=chat)

    def test_reject_stale_or_invalid_evidence(self):
        for field, value in (
            ("schema", "unknown"),
            ("request_id", "kvr-" + uuid4().hex),
            ("chunk_id", str(uuid4())),
            ("text_sha256", "0" * 64),
            ("prompt_ids", [47111]),
            ("ids", [301, True, 303]),
            ("pieces", ["truncated"]),
            ("decoded", [None] * 3),
            ("steps", []),
        ):
            payload, trace = _sample()
            with self.subTest(field=field), self.assertRaises(ServiceError):
                self.attach(payload, {**trace, field: value}, request_id=trace["request_id"])
        for key, value in (("row", -1), ("row", 1), ("kv", [])):
            payload, trace = _sample()
            trace["steps"][1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ServiceError):
                self.attach(payload, trace)
        payload, trace = _sample()
        trace["steps"][1]["kv"][0][1] = "z" * 32
        with self.assertRaises(ServiceError):
            self.attach(payload, trace)

    def test_missing_or_unreadable_trace(self):
        payload, trace = _sample()
        request_id = trace["request_id"]
        for data in (None, b'{"secret"', b"null"):
            if data is not None:
                (self.folder / f"{request_id}.json").write_bytes(data)
            with self.subTest(data=data), self.assertRaises(ServiceError) as error:
                attach_trace(_parse(payload, True), payload, self.folder, request_id, True)
            self.assertNotIn("secret", str(error.exception))
            self.assertNotIn(request_id, str(error.exception))

    def test_reject_hidden_reasoning_and_usage_mismatch(self):
        payload, trace = _sample()
        payload["usage"].update(completion_tokens=4, total_tokens=6)
        with self.assertRaises(ServiceError):
            self.attach(payload, trace)
        payload, trace = _sample()
        payload["choices"][0]["message"]["reasoning_content"] = "secret"
        with self.assertRaises(ServiceError) as error:
            self.attach(payload, trace)
        self.assertNotIn("secret", str(error.exception))

    def test_shared_input_includes_split_step_and_excludes_later_steps(self):
        ref = self.attach(*_sample())
        payload, trace = _sample(changed=True, batch=4)
        trace["steps"][2]["kv"][0][0] = "f" * 32
        private = _compare(ref, self.attach(payload, trace))
        self.assertEqual((private["first_token"], private["first_char"]), (2, 4))
        native = private["native"]
        self.assertEqual(native["shared_steps"], 2)
        self.assertIsNone(native["first_kv"])
        self.assertEqual(native["split"]["batches"], [1, 4])
        for secret in ("gold", "blue", "85111", "85222", "47111", "a" * 32, trace["request_id"]):
            self.assertNotIn(secret, json.dumps(private))

        trace["steps"][1]["kv"][1][1] = "e" * 32
        native = _compare(ref, self.attach(payload, trace), include_text=True)["native"]
        self.assertEqual(
            native["first_kv"], dict(step=2, layer=2, parts=["V"], batches=[1, 4], rows=[0, 3])
        )
        self.assertEqual(native["split"]["ids"], [85111, 85222])
        self.assertEqual(native["split"]["pieces"], ["Ġgold", "Ġblue"])
        self.assertEqual(native["split"]["decoded"], [" gold", " blue"])

    def test_first_kv_difference_can_precede_any_token_change(self):
        ref = self.attach(*_sample())
        payload, trace = _sample(batch=3)
        trace["steps"][1]["kv"][1] = ["e" * 32, "f" * 32]
        trace["steps"][2]["kv"][0][0] = "0" * 32
        result = _compare(ref, self.attach(payload, trace))
        self.assertIsNone(result["first_token"])
        self.assertIsNone(result["first_char"])
        self.assertEqual(result["native"]["shared_steps"], 3)
        self.assertEqual(
            result["native"]["first_kv"],
            dict(step=2, layer=2, parts=["K", "V"], batches=[1, 3], rows=[0, 2]),
        )

    def test_visible_window_escapes_pieces_and_handles_split_bytes(self):
        ref = self.attach(*_sample())
        payload, trace = _sample(changed=True, batch=4)
        trace["decoded"][0] = "\ufffd"
        trace["pieces"][0] = "<test>"
        other = self.attach(payload, trace)
        self.assertEqual(_token_windows(_compare(ref, other)), "")
        html = _token_windows(_compare(ref, other, include_text=True))
        self.assertNotIn("<test>", html)
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("␣gold", html)
        self.assertIn("␣blue", html)
        self.assertEqual(html.count('class="hit"'), 2)

    def test_trace_mode_requires_local_directory_and_loopback(self):
        with self.assertRaises(ValueError):
            ServiceClient("https://example.org/v1", "test", xi_trace_dir=self.folder)
        with self.assertRaises(ValueError):
            ServiceClient("http://127.0.0.1/v1", "test", xi_trace_dir=self.folder / "missing")

    def test_different_prompt_or_layout_cannot_establish_kv_drift(self):
        ref = self.attach(*_sample())
        for field, value, reason in (
            ("dtype", "torch.float32", "kv_layout_mismatch"),
            ("prompt_ids", [47111, 47113], "prompt_ids_differ"),
        ):
            with self.subTest(field=field):
                payload, trace = _sample(changed=True)
                trace[field] = value
                result = _compare(ref, self.attach(payload, trace))
                self.assertEqual(result, {"status": "inconclusive", "reason": reason})
