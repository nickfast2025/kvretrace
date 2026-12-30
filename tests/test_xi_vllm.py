"""Synthetic Xinference logs, final engine frames and vLLM physical steps."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvretrace.service import inspect_service
from kvretrace.service_http import ServiceClient, ServiceError, _parse
from kvretrace.service_view import render_service_html
from kvretrace.xi_vllm import attach_engine

LOCAL = "http://127.0.0.1:9997/v1"
RID = "kvr-" + "1" * 32


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


class XinferenceVllmTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.log = self.root / "local.log"
        self.log.touch()
        self.populate(RID)

    def populate(self, rid):
        self.rid = rid
        self.engine = rid + "-1234abcd"
        self.payload = {
            "id": "chat" + rid,
            "model": "q",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        }
        self.event = dict(
            stage="engine",
            inference_id=digest("chat" + rid)[:32],
            name="vLLM",
            replica=0,
            input_tokens=2,
            output_tokens=2,
            cached_tokens=0,
        )
        self.output = dict(
            schema="kvretrace.xiv.v1",
            engine_id=self.engine,
            request_id=rid,
            prompt_ids=[1, 2],
            ids=[3, 151645],
            text_sha256=digest("hi"),
            finish_reason="stop",
            stop_reason=None,
        )
        extra = dict(
            schema="kvretrace.vllm.v1",
            engine_id=self.engine,
            dtype="torch.bfloat16",
            requests=1,
            request_row=0,
            kv=[["a" * 32, "b" * 32]],
        )
        self.steps = [
            dict(
                extra,
                step=1,
                position=1,
                row=1,
                batch=2,
                query=2,
                input_id=2,
                prompt_ids=[1, 2],
                token=3,
            ),
            dict(extra, step=2, position=2, row=0, batch=1, query=1, input_id=3, token=151645),
        ]

    def write(self, repeat=1):
        with self.log.open("a", encoding="utf8") as stream:
            stream.write(("INFO agent_inference " + json.dumps(self.event) + "\n") * repeat)
        (self.root / (self.rid + ".output.json")).write_text(
            json.dumps(self.output), encoding="utf8"
        )
        (self.root / (self.rid + ".jsonl")).write_text(
            "".join(json.dumps(x) + "\n" for x in self.steps), encoding="utf8"
        )

    def join(self, control=False):
        reply = _parse(self.payload, True)
        attach_engine(reply, self.payload, self.log, None if control else self.root, self.rid, "q")
        return reply

    def test_two_levels_of_evidence_with_hidden_eos(self):
        self.write()
        control = self.join(True)
        self.assertIsNone(control["token_ids"])
        self.assertNotIn("vllm", control)
        self.assertEqual(control["xi_engine"]["replica"], 0)
        probe = self.join()
        self.assertEqual(probe["token_ids"], [3, 151645])
        self.assertEqual(probe["vllm"]["steps"][1]["token"], 151645)
        self.assertEqual(probe["prompt_token_ids"], [1, 2])
        self.assertNotIn("inference_id", probe["xi_engine"])

    def test_missing_duplicates_or_cross_wired_data_rejected(self):
        for target, key, bad in [
            ("payload", "id", "chat" + RID + "x"),
            ("payload", "model", "foreign"),
            ("event", "inference_id", "0" * 32),
            ("event", "replica", False),
            ("event", "input_tokens", 1),
            ("event", "output_tokens", 3),
            ("event", "name", "Transformers"),
            ("event", "cached_tokens", 1),
            ("output", "request_id", "kvr-" + "2" * 32),
            ("output", "engine_id", RID + "-deadbeef"),
            ("output", "text_sha256", digest("hi ")),
            ("output", "finish_reason", "length"),
            ("output", "prompt_ids", [5, 2]),
            ("output", "ids", [3, 99]),
            ("output", "ids", [3, True]),
            ("output", "stop_reason", "hi"),
            ("output", "stop_reason", 42),
            ("steps", 0, None),
            ("steps", 1, None),
        ]:
            with self.subTest(target=target, key=key, bad=bad):
                self.log.write_bytes(b"")
                self.populate(RID)
                getattr(self, target)[key] = bad
                self.write()
                with self.assertRaises(ServiceError):
                    self.join()
        self.populate(RID)
        for count in (0, 2):
            self.log.write_bytes(b"")
            self.write(count)
            with self.assertRaises(ServiceError):
                self.join()

    def test_single_backend_rejects_pd_and_foreign_reply_bridge(self):
        key = self.event["inference_id"]
        for extra in (
            {"stage": "pd_prefill", "inference_id": key},
            {"stage": "reply", "inference_id": "0" * 32, "response_id": key},
        ):
            self.log.write_text("INFO agent_inference " + json.dumps(extra) + "\n", encoding="utf8")
            self.write()
            with self.assertRaises(ServiceError):
                self.join()
        self.log.write_bytes(b"")
        self.event["pd_role"] = "decode"
        self.write()
        with self.assertRaises(ServiceError):
            self.join()

    def test_missing_frame_or_partial_worker_stream(self):
        self.write()
        path = self.root / (RID + ".jsonl")
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
        with self.assertRaises(ServiceError):
            self.join()
        (self.root / (RID + ".output.json")).unlink()
        with self.assertRaises(ServiceError):
            self.join()
        self.assertNotIn("vllm", self.join(True))

    def test_local_chat_separate_from_direct_protocols(self):
        for opts in (
            dict(api="completions"),
            dict(logprobs=True),
            dict(token_ids=True),
            dict(xi_trace_dir=self.root),
            dict(vllm_trace_dir=self.root),
        ):
            with self.assertRaises(ValueError):
                ServiceClient(LOCAL, "q", xi_vllm_log=self.log, **opts)
        with self.assertRaises(ValueError):
            ServiceClient(LOCAL, "q", xi_vllm_trace_dir=self.root)
        with self.assertRaises(ValueError):
            ServiceClient("https://example.com/v1", "q", xi_vllm_log=self.log)

    @patch("http.client.HTTPConnection")
    def test_chat_client_and_redaction(self, conn):
        import threading

        lock = threading.Lock()

        def new(*args, **kwargs):
            from unittest.mock import MagicMock

            c = MagicMock()
            r = c.getresponse.return_value.__enter__.return_value
            r.status, r.length = 200, 0

            def respond(_):
                data = json.loads(c.request.call_args.args[2])
                self.assertIs(data["enable_thinking"], False)
                self.assertNotIn("return_token_ids", data)
                with lock:
                    self.populate(data["request_id"])
                    self.write()
                    return json.dumps(self.payload).encode()

            r.read.side_effect = respond
            return c

        conn.side_effect = new
        report = inspect_service(
            LOCAL,
            "q",
            [{"id": "t1", "prompt": "private input"}],
            concurrency=(1, 2),
            xi_vllm_log=self.log,
            xi_vllm_trace_dir=self.root,
            api_key="private-key",
        )
        self.assertEqual(report["total"]["token_pairs"], 2)
        self.assertTrue(report["vllm_trace"] and report["xinference_vllm"])
        html = render_service_html(report)
        self.assertIn("Xinference → vLLM · 4 / 4", html)
        for text in (
            "private input",
            "private-key",
            "kvr-",
            digest("hi"),
            "151645",
            str(self.root),
        ):
            self.assertNotIn(text, html + json.dumps(report))
