"""Exercise the HTTP client against a loopback stub only."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

from kvretrace.service_http import ServiceClient, ServiceError


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, self.headers.get("Authorization"), payload))
        status, data = self.server.reply(payload)
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        if status == 307:
            self.send_header("Location", "/must-not-be-followed")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _echo(params):
    content = params["messages"][0]["content"]
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        thread = Thread(target=cls.server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/proxy/v1/"

    def setUp(self):
        self.server.calls = []
        self.server.reply = _echo

    def test_concurrent_chat_defaults(self):
        client = ServiceClient(self.url, "Qwen", api_key="secret")
        prompts = ["测试", "other", "test"]
        with ThreadPoolExecutor(3) as workers:
            answers = list(workers.map(client.generate, prompts))
        self.assertEqual([r["text"] for r in answers], prompts)
        for answer in answers:
            self.assertIsNone(answer["token_ids"])
            self.assertIsNone(answer["logprobs"])
            self.assertEqual(answer["finish_reason"], "stop")
        self.assertEqual(len(self.server.calls), 3)
        for path, auth, body in self.server.calls:
            self.assertEqual(path, "/proxy/v1/chat/completions")
            self.assertEqual(auth, "Bearer secret")
            self.assertEqual(body.pop("messages")[0]["role"], "user")
            self.assertEqual(
                body, dict(model="Qwen", max_tokens=64, n=1, temperature=0, stream=False)
            )

    def test_both_protocols_and_optional_evidence(self):
        for api in ("chat", "completions"):
            with self.subTest(api=api):
                choice = {"token_ids": [7, 8], "finish_reason": "length"}
                response = {
                    "choices": [choice],
                    "usage": {
                        "completion_tokens": 2,
                        "prompt_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                }
                if api == "chat":
                    choice.update(
                        message={"content": "hi"},
                        logprobs={"content": [{"logprob": -1}, {"logprob": -2}]},
                    )
                    response["prompt_token_ids"] = [0]
                else:
                    choice.update(
                        text="hi", logprobs={"token_logprobs": [-1, -2]}, prompt_token_ids=[0]
                    )
                self.server.reply = lambda _, r=response: (200, r)
                client = ServiceClient(self.url, "q", api=api, token_ids=True, logprobs=True)
                result = client.generate("prompt")
                self.assertEqual(
                    result,
                    dict(
                        text="hi",
                        token_ids=[7, 8],
                        prompt_token_ids=[0],
                        finish_reason="length",
                        cached_tokens=0,
                        logprobs=[-1.0, -2.0],
                        has_reasoning=False,
                    ),
                )
                path, auth, params = self.server.calls[-1]
                self.assertIsNone(auth)
                self.assertIs(params["return_token_ids"], True)
                self.assertIs(params["logprobs"], True if api == "chat" else 1)
                if api == "completions":
                    self.assertEqual(path, "/proxy/v1/completions")
                    self.assertEqual(params["prompt"], "prompt")
                choice["logprobs"] = {"content": [{"logprob": -1}], "token_logprobs": [None, -2]}
                self.assertIsNone(client.generate("p")["logprobs"])

    def test_incomplete_ids_and_hidden_reasoning(self):
        message = {"content": "visible"}
        choice = {"message": message, "logprobs": {"content": [{"logprob": -1}]}}
        self.server.reply = lambda _: (
            200,
            {"choices": [choice], "usage": {"completion_tokens": 1}},
        )
        client = ServiceClient(self.url, "q", token_ids=True, logprobs=True)
        for ids in ([], [True], [7, 8], [-2], [7.0], ["a"], None):
            choice["token_ids"] = ids
            answer = client.generate("p")
            self.assertIsNone(answer["token_ids"])
            self.assertIsNone(answer["logprobs"])
        choice["token_ids"] = [7]
        for name in ("reasoning_content", "reasoning"):
            message[name] = "invisible"
            answer = client.generate("p")
            self.assertEqual(answer["text"], "visible")
            self.assertTrue(answer["has_reasoning"])
            self.assertIsNone(answer["token_ids"])
            self.assertIsNone(answer["logprobs"])
            message.pop(name)
        choice["finish_reason"] = "unexpected sensitive text"
        self.server.reply = lambda _: (
            200,
            {
                "choices": [choice],
                "usage": {"completion_tokens_details": {"reasoning_tokens": 1}},
            },
        )
        answer = client.generate("p")
        self.assertEqual(answer["finish_reason"], "other")
        self.assertTrue(answer["has_reasoning"])
        self.assertIsNone(answer["token_ids"])

    def test_connection_failures_are_sanitized(self):
        client = ServiceClient(self.url, "q")
        for error in (TimeoutError("secret"), ConnectionError("secret")):
            with patch("http.client.HTTPConnection.request", side_effect=error):
                with self.assertRaises(ServiceError) as exc:
                    client.generate("secret")
                self.assertNotIn("secret", str(exc.exception))

    def test_refuse_redirect_retry_and_raw_errors(self):
        client = ServiceClient(self.url, "q", api_key="secret")
        for status, data in [
            (307, b"secret"),
            (400, b"secret"),
            (500, b"secret"),
            (200, b"secret"),
            (200, {"error": "secret"}),
            (200, {"choices": []}),
            (200, {"choices": [{"message": {"content": None}}]}),
        ]:
            with self.subTest(status=status):
                self.server.reply = lambda _, status=status, data=data: (status, data)
                before = len(self.server.calls)
                with self.assertRaises(ServiceError) as error:
                    client.generate("secret")
                self.assertNotIn("secret", str(error.exception))
                self.assertEqual(len(self.server.calls), before + 1)
        with patch("kvretrace.service_http._MAX_RESPONSE", 8):
            self.server.reply = _echo
            with self.assertRaisesRegex(ServiceError, "size limit"):
                client.generate("prompt")

    def test_invalid_arguments(self):
        for url in (
            "http://a:80?x=key",
            "http://a/#",
            "ftp://a",
            "http://secret@a",
            "https://a:70000",
            "http://a:0",
            "http://a\r\n",
            "http://[::1",
            "https:///",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                ServiceClient(url, "q")
        for bad in (
            dict(max_tokens=0),
            dict(timeout=float("nan")),
            dict(timeout=-1),
            dict(api="embedding"),
            dict(api_key="x\n"),
            dict(token_ids=1),
        ):
            with self.assertRaises(ValueError):
                ServiceClient(self.url, "q", **bad)
        self.assertFalse(self.server.calls)
