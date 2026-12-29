"""Tiny CPU fixture for the opt-in Xinference 5.1.0 worker instrumentation."""

import importlib.util
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from kvretrace.xi_trace import compare_native

HOOK = Path(__file__).resolve().parents[1] / "experiments/xinference_native/hook/kvretr_hook.py"


class Request:
    stream = stopped = False
    is_prefill = True
    chunk_id = "d8dc9cf1-dac4-454f-9c47-de16f91ae81d"
    prompt_tokens = [99, 101]

    def __init__(self, rid):
        self.request_id = rid
        self.new_tokens = []


@unittest.skipUnless(
    os.name == "posix" and importlib.util.find_spec("torch"), "requires POSIX torch"
)
class WorkerTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("test_worker_hook", HOOK)
        self.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hook)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.root.chmod(0o700)

    def test_rightmost_position_real_row_and_one_v_change(self):
        import torch

        reqs = [Request("kvr-" + c * 32) for c in "abc"]
        reqs[0].stopped = True
        reqs[1].request_id = "ordinary-request"
        a = torch.zeros((3, 2, 5, 4), dtype=torch.bfloat16)
        layers = [SimpleNamespace(keys=a.clone(), values=a.clone()) for _ in range(2)]
        cache = SimpleNamespace(layers=layers)

        def step():
            [(req, _, dtype, data)] = self.hook._capture(reqs, cache)
            self.assertIs(req, reqs[2])
            self.assertEqual((data["row"], data["batch"], dtype), (2, 3, "torch.bfloat16"))
            return data

        before = step()
        layers[0].keys[2, 0, 0, 0] = 2
        layers[1].values[1, 0, -1, 0] = 1
        self.assertEqual(before, step())
        layers[1].values[2, 0, -1, 0] = 1
        after = step()
        x = {"steps": [before, before], "ids": [8, 9], "dtype": "torch.bfloat16"}
        y = {**x, "steps": [before, after]}
        diff = compare_native(x, y, None, False)["first_kv"]
        self.assertEqual((diff["step"], diff["layer"], diff["parts"]), (2, 2, ["V"]))

    def test_worker_retains_only_the_returned_prefix_and_unhooks(self):
        import torch

        class Model(torch.nn.Module):
            config = SimpleNamespace(model_type="qwen3")

            def forward(self, *, past_key_values=None):
                a = torch.zeros((1, 1, 1, 1))
                cache = SimpleNamespace(layers=[SimpleNamespace(keys=a, values=a)])
                return SimpleNamespace(past_key_values=cache)

        def run(_owner, requests, _uid, model, tokenizer):
            req = requests[0]
            cache = model().past_key_values
            req.new_tokens.append(1)
            model(past_key_values=cache)
            req.new_tokens.append(2)
            req.stopped = True
            model(past_key_values=cache)
            req.new_tokens.append(3)
            req.visible_new_tokens_count = 2
            req.completion = [{"usage": {"completion_tokens": 1}, "choices": [{"text": "a"}]}]
            return "ok"

        obj = SimpleNamespace(_batch_inference_one_step_internal=run)
        with patch.dict(os.environ, KVR_XI_TRACE_DIR=str(self.root)):
            self.root.chmod(0o755)
            self.hook.install(obj)
            self.assertIs(obj._batch_inference_one_step_internal, run)
            self.root.chmod(0o700)
            self.hook.install(obj)
        model = Model()
        tok = SimpleNamespace(decode=lambda ids, **kw: "a", convert_ids_to_tokens=lambda ids: ["a"])
        req = Request("kvr-" + "1" * 32)
        self.assertEqual(obj._batch_inference_one_step_internal(None, [req], "", model, tok), "ok")
        self.assertFalse(model._forward_hooks)
        [trace] = self.root.glob("*.json")
        self.assertEqual(trace.stat().st_mode & 0o777, 0o600)
        data = json.loads(trace.read_bytes())
        self.assertEqual(data["ids"], [1])
        self.assertEqual(len(data["steps"]), 1)
