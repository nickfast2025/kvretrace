"""In-process worker checks without a model, accelerator or Xinference service."""

import importlib.util
import json
import os
import stat
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

HOOK = Path(__file__).resolve().parents[1] / "experiments/xinference_native/hook/kvretr_hook.py"
LIGHT = "kvl-" + "abcd1234" * 4
FULL = "kvr-" + "a" * 32
CONTROL = "kvo-" + "b" * 32


class Request:
    stopped = False
    chunk_id = "test-chunk"
    prompt_tokens = [0, 42]

    def __init__(self, rid, *, prefill=True, stream=False):
        self.request_id = rid
        self.is_prefill = prefill
        self.stream = stream
        self.new_tokens = []

    def complete(self, count, text):
        self.stopped = True
        self.visible_new_tokens_count = len(self.new_tokens)
        self.completion = [{"usage": {"completion_tokens": count}, "choices": [{"text": text}]}]


class Model:
    config = SimpleNamespace(model_type="qwen3")
    hook = None
    registrations = 0

    def register_forward_hook(self, hook, *, with_kwargs):
        if self.hook or not with_kwargs:
            raise AssertionError("Expected a single hook with keyword arguments")
        self.registrations += 1
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

    def forward(self, batch, *, decode=False, cache=None):
        if self.hook:
            # Shape is the only logits attribute available. Light forwards do
            # not even have a past_key_values output attribute.
            out = SimpleNamespace(logits=SimpleNamespace(shape=(batch, 1, 500)))
            if cache is not None:
                out.past_key_values = cache
            kwargs = {"past_key_values": object()} if decode else {}
            if self.hook(self, (), kwargs, out) is not None:
                raise AssertionError("The hook changed the forward result")


class LightWorkerTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("test_light_hook", HOOK)
        self.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hook)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Model()
        self.tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "".join(chr(i) for i in ids),
            convert_ids_to_tokens=lambda ids: [f"piece-{i}" for i in ids],
        )

    def install(self, step, flag="1"):
        module = SimpleNamespace(_batch_inference_one_step_internal=step)
        # Simulate private POSIX permissions even when running this test on Windows.
        private = SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=123)
        with (
            patch.dict(os.environ, KVR_XI_TRACE_DIR=str(self.root), KVR_XI_P0=flag),
            patch.object(Path, "lstat", return_value=private),
            patch.object(os, "getuid", return_value=123, create=True),
        ):
            self.hook.install(module)

        def run(*reqs):
            return module._batch_inference_one_step_internal(
                None, list(reqs), "test", self.model, self.tokenizer
            )

        return run

    def test_controls_and_disabled_or_malformed_light_ids_never_register(self):
        def step(*args):
            return "untouched"

        for flag in ("", "true", "0"):
            with self.subTest(flag=flag), patch.dict(os.environ, KVR_XI_P0="1"):
                self.assertEqual(self.install(step, flag)(Request(LIGHT)), "untouched")
        run = self.install(step)
        for rid in (CONTROL, "ordinary", LIGHT[:-1], LIGHT + "0", LIGHT.upper(), None):
            self.assertEqual(run(Request(rid)), "untouched")
        self.assertEqual(run(Request(LIGHT, stream=True)), "untouched")
        self.assertEqual(self.model.registrations, 0)
        self.assertFalse(list(self.root.iterdir()))

    def test_physical_rows_across_prefill_decode_and_next_scheduler_round(self):
        req = Request(LIGHT)
        filler = Request(CONTROL)
        old = Request("ordinary", prefill=False)

        def step(_owner, reqs, _uid, model, tokenizer):
            if req.is_prefill:
                model.forward(2)  # Only the two newly admitted rows.
                req.new_tokens.append(65)
                req.is_prefill = False
                filler.stopped = True  # Still present in the physical decode batch.
                model.forward(3, decode=True)
                req.new_tokens.append(66)
            else:
                model.forward(2, decode=True)
                req.new_tokens.append(67)
                model.forward(2, decode=True)
                req.new_tokens.append(999)  # Terminal token.
                req.complete(3, "ABC")
                model.forward(2, decode=True)
                req.new_tokens.append(777)  # Physical padding.
            return "ok"

        run = self.install(step)
        with patch.object(self.hook, "_capture", side_effect=AssertionError) as full:
            self.assertEqual(run(filler, req, old), "ok")
            self.assertFalse(list(self.root.iterdir()))
            self.assertEqual(run(req, old), "ok")
            full.assert_not_called()
        self.assertIsNone(self.model.hook)
        self.assertEqual(self.model.registrations, 2)
        self.assertEqual(list(self.root.iterdir()), [self.root / f"{LIGHT}.json"])
        data = json.loads((self.root / f"{LIGHT}.json").read_bytes())
        self.assertEqual(
            data,
            {
                "schema": "kvretrace.xi.light.v1",
                "request_id": LIGHT,
                "chunk_id": req.chunk_id,
                "prompt_ids": [0, 42],
                "ids": [65, 66, 67],
                "pieces": ["piece-65", "piece-66", "piece-67"],
                "decoded": ["A", "B", "C"],
                "text_sha256": sha256(b"ABC").hexdigest(),
                "steps": [{"batch": 2, "row": 1}, {"batch": 3, "row": 1}, {"batch": 2, "row": 0}],
                "dtype": None,
            },
        )

    def test_wrong_output_batch_or_cut_text_yields_no_trace(self):
        for batch, text in ((2, "A"), (1, "")):
            with self.subTest(batch=batch, text=text):

                def step(_owner, reqs, _uid, model, tokenizer, n=batch, output=text):
                    model.forward(n)
                    reqs[0].new_tokens.append(65)
                    reqs[0].complete(1, output)
                    return "ok"

                self.assertEqual(self.install(step)(Request(LIGHT)), "ok")
                self.assertFalse(list(self.root.iterdir()))

    def test_full_and_light_use_separate_schemas_in_same_forward(self):
        full, light = Request(FULL), Request(LIGHT)
        cache = object()
        kv = [["a" * 32, "b" * 32]]

        def step(_owner, reqs, _uid, model, tokenizer):
            model.forward(2, cache=cache)
            for req in reqs:
                req.new_tokens.append(65)
                req.complete(1, "A")

        capture = [(full, 0, "torch.bfloat16", {"batch": 2, "row": 0, "kv": kv})]
        with patch.object(self.hook, "_capture", return_value=capture) as read:
            self.install(step)(full, light)
            read.assert_called_once_with([full, light], cache, mixed_light=True)
        data = json.loads((self.root / f"{FULL}.json").read_bytes())
        self.assertEqual(data["schema"], "kvretrace.xi.v1")
        self.assertEqual(data["dtype"], "torch.bfloat16")
        self.assertEqual(data["steps"][0]["kv"], kv)
        data = json.loads((self.root / f"{LIGHT}.json").read_bytes())
        self.assertEqual(data["schema"], "kvretrace.xi.light.v1")
        self.assertEqual(data["steps"], [{"batch": 2, "row": 1}])

    def test_model_failure_propagates_and_removes_hook(self):
        def step(*args):
            raise RuntimeError("model failed")

        with self.assertRaisesRegex(RuntimeError, "model failed"):
            self.install(step)(Request(LIGHT))
        self.assertIsNone(self.model.hook)
        self.assertFalse(list(self.root.iterdir()))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
    def test_mixed_capture_preserves_full_hashes_without_reading_light_rows(self):
        import torch

        reqs = [Request(rid) for rid in (FULL, LIGHT, CONTROL, "kvr-" + "c" * 32)]
        keys = torch.arange(48, dtype=torch.bfloat16).reshape(4, 2, 3, 2)
        values = keys + 123
        cache = SimpleNamespace(layers=[SimpleNamespace(keys=keys, values=values)])
        expected = self.hook._capture(reqs, cache)
        reads = []

        class CheckedColumn:
            def __init__(self, tensor):
                self.tensor = tensor
                self.ndim, self.shape, self.dtype = tensor.ndim, tensor.shape, tensor.dtype

            def __getitem__(self, selection):
                reads.append(selection[0])
                return self.tensor[selection]

        cache.layers[0] = SimpleNamespace(keys=CheckedColumn(keys), values=CheckedColumn(values))
        actual = self.hook._capture(reqs, cache, mixed_light=True)
        self.assertEqual(reads, [0, 0, 3, 3])
        self.assertEqual(actual, expected)
