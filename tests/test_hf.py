"""Local synthetic HF tests. No model downloads."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kvretrace.hf import _probe, _roundtrip, run_probe

HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))


class ParameterTests(unittest.TestCase):
    def test_validation_before_loading(self):
        for kwargs in ({"bits": 3}, {"duration": 0}, {"start": 0}, {"max_new_tokens": 40}):
            with self.subTest(args=kwargs), self.assertRaises(ValueError):
                run_probe(".", "prompt", **kwargs)
        with self.assertRaises(ValueError):
            run_probe(".", " ")


@unittest.skipUnless(HAS_HF, "requires the HF extra")
class LocalProbeTests(unittest.TestCase):
    def test_quantization(self):
        import torch

        # Separate scales in a full 32-element group and a short last group.
        x = torch.zeros(1, 1, 2, 35)
        x[0, 0, 0, :2] = torch.tensor([7.0, -2.1])
        x[0, 0, 0, 32:] = torch.tensor([0.7, -0.2, 0.08])
        for bits, levels in ((4, 7), (8, 127)):
            y = _roundtrip(x, bits)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(torch.count_nonzero(y[..., 1, :]).item(), 0)
            self.assertAlmostEqual(y[0, 0, 0, 1].item(), round(-2.1 * levels / 7) * 7 / levels, 5)
            self.assertAlmostEqual(
                y[0, 0, 0, -1].item(), round(0.08 * levels / 0.7) * 0.7 / levels, 5
            )
        self.assertTrue(torch.equal(_roundtrip(x, 16), x))

    def test_decode_boundaries(self):
        import torch
        from transformers import DynamicCache

        # This toy decoder copies a prefix coordinate into every new write.
        # After restoring the old prefix it still sees the disturbed last write.
        def toy(input_ids, past_key_values, **kwargs):
            from types import SimpleNamespace

            cache = DynamicCache() if past_key_values is None else past_key_values
            length = cache.get_seq_length()
            k = torch.ones(1, 1, input_ids.shape[1], 2)
            k[..., 1] = 0.05 if not length else cache.layers[0].keys[0, 0, 0, 1]
            pick = 1
            if length == 6:
                before = cache.layers[0].keys[0, 0, :, 1]
                self.assertTrue(torch.equal(before, cache.layers[0].values[0, 0, :, 1]))
                # The first four entries are prompt (3) plus one generated token.
                self.assertTrue(torch.equal(before[:4], before[:1].expand(4)))
                self.assertTrue(torch.equal(before[4:], before[-1:].expand(2)))
                pick = 1 if before[-1] else 2 if before[0] else 3
            cache.update(k, k, 0)
            logits = torch.zeros(1, 1, 4)
            logits[..., pick] = 1
            return SimpleNamespace(logits=logits, past_key_values=cache)

        ids = torch.tensor([[1, 2, 3]])
        trace = _probe(toy, ids, set(), 4, 2, 2, 6)
        recorded = _probe(toy, ids, set(), 4, 2, 2, 6, capture=True)
        self.assertEqual(recorded.pop("old_kv_linf"), 0)
        self.assertAlmostEqual(recorded.pop("new_kv_linf"), 0.05)
        self.assertEqual(
            recorded.pop("signal"),
            [
                {"step": 3, "linf": 0.0, "margin": 1.0, "flip": False},
                {"step": 4, "linf": 0.0, "margin": 1.0, "flip": False},
                {"step": 5, "linf": 1.0, "margin": 1.0, "flip": True},
            ],
        )
        self.assertEqual(recorded, trace)
        self.assertEqual(trace["base"], [1] * 6)
        self.assertEqual(trace["copy"], trace["base"])
        self.assertEqual(trace["back"], trace["base"])
        self.assertEqual(trace["pulse"], [1, 1, 1, 1, 2, 1])
        self.assertEqual(trace["full"], [1, 1, 1, 1, 3, 1])
        early = _probe(toy, ids, {1}, 4, 2, 2, 6, capture=True)
        self.assertEqual(early["signal"], [])
        self.assertNotIn("new_kv_linf", early)
        self.assertNotIn("back", early)
        self.assertEqual(early["pulse"], [1])
        # Let token 5 fall inside the disturbance window. A mismatched
        # prefix must not be force-aligned for the counterfactual.
        split = _probe(toy, ids, {3}, 4, 2, 3, 7, capture=True)
        self.assertNotIn("old_kv_linf", split)
        self.assertEqual([v["step"] for v in split["signal"]], [3, 4, 5])
        self.assertTrue(split["signal"][-1]["flip"])
        self.assertNotIn("back", split)
        self.assertEqual(split["pulse"], [1, 1, 1, 1, 3])
        self.assertEqual(split["base"], [1] * 7)

    def test_local_models(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (
            LlamaConfig,
            LlamaForCausalLM,
            PreTrainedTokenizerFast,
            Qwen3Config,
            Qwen3ForCausalLM,
        )

        tok = Tokenizer(WordLevel({"?": 0, "Hello": 1, "world": 2}, unk_token="?"))
        tok.pre_tokenizer = Whitespace()
        for cfg, cls in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
            with self.subTest(model=cls.__name__), TemporaryDirectory() as tmp:
                config = cfg(
                    vocab_size=16,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=16,
                    max_position_embeddings=128,
                    eos_token_id=None,
                )
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(0)
                    config._attn_implementation = "eager"
                    model = cls(config).eval()
                model.save_pretrained(Path(tmp), safe_serialization=True)
                PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="?").save_pretrained(tmp)
                options = dict(start=2, duration=2, max_new_tokens=7, device="cpu")
                trace = run_probe(tmp, "Hello world", bits=16, **options)
                expected = model.generate(
                    torch.tensor([[1, 2]]), max_new_tokens=7, do_sample=False, pad_token_id=0
                )
                self.assertEqual(trace["base"], expected[0, 2:].tolist())
                self.assertEqual(trace["old_kv_linf"], 0)
                self.assertEqual(trace["new_kv_linf"], 0)
                self.assertEqual([v["step"] for v in trace["signal"]], [3, 4, 5, 6, 7])
                for item in trace["signal"]:
                    self.assertEqual(item["linf"], 0)
                    self.assertFalse(item["flip"])
                    self.assertGreaterEqual(item["margin"], 0)
                self.assertEqual(trace["restore_after"], 4)
                self.assertEqual(trace["model"], "local")
                self.assertNotIn("Hello", str(trace))
                self.assertNotIn(tmp, str(trace))
                self.assertEqual(len(trace["base"]), 7)
                for arm in ("copy", "pulse", "back", "full"):
                    self.assertEqual(trace[arm], trace["base"])
                changed = run_probe(tmp, "Hello world", bits=4, **options)
                plain = run_probe(tmp, "Hello world", bits=4, capture=False, **options)
                self.assertNotIn("signal", plain)
                self.assertEqual(plain, {k: changed[k] for k in plain})
                self.assertGreater(changed["signal"][0]["linf"], 0)
                for v in changed["signal"]:
                    index = v["step"] - 1
                    self.assertEqual(changed["pulse"][:index], changed["base"][:index])
                    self.assertEqual(v["flip"], changed["pulse"][index] != changed["base"][index])
                self.assertEqual(changed["base"], trace["base"])
                self.assertEqual(changed["pulse"][:4], changed["full"][:4])
                self.assertEqual("back" in changed, changed["base"][:4] == changed["pulse"][:4])
                if "back" in changed:
                    self.assertEqual(changed["old_kv_linf"], 0)
                    self.assertGreater(changed["new_kv_linf"], 0)
                    self.assertEqual(changed["back"], changed["base"])
