"""Offline tests of the optional batch-width probe."""

import importlib.util
import unittest
from tempfile import TemporaryDirectory

from kvretrace.batch_probe import _compare, _differences, _scores, run_batch_probe

HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))


class ParameterTests(unittest.TestCase):
    def test_invalid_before_loading_weights(self):
        options = dict(prompt="test", reference_width=2, widths=[1], steps=2)
        for bad in (
            dict(prompt=" "),
            dict(reference_width=False),
            dict(widths=[]),
            dict(widths=[1, 1]),
            dict(widths=[-1]),
            dict(steps=1.5),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_batch_probe(".", **(options | bad))


@unittest.skipUnless(HAS_HF, "requires the HF extra")
class BatchProbeTests(unittest.TestCase):
    def test_order_counts_and_ties(self):
        import torch

        layout = {"embedding": 1, "L3.q_proj": 2, "L3.block": 1, "L2.K": 2, "L3.V": 1}
        base = torch.zeros(7, dtype=torch.bfloat16)
        test = torch.tensor([0, 1, -0.0, 0, 1, 2, 3], dtype=torch.bfloat16)
        diff = _differences((layout, base), (layout, test))
        self.assertEqual(diff["first"], "L3.q_proj")
        self.assertEqual(diff["first_kv"], "L2.K")
        self.assertEqual(diff["different_elements"], {"L3.q_proj": 2, "L2.K": 2, "L3.V": 1})
        self.assertEqual(diff["kv_elements"], 3)
        scores = _scores(base, test, str)
        self.assertEqual([s["id"] for s in scores["scores"]], [0, 1, 5, 6])
        self.assertEqual((scores["reference"], scores["observed"]), (0, 6))
        self.assertEqual(scores["logit_elements"], 4)
        test[0] = float("nan")
        with self.assertRaises(ValueError):
            _scores(base, test, str)
        with self.assertRaises(ValueError):
            _differences((layout, base), (layout, test))

    def test_local_checkpoints(self):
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
        for cfg, cls in ((LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            with self.subTest(model=cls.__name__), TemporaryDirectory() as tmp:
                config = cfg(
                    vocab_size=3,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=16,
                    max_position_embeddings=32,
                    eos_token_id=None,
                )
                config._attn_implementation = "eager"
                model = cls(config).eval().bfloat16()
                # Make output ties deterministic regardless of CPU kernels.
                with torch.no_grad():
                    model.lm_head.weight.zero_()
                model.save_pretrained(tmp, safe_serialization=True)
                PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="?").save_pretrained(tmp)
                report = run_batch_probe(
                    tmp, "Hello world", reference_width=2, widths=[1, 2], steps=3, device="cpu"
                )
                self.assertEqual(report["source"], "local")
                self.assertEqual(report["reference_width"], 2)
                narrow, control = report["cases"][0]["runs"]
                self.assertEqual(narrow["width"], 1)
                self.assertEqual(narrow["stop"], "limit")
                self.assertEqual([row["input_id"] for row in narrow["steps"]], [2, 0, 0])
                self.assertEqual(control["width"], 2)
                for step in control["steps"]:
                    self.assertEqual(step["different_elements"], {})
                    self.assertEqual(step["observed"], step["reference"])
                    self.assertIsNone(step["first"])
                    self.assertIsNone(step["first_kv"])

                def change_choice(_, args, output):
                    if len(output) == 1:
                        output[..., 1] = 1

                with torch.inference_mode():
                    ids = torch.tensor([[1, 2]])
                    cache = model.model(input_ids=ids[:, :-1], use_cache=True).past_key_values
                    calls = 0

                    def change_v(_, args, output):
                        nonlocal calls
                        calls += 1
                        if calls == 4:  # Test arm, second step.
                            output[0, 0, 0] += 1

                    with model.model.layers[1].self_attn.v_proj.register_forward_hook(change_v):
                        run = _compare(model, ids, cache, 2, 2, 3, set(), str)
                    first, second, _ = run["steps"]
                    self.assertEqual(first["different_elements"], {})
                    self.assertEqual(second["first"], "L2.v_proj")
                    self.assertEqual(second["first_kv"], "L2.V")
                    self.assertEqual(second["kv_elements"], 1)
                    self.assertEqual(second["reference"], second["observed"])

                    run = _compare(model, ids, cache, 2, 1, 3, {0}, str)
                    self.assertEqual(run["stop"], "eos")
                    self.assertEqual(len(run["steps"]), 1)
                    with model.lm_head.register_forward_hook(change_choice):
                        run = _compare(model, ids, cache, 2, 1, 3, set(), str)
                    self.assertEqual(cache.get_seq_length(), 1)
                    self.assertEqual(run["stop"], "choice_changed")
                    self.assertEqual(len(run["steps"]), 1)
                    self.assertEqual(run["steps"][0]["observed"], 1)
                    self.assertEqual(run["steps"][0]["reference"], 0)
                    self.assertFalse(any(m._forward_hooks for m in model.modules()))
                    self.assertFalse(any(m._forward_pre_hooks for m in model.modules()))
