"""CPU checks for the optional local intervention probe."""

import importlib.util
import json
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from kvretrace.causal_probe import _choice, _measure, probe_case

HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))


class Arguments(unittest.TestCase):
    def test_before_hf(self):
        for prompt, kwargs in (
            (" ", {}),
            ("test", {"steps": False}),
            ("test", {"steps": 0}),
            ("test", {"include_text": "yes"}),
        ):
            with self.subTest(prompt=prompt, options=kwargs), self.assertRaises(ValueError):
                probe_case(".", prompt, **kwargs)


class ToyAttention:
    """A width-sensitive V write, read on step two and four; other cells are inert."""

    config = SimpleNamespace(num_hidden_layers=1)
    change_peer = False
    change_first = False
    ignore_cache = False
    same_cache = False
    stop_patch = False
    padding_calls = 0

    def __call__(self, input_ids, past_key_values, **kwargs):
        import torch
        from transformers import DynamicCache

        cache = past_key_values if past_key_values is not None else DynamicCache()
        n, size = input_ids.shape
        i = kwargs["attention_mask"].shape[1] - 1
        k = torch.zeros(n, 1, size, 2, dtype=torch.bfloat16)
        v = k.clone()
        if n == 4 and i == 1 and not self.same_cache:
            v.fill_(1)
        cache.update(k, v, 0)
        logits = torch.zeros(n, 1, 4, dtype=torch.bfloat16)
        logits[:, 0, 0] = 1
        bit = cache.layers[0].values[:, 0, 1, 1]
        if i == 2:
            logits[:, 0, 1] = 2 if n == 4 else 0 if self.ignore_cache else bit * 2
        if i == 4:
            logits[:, 0, 1] = bit * 2
            if n == 4 and self.change_peer and not bit[0]:
                logits[1, 0, 1] = 0
        if self.stop_patch and bool(bit[0]) != (n == 4):
            if i == 3:
                logits[0, 0, 3] = 5
            if i == 4:
                # Deliberately vary both the first padding prediction and
                # the write for EOS on consecutive replays.
                self.padding_calls += 1
                logits[0, 0, 2] = self.padding_calls
                cache.layers[0].values[0, 0, -1, 0] = self.padding_calls
        if i == 1 and self.change_first and n == 4:
            logits[:, 0, 2] = 2
        return SimpleNamespace(logits=logits, past_key_values=cache)


@unittest.skipUnless(HAS_HF, "requires the HF extra")
class Interventions(unittest.TestCase):
    def measure(self, stop=(), **options):
        import torch

        model = ToyAttention()
        for k, v in options.items():
            setattr(model, k, v)
        with torch.inference_mode():
            return _measure(model, lambda h, r: r, torch.tensor([[1, 2]]), 5, set(stop))

    def test_singleton_replays_and_lag(self):
        r = self.measure()
        self.assertEqual(r["step"], 2)
        self.assertEqual(r["status"], "eligible")
        self.assertTrue(r["replicated"])
        self.assertTrue(r["both_donor_outputs"])
        self.assertEqual(
            [r[k] for k in ("layer", "part", "head", "position", "feature")], [1, "V", 0, 1, 1]
        )
        self.assertEqual(r["values"], [0.0, 1.0])
        self.assertEqual(r["words"], ["0000", "3f80"])
        self.assertEqual(r["changed_history"], 4)
        self.assertEqual(r["pair"], [0, 1])
        self.assertEqual(
            r["delay"],
            dict(first=4, lag=2, pair=[1, 0], controls=2, repeats=2, same_step_logits=True),
        )

    def test_peer_change_invalidates_claim(self):
        with self.assertRaisesRegex(ValueError, "untouched batch row"):
            self.measure(change_peer=True)

    def test_stop_retained_but_padded_logits_and_kv_excluded(self):
        row = self.measure(stop_patch=True, stop={3})
        self.assertTrue(row["replicated"])
        self.assertTrue(row["both_donor_tokens"])
        self.assertFalse(row["both_donor_outputs"])
        self.assertEqual(row["delay"]["pair"], [0, 3])
        self.assertEqual(row["reverse_first"], 3)
        self.assertEqual(row["delay"]["lag"], 1)

    def test_no_finite_runner_up(self):
        import torch
        from transformers import TopPLogitsWarper

        scores = torch.tensor([[100.0, 0.0, -1.0]])
        filtered = TopPLogitsWarper(0.95, min_tokens_to_keep=2)(None, scores)
        self.assertEqual(_choice(filtered[0], 2)["top_scores"], [100.0, 0.0])
        with self.assertRaisesRegex(ValueError, "two finite candidates"):
            _choice(torch.tensor([100.0, -torch.inf]), 2)

    def test_selection_and_misses(self):
        self.assertEqual(self.measure(stop={1})["status"], "short")
        self.assertEqual(self.measure(change_first=True)["status"], "prefill")
        self.assertEqual(self.measure(same_cache=True)["status"], "no_history")
        miss = self.measure(ignore_cache=True)
        self.assertEqual(miss["probes"], 6)
        self.assertEqual(miss["group_hits"], 0)
        self.assertNotIn("replicated", miss)
        self.assertNotIn("delay", miss)

    def test_real_local_checkpoints(self):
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

        tokenizer = Tokenizer(WordLevel({"?": 0, "private": 1, "prompt": 2}, unk_token="?"))
        tokenizer.pre_tokenizer = Whitespace()
        for cfg, cls in ((LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            with self.subTest(model=cls.__name__), TemporaryDirectory() as tmp:
                config = cfg(
                    vocab_size=3,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    max_position_embeddings=32,
                    eos_token_id=None,
                )
                model = cls(config).eval().bfloat16()
                with torch.no_grad():
                    model.lm_head.weight.zero_()
                model.save_pretrained(tmp, safe_serialization=True)
                tokenizer_fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?")
                if cls == Qwen3ForCausalLM:
                    tokenizer_fast.chat_template = "{{ messages[0]['content'] }} prompt"
                tokenizer_fast.save_pretrained(tmp)
                row, env = probe_case(tmp, "private prompt", steps=3, device="cpu")
                output = json.dumps([row, env])
                self.assertEqual(row["status"], "same")
                self.assertEqual(row["prompt_len"], 3 if cls == Qwen3ForCausalLM else 2)
                self.assertEqual(env["model"], cls.__name__)
                self.assertEqual(env["groups"], 9)
                self.assertNotIn("private", output)
                self.assertNotIn("labels", row)
                self.assertNotIn(tmp, output)
                row, _ = probe_case(tmp, "private prompt", steps=1, device="cpu", include_text=True)
                self.assertEqual(row["prompt"], "private prompt")
