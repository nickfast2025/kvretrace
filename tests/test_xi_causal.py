"""Small offline checks of the Xinference intervention tools. No weights required."""

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.xinference_native.p2 import audit, causal

with patch.dict(sys.modules, {"causal": causal}):
    from experiments.xinference_native.p2 import scan, spot


class IndexTests(unittest.TestCase):
    def test_previous_reference_requires_every_peer(self):
        fields = dict(prompt_hash="p", ids_hash="i", kv_hash="k")
        arms = {(width, "base"): fields for width in (1, 4)}
        rows = [
            dict(
                block=1,
                tag="stock",
                width=w,
                case=name,
                replies=[dict(tokens=112, **fields) for _ in range(w)],
            )
            for w, name in causal.WIDTHS.items()
        ]
        audit.check_reference(rows, arms)
        rows[1]["replies"][-1]["kv_hash"] = "bad"
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            audit.check_reference(rows, arms)
        rows[1]["replies"].pop()
        with self.assertRaisesRegex(ValueError, "reference batch"):
            audit.check_reference(rows, arms)

    def test_history_ends_before_current_forward(self):
        self.assertEqual(causal.band("history", 20), (99, slice(0, 56), slice(0, 117)))
        self.assertEqual(causal.band("generated", 20)[2], slice(20, 117))
        self.assertEqual(causal.band("prompt", 20)[2], slice(0, 20))
        self.assertEqual(causal.band("early_pair", 20), (3, slice(2, 4), slice(20, 21)))
        self.assertEqual(causal.band("early_key", 20)[1], slice(2, 3))
        self.assertEqual(causal.band("early_value", 20)[1], slice(3, 4))

    def test_unique_screen(self):
        columns = [tuple(x["cols"]) for x in scan.selectors()]
        self.assertEqual(len(set(columns)), 87)
        self.assertEqual(len(columns), 87)
        self.assertEqual([c[0] for c in columns if len(c) == 1], list(range(56)))

    def test_stop_on_unmatched_lengths(self):
        self.assertIsNone(causal.difference([2], [2]))
        self.assertEqual(causal.difference([3, 4], [3, 2]), 2)
        with self.assertRaises(ValueError):
            causal.difference([3], [3, 4])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class PatchTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.base = torch.zeros(4, 1, 117, 24, dtype=torch.bfloat16)
        self.donor = self.base.clone()
        self.donor[spot.COORD] = 0.28125

    def batch(self, n):
        tensors = self.base[:, :, :n].unsqueeze(1).repeat(1, 4, 1, 1, 1)
        c = SimpleNamespace(
            layers=[SimpleNamespace(keys=tensors[i], values=tensors[i + 1]) for i in (0, 2)]
        )
        return tensors, c

    def test_frozen_copy_and_rollback(self):
        for action in ("late", "early", "undo", "self"):
            tensors, cache = self.batch(24 if action == "early" else 117)
            info = spot.swap(causal.columns(cache), self.base, self.donor, action)
            self.assertEqual(info["net_words"], int(action in ("late", "early")))
            self.assertEqual(self.torch.count_nonzero(tensors[:, 1:]).item(), 0)
            self.assertEqual(self.torch.count_nonzero(tensors).item(), info["net_words"])

    def test_signed_zero_is_not_a_bitwise_match(self):
        tensors, cache = self.batch(24)
        tensors[0, 0, 0, 1, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "pre-write"):
            spot.swap(causal.columns(cache), self.base, self.donor, "late")

    def test_early_key_patch_does_not_touch_value_or_peers(self):
        tensors, cache = self.batch(21)
        info = causal.transplant(cache, self.base, self.base + 1, "early_key", 20)
        self.assertEqual(info["changed_values"], 24)
        self.assertEqual(tensors[2, 0, 0, 20].sum().item(), 24)
        self.assertEqual(tensors.sum().item(), 24)

    def test_sparse_write_checks_index_and_preserves_other_rows(self):
        tensors, cache = self.batch(117)
        target = dict(prompt=list(range(20)), kv=self.base)
        donor = dict(kv=self.donor)
        args = dict(past_key_values=cache)
        with self.assertRaisesRegex(ValueError, "difference index"):
            scan.write(args, target, donor, dict(cols=[3], range=[0, 2]))
        self.assertEqual(scan.write(args, target, donor, dict(cols=[3], range=[0, 1])), 1)
        self.assertTrue(self.torch.equal(tensors[:, 0], self.donor))
        self.assertFalse(tensors[:, 1:].any().item())
