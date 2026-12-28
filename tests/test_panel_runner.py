"""Offline checks for the Qwen3-8B experiment and its optional rerun script."""

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.qwen3_8b import run

HAS_HF = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers"))


class PanelFilesTests(unittest.TestCase):
    def test_custom_prompts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            item = {"id": "case01", "text": "Explain how a compass works."}
            path.write_text(json.dumps([item]), encoding="utf-8")
            self.assertEqual(run._read_prompts(path), [item])
            for bad in ([], [item, item], [{"id": "no text"}], [{"id": "", "text": "x"}]):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    run._read_prompts(path)

    def test_recorded_inputs(self):
        def original_hash(value):
            data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
            return hashlib.sha256(data).hexdigest()

        prompts = json.loads((run.DATA / "prompts.json").read_bytes())
        manifest = json.loads((run.DATA / "model-manifest.json").read_bytes())
        protocol = json.loads((run.DATA / "protocol.json").read_bytes())
        self.assertEqual(original_hash(prompts), protocol["panel_hash"])
        self.assertEqual(original_hash(manifest["files"]), protocol["model_manifest_hash"])
        self.assertEqual(len(prompts), 128)
        self.assertEqual(len({p["id"] for p in prompts}), 128)
        self.assertEqual(len({p["text"] for p in prompts}), 128)
        self.assertEqual((run.START, run.END, run.CAP), (12, 14, 64))

    def test_model_file_verification(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            files = {path.name: {"bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}}
            with self.assertRaises(ValueError):
                run._verify_model(path.parent, files)
            path.write_bytes(b"{}")
            run._verify_model(path.parent, files)
            for data in (b"[]", b"{} "):
                path.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(ValueError):
                    run._verify_model(path.parent, files)

    def test_resume_requires_intact_prefix_and_matching_settings(self):
        panel = [{"id": "one"}, {"id": "two"}]
        chain = start = run._digest(["settings", panel])
        lines = []
        for i, prompt in enumerate(panel, 1):
            row = {"index": i, "prompt": prompt["id"], "identity": True}
            chain = run._digest([chain, row])
            lines.append(json.dumps({**row, "checkpoint_sha256": chain}).encode() + b"\n")
        first, second = lines
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_bytes(first)
            self.assertEqual(
                run._resume(path, panel, start), (1, json.loads(first)["checkpoint_sha256"])
            )
            path.write_bytes(first + second)
            self.assertEqual(run._resume(path, panel, start), (2, chain))
            with self.assertRaises(ValueError):
                run._resume(path, panel, "changed-settings")
            for data in (
                second,
                first * 2,
                first[:-1],
                first[:-3],
                first.replace(b"true", b"false"),
            ):
                path.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(ValueError):
                    run._resume(path, panel, start)


@unittest.skipUnless(HAS_HF, "requires the HF extra")
class LocalPanelTests(unittest.TestCase):
    def test_policy_grid_and_first_flip_cutoff(self):
        import torch

        def path(*steps):
            logits = [torch.tensor(values, dtype=torch.float32) for values in steps]
            return [0] * 14 + [int(x.argmax()) for x in logits], logits

        clean = {"B": path([2, 2], [1, 0]), "F": path([1, 2], [1, 0])}
        pulse = {"B": path([1, 2], [1, 0]), "F": path([1, 2], [0, 1])}
        result = run._compare(clean, pulse, set())
        self.assertEqual(result["first"], {"BB": 15, "BF": 15, "FB": None, "FF": 16})
        self.assertEqual(result["pulse_change"], 16)
        self.assertEqual(result["BB_gaps"], [[0, 1, 1]])
        self.assertEqual(result["FF_gaps"], [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(result["events"]["BB"]["clean_top_count"], 2)
        self.assertEqual(result["events"]["BB"]["clean_advantage"], 0)
        self.assertEqual(result["events"]["BB"]["pulse_advantage"], 1)
        self.assertNotIn("FB", result["events"])

    def test_tiny_bf16_panel(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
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
        config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(0)
            model = Qwen3ForCausalLM(config).bfloat16().eval()
            # Force ties so both widths remain eligible even across CPU architectures.
            model.get_output_embeddings().weight.zero_()
            ids = torch.tensor([[1, 2, 3]])
            row = run.evaluate(model, ids, set(), 1, cap=17)
            early = run.evaluate(model, ids, {0}, 2, cap=17)
        self.assertTrue(row["identity"])
        self.assertEqual(row["clean_lengths"], [17, 17])
        self.assertIsNone(row["clean_change"])
        for bits in ("4", "8"):
            arm = row["arms"][bits]
            self.assertEqual(arm["status"], "eligible")
            self.assertEqual(arm["old_kv_linf"], 0)
            self.assertGreater(arm["new_kv_linf"], 0)
            self.assertEqual(arm["BB_gaps"], [[0, 0, 0]] * 3)
            self.assertEqual(arm["FF_gaps"], arm["BB_gaps"])
            self.assertEqual(arm["first"], dict.fromkeys(("BB", "BF", "FB", "FF")))
            self.assertEqual(early["arms"][bits], {"status": "clean_eos_before_pulse"})
