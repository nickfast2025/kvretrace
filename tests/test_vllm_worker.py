"""CPU fixtures for the paged-cache observer. No vLLM installation or service."""

import hashlib
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from kvretrace.xi_trace import compare_native

WORKER = Path(__file__).resolve().parents[1] / "experiments/vllm_native/kvr_worker.py"
A = "kvr-" + "a" * 32
B = "kvr-" + "b" * 32
COMPLETION = f"cmpl-{A}-0-01234567"
CHAT = f"chatcmpl-{B}-89abcdef"


class _Worker:
    def sample_tokens(self, grammar_output):
        # vLLM consumes the forward state before returning the sampled IDs.
        self.model_runner.execute_model_state = None
        return self.output


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "requires torch and NumPy",
)
class VLLMWorkerTests(unittest.TestCase):
    def setUp(self):
        import torch

        mock_modules = {
            "vllm": SimpleNamespace(__version__="0.16.0"),
            "vllm.v1.worker.gpu_worker": SimpleNamespace(Worker=_Worker),
        }
        with patch.dict(sys.modules, mock_modules):
            spec = importlib.util.spec_from_file_location("test_kvr_worker", WORKER)
            self.hook = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.hook)
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        self.enterContext(patch.dict(os.environ, KVR_VLLM_TRACE_DIR=tmp, KVR_XI_VLLM="0"))
        if not hasattr(os, "O_NOFOLLOW"):
            self.enterContext(patch.object(os, "O_NOFOLLOW", 0, create=True))

        # Non-contiguous logical [K/V, block, offset, head, component] views.
        data = torch.arange(144, device="cpu").reshape(2, 3, 2, 4, 3).to(torch.bfloat16)
        self.caches = [data.transpose(2, 3), (-data - 1).transpose(2, 3)]
        self.worker = self.hook.ProbeWorker()
        self.worker.model_runner = SimpleNamespace(
            use_async_scheduling=False,
            kv_caches=self.caches,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[object()]),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=2)),
            requests={
                COMPLETION: SimpleNamespace(prompt_token_ids=[9, 10, 11]),
                CHAT: SimpleNamespace(prompt_token_ids=[21, 22]),
            },
        )

    def sample(self, requests, starts, positions, inputs, slots, tokens):
        import torch

        runner = self.worker.model_runner
        runner.input_batch = SimpleNamespace(req_ids=requests)
        runner.query_start_loc = SimpleNamespace(np=starts)
        runner.positions = SimpleNamespace(np=positions)
        runner.input_ids = SimpleNamespace(gpu=torch.tensor(inputs, device="cpu"))
        runner.discard_request_mask = SimpleNamespace(np=[not ids for ids in tokens])
        mapping = torch.tensor(slots, device="cpu")
        runner.execute_model_state = SimpleNamespace(
            slot_mappings={"layer0": mapping, "layer1": mapping},
            scheduler_output=SimpleNamespace(total_num_scheduled_tokens=len(positions)),
            spec_decode_metadata=None,
        )
        # Return samples in the reverse of the physical request order.
        self.worker.output = SimpleNamespace(
            req_id_to_index={rid: i for i, rid in enumerate(reversed(requests))},
            sampled_token_ids=tokens[::-1],
        )
        self.assertIs(self.worker.sample_tokens(None), self.worker.output)

    def test_xinference_requires_explicit_mode_and_its_own_id_format(self):
        internal = A + "-01234567"
        self.worker.model_runner.requests[internal] = self.worker.model_runner.requests[COMPLETION]
        self.sample([internal], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
        self.assertEqual(list(self.root.iterdir()), [])
        with patch.dict(os.environ, KVR_XI_VLLM="1"):
            self.sample([COMPLETION], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
            self.assertEqual(list(self.root.iterdir()), [])
            self.sample([internal], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
        self.assertEqual(self.read(A)[0]["engine_id"], internal)

    def read(self, request):
        path = self.root / f"{request}.jsonl"
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    def expected(self, block, offset):
        import torch

        def digest(t):
            raw = t.contiguous().view(torch.uint8).numpy().tobytes()
            return hashlib.blake2b(raw, digest_size=16).hexdigest()

        return [[digest(c[k, block, offset]) for k in (0, 1)] for c in self.caches]

    def test_packed_prefill_decode_and_reordered_requests(self):
        self.sample([COMPLETION], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
        self.sample(
            [CHAT, "ordinary", COMPLETION],
            [0, 2, 3, 4],
            [0, 1, 0, 3],
            [21, 22, 92, 12],
            [8, 9, 0, 7],
            [[23], [93], [13]],
        )
        self.sample([COMPLETION, CHAT], [0, 1, 2], [4, 2], [13, 23], [0, 10], [[14], [24]])
        self.assertEqual(len(list(self.root.iterdir())), 2)
        a, b = self.read(A), self.read(B)
        self.assertEqual(a[0]["prompt_ids"], [9, 10, 11])
        self.assertNotIn("prompt_ids", a[1])
        self.assertEqual(b[0]["prompt_ids"], [21, 22])
        self.assertEqual(
            [(r["step"], r["position"], r["input_id"], r["token"]) for r in a + b],
            [(1, 2, 11, 12), (2, 3, 12, 13), (3, 4, 13, 14), (1, 1, 22, 23), (2, 2, 23, 24)],
        )
        self.assertEqual(
            [(r["batch"], r["row"], r["requests"], r["request_row"], r["query"]) for r in a + b],
            [(3, 2, 1, 0, 3), (4, 3, 3, 2, 1), (2, 0, 2, 0, 1), (4, 1, 3, 0, 2), (2, 1, 2, 1, 1)],
        )
        self.assertEqual(
            [r["kv"] for r in a + b],
            [self.expected(*p) for p in [(1, 2), (1, 3), (0, 0), (2, 1), (2, 2)]],
        )

    def test_single_v_component_changes_only_one_fingerprint(self):
        def snapshot():
            return self.hook.fingerprints(self.caches, [7, 9])

        before = snapshot()
        self.caches[0][0, 1, 2, 0, 0] += 1  # A different slot in the same page.
        self.assertEqual(snapshot(), before)
        self.caches[1][1, 1, 3, 1, 2] += 1
        after = snapshot()
        self.assertEqual(before[1], after[1])
        self.assertEqual(before[0][0], after[0][0])
        self.assertEqual(before[0][1][0], after[0][1][0])
        self.assertNotEqual(before[0][1][1], after[0][1][1])
        first = {"row": 2, "batch": 3, "kv": before[1]}
        second = {"row": 0, "batch": 1, "kv": before[0]}
        x = {"ids": [12, 13], "dtype": "torch.bfloat16", "steps": [first, second]}
        y = {**x, "steps": [first, {**second, "kv": after[0]}]}
        hit = compare_native(x, y, None, False)["first_kv"]
        self.assertEqual((hit["step"], hit["layer"], hit["parts"]), (2, 2, ["V"]))

    def test_invalid_or_aliased_slots_must_not_produce_evidence(self):
        runner = self.worker.model_runner
        for s in (-1, 12, 9):
            self.worker = self.hook.ProbeWorker()
            self.worker.model_runner = runner
            with self.subTest(slot=s), self.assertLogs(self.hook._LOG, "WARNING"):
                self.sample(
                    [CHAT, COMPLETION],
                    [0, 2, 5],
                    [0, 1, 0, 1, 2],
                    [21, 22, 9, 10, 11],
                    [8, 9, 4, 5, s],
                    [[23], [12]],
                )
            self.assertFalse(list(self.root.iterdir()))

    def test_bad_second_prompt_does_not_publish_first_row(self):
        with self.assertLogs(self.hook._LOG, "WARNING"):
            self.sample(
                [CHAT, COMPLETION],
                [0, 2, 5],
                [0, 1, 0, 1, 2],
                [21, 22, 9, 10, 99],
                [8, 9, 4, 5, 6],
                [[23], [12]],
            )
        self.assertFalse(list(self.root.iterdir()))

    def test_failed_append_disables_observer_once_without_leaking_details(self):
        internal = A + "-01234567"
        self.worker.model_runner.requests[internal] = self.worker.model_runner.requests[COMPLETION]
        failure = OSError(28, "private disk failure", str(self.root / (A + ".jsonl")))
        with patch.dict(os.environ, KVR_XI_VLLM="1"):
            self.sample([internal], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
            before = self.read(A)
            with (
                self.assertLogs(self.hook._LOG, "WARNING") as events,
                patch.object(self.hook, "record", wraps=self.hook.record) as record,
            ):
                with patch.object(os, "open", side_effect=failure):
                    self.sample([internal], [0, 1], [3], [12], [7], [[13]])
                self.sample([internal], [0, 1], [4], [13], [8], [[14]])
                record.assert_called_once()
        self.assertEqual(self.read(A), before)
        self.assertEqual(len(events.records), 1)
        self.assertIsNone(events.records[0].exc_info)
        for private in (str(self.root), A, "private disk failure"):
            self.assertNotIn(private, events.output[0])

    def test_colliding_file_never_receives_later_steps(self):
        path = self.root / (A + ".jsonl")
        path.write_bytes(b"previous run\n")
        with self.assertLogs(self.hook._LOG, "WARNING"):
            self.sample([COMPLETION], [0, 3], [0, 1, 2], [9, 10, 11], [4, 5, 6], [[12]])
            self.sample([COMPLETION], [0, 1], [3], [12], [7], [[13]])
        self.assertEqual(path.read_bytes(), b"previous run\n")

    def test_original_engine_errors_propagate_even_after_observer_failure(self):
        failure = RuntimeError("engine error")
        with (
            patch.object(_Worker, "sample_tokens", side_effect=failure),
            patch.object(self.hook, "record") as record,
        ):
            for disabled in (False, True):
                self.worker._kvr_recording_failed = disabled
                self.worker.model_runner.execute_model_state = object()
                with self.assertRaises(RuntimeError) as raised:
                    self.worker.sample_tokens(None)
                self.assertIs(raised.exception, failure)
            record.assert_not_called()

    def test_unsupported_worker_still_fails_at_startup(self):
        self.worker.vllm_config = SimpleNamespace()
        with patch.object(self.hook.vllm, "__version__", "0.15.0"), self.assertRaises(RuntimeError):
            self.worker.load_model()

    def test_discarded_prefill_and_untagged_requests_are_ignored(self):
        self.sample([CHAT], [0, 1], [0], [21], [8], [[]])
        self.sample([COMPLETION + "-other"], [0, 1], [0], [9], [4], [[10]])
        self.assertFalse(list(self.root.iterdir()))
