"""Local Xinference/vLLM terminal receipts. No imports of the real engines."""

import hashlib
import importlib.util
import json
import os
import runpy
import stat
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

HOOK = Path(__file__).resolve().parents[1] / "experiments/xinference_vllm/hook"
TAG = "kvr-" + "a" * 32
ENGINE = TAG + "-012345ab"
TARGET = "vllm.v1.engine.output_processor"


@unittest.skipUnless(os.name == "posix", "vLLM sidecars require POSIX permissions")
class XivHookTests(unittest.TestCase):
    def setUp(self):
        class RequestState:
            def _new_request_output(self, value):
                if isinstance(value, Exception):
                    raise value
                return value

        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.base / "trace"
        self.root.mkdir(mode=0o700)
        self.path = self.root / (TAG + ".output.json")
        self.enterContext(
            patch.dict(os.environ, KVR_XI_VLLM="1", KVR_VLLM_TRACE_DIR=str(self.root))
        )
        self.vllm = SimpleNamespace(__version__="0.16.0")
        self.enterContext(patch.dict(sys.modules, {"vllm": self.vllm}))
        spec = importlib.util.spec_from_file_location("kvr_xiv_hook", HOOK / "kvr_xiv_hook.py")
        self.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hook)
        self.module = SimpleNamespace(RequestState=RequestState)
        self.state = RequestState()
        self.state.request_id = ENGINE
        self.state.external_req_id = TAG
        self.state.n = 1
        self.state.request_index = 0
        self.state.output_kind = SimpleNamespace(name="CUMULATIVE")
        self.choice = SimpleNamespace(
            index=0,
            text="  私有文本\n",
            token_ids=[40, 151645],
            finish_reason="stop",
            stop_reason=None,
        )
        self.output = SimpleNamespace(
            request_id=TAG, finished=True, prompt_token_ids=[1, 2], outputs=[self.choice]
        )

    def invoke(self):
        self.assertIs(self.state._new_request_output(value=self.output), self.output)

    def test_exact_schema_full_text_hash_and_hidden_stop_token(self):
        self.hook.install(self.module)
        wrapped = self.module.RequestState._new_request_output
        self.hook.install(self.module)
        self.assertIs(self.module.RequestState._new_request_output, wrapped)
        self.output.finished = False
        self.invoke()
        self.assertFalse(self.path.exists())
        self.output.finished = True
        for finish, stop in (("stop", None), ("stop", 151645), ("length", None)):
            with self.subTest(finish=finish, stop=stop):
                self.choice.finish_reason, self.choice.stop_reason = finish, stop
                self.invoke()
                self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
                self.assertEqual(
                    json.loads(self.path.read_bytes()),
                    {
                        "schema": "kvretrace.xiv.v1",
                        "engine_id": ENGINE,
                        "request_id": TAG,
                        "prompt_ids": [1, 2],
                        "ids": [40, 151645],
                        "text_sha256": hashlib.sha256(self.choice.text.encode()).hexdigest(),
                        "finish_reason": finish,
                        "stop_reason": stop,
                    },
                )
                self.path.unlink()

    def test_untagged_malformed_or_unsuccessful_outputs_are_ignored(self):
        self.hook.install(self.module)
        for target, key, values in (
            (self.state, "external_req_id", ["ordinary", TAG + "x", TAG.upper()]),
            (self.state, "request_id", [TAG, ENGINE + "0", "chatcmpl-" + ENGINE, ENGINE.upper()]),
            (self.state, "n", [True, 2, None]),
            (self.state, "request_index", [False, 1]),
            (self.state.output_kind, "name", ["DELTA", "FINAL_ONLY"]),
            (self.output, "request_id", ["kvr-" + "b" * 32]),
            (self.output, "prompt_token_ids", [None, [], [False], [1.5]]),
            (self.output, "outputs", [[], [self.choice, self.choice]]),
            (self.choice, "index", [False, 1]),
            (self.choice, "finish_reason", ["error", "abort", None]),
            (self.choice, "stop_reason", ["stop string", True, 5]),
            (self.choice, "token_ids", [[], [-1], [True], ["1"]]),
        ):
            for value in values:
                with self.subTest(key=key, value=value), patch.object(target, key, value):
                    self.invoke()
                    self.assertFalse(list(self.root.iterdir()))

    def test_install_requires_opt_in_correct_version_and_private_directory(self):
        original = self.module.RequestState._new_request_output
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        public = self.base / "public"
        public.mkdir()
        public.chmod(0o755)
        for gate in (
            patch.dict(os.environ, KVR_XI_VLLM="0"),
            patch.object(self.vllm, "__version__", "0.16.1"),
            patch.dict(os.environ, KVR_VLLM_TRACE_DIR="relative"),
            patch.dict(os.environ, KVR_VLLM_TRACE_DIR=str(public)),
            patch.dict(os.environ, KVR_VLLM_TRACE_DIR=str(alias)),
            patch.object(os, "getuid", return_value=os.getuid() + 1),
        ):
            with gate:
                self.hook.install(self.module)
                self.assertIs(self.module.RequestState._new_request_output, original)

    def test_disabling_or_retargeting_an_installed_hook_stops_capture(self):
        self.hook.install(self.module)
        with patch.dict(os.environ, KVR_XI_VLLM="0"):
            self.invoke()
        with patch.dict(os.environ):
            del os.environ["KVR_VLLM_TRACE_DIR"]
            self.invoke()
        with patch.dict(os.environ, KVR_VLLM_TRACE_DIR=str(self.base)):
            self.invoke()
        self.assertFalse(self.path.exists())
        self.assertFalse((self.base / self.path.name).exists())

    def test_exclusive_receipt_rechecks_directory_at_write(self):
        self.hook.install(self.module)
        self.path.write_bytes(b"earlier receipt")
        self.invoke()
        self.assertEqual(self.path.read_bytes(), b"earlier receipt")
        self.path.unlink()
        target = self.base / "other"
        self.path.symlink_to(target)
        self.invoke()
        self.assertFalse(target.exists())
        self.path.unlink()
        self.root.chmod(0o755)
        self.invoke()
        self.assertFalse(self.path.exists())
        self.root.rename(self.base / "old")
        self.root.mkdir(mode=0o700)
        self.invoke()
        self.assertFalse(self.path.exists())

    def test_only_observer_errors_are_suppressed(self):
        self.hook.install(self.module)
        with patch.object(self.hook, "_publish", side_effect=OSError("disk full")) as publish:
            self.invoke()
            publish.assert_called_once()
        engine_error = RuntimeError("engine failed")
        with self.assertRaises(RuntimeError) as raised:
            self.state._new_request_output(engine_error)
        self.assertIs(raised.exception, engine_error)

    def test_sitecustomize_wraps_only_the_target_on_import(self):
        self.enterContext(patch.object(sys, "meta_path", sys.meta_path.copy()))
        sys.modules["kvr_xiv_hook"] = self.hook
        sys.modules["vllm.v1.engine"] = SimpleNamespace(__path__=[str(self.base)], __spec__=None)
        sys.modules.pop(TARGET, None)
        (self.base / "output_processor.py").write_text(
            "class RequestState:\n    def _new_request_output(self, value): return value\n",
            encoding="utf-8",
        )
        runpy.run_path(str(HOOK / "sitecustomize.py"))
        self.assertNotIn(TARGET, sys.modules)
        module = importlib.import_module(TARGET)
        self.assertTrue(module.RequestState._new_request_output._kvr_xiv)
