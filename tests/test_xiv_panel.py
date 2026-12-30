"""Check the isolated service runner without a GPU or any real network traffic."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from experiments.xinference_vllm import panel


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root / "arbitrary-name"
        self.model.mkdir()
        for file in ("tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            (self.model / file).touch()
        self.enterContext(redirect_stdout(io.StringIO()))

    def config(self, layers, width, **extra):
        config = dict(
            architectures=["Qwen3ForCausalLM"],
            model_type="qwen3",
            num_hidden_layers=layers,
            hidden_size=width,
            **extra,
        )
        (self.model / "config.json").write_text(json.dumps(config))

    def test_local_models_and_only_probe_changes_worker(self):
        for layers, width, size, fraction in (
            (28, 1024, "0_6", 0.48),
            (36, 4096, 8, 0.86),
            (40, 5120, 14, 0.86),
        ):
            with self.subTest(size=size):
                self.config(layers, width)
                cfg = panel.model_args(self.model, panel.profile(self.model), False)
                self.assertEqual(cfg["model_size_in_billions"], size)
                self.assertEqual(cfg["gpu_memory_utilization"], fraction)
                self.assertFalse(cfg["enable_prefix_caching"] or cfg["async_scheduling"])
                probe = panel.model_args(self.model, (layers, width), True)
                self.assertEqual(probe.pop("worker_cls"), "kvr_worker.ProbeWorker")
                self.assertEqual(probe, cfg)

    def test_unexpected_checkpoint_or_missing_shard(self):
        self.config(40, 4096)
        with self.assertRaisesRegex(RuntimeError, "dense"):
            panel.profile(self.model)
        self.config(40, 5120, quantization_config={"quant_method": "awq"})
        with self.assertRaisesRegex(RuntimeError, "dense"):
            panel.profile(self.model)
        self.config(40, 5120)
        shard = "model-00002.safetensors"
        (self.model / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model.safetensors", "b": shard}})
        )
        with self.assertRaisesRegex(RuntimeError, "shards"):
            panel.profile(self.model)
        (self.model / shard).touch()
        self.assertEqual(panel.profile(self.model), (40, 5120))

    def test_preflight_only_never_starts_services_or_creates_output(self):
        out = self.root / "absent"
        with (
            patch.object(panel, "preflight", return_value=((36, 4096), "GPU", {})),
            patch.object(panel, "serve") as serve,
        ):
            self.assertEqual(panel.run(self.model, out, check_only=True), 0)
        serve.assert_not_called()
        self.assertFalse(out.exists())

    def test_experimental_14b_requires_both_total_and_free_vram(self):
        self.config(40, 5120)
        (self.root / "xinference-local").touch()
        versions = {
            "xinference": "5.1.0",
            "vllm": "0.16.0",
            "transformers": "4.57.3",
            "torch": "2.9.1+cu128",
        }
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(sys, "executable", str(self.root / "python")),
            patch.object(panel, "version", side_effect=lambda name: versions.get(name, "test")),
            patch.object(panel.subprocess, "check_output") as gpu,
        ):
            for total, free in ((24, 23), (48, 40)):
                with self.subTest(total=total, free=free):
                    gpu.return_value = json.dumps(["GPU", free * 2**30, total * 2**30]).encode()
                    with self.assertRaisesRegex(RuntimeError, "Insufficient VRAM"):
                        panel.preflight(self.model)
            gpu.return_value = json.dumps(["GPU", 47 * 2**30, 48 * 2**30]).encode()
            self.assertEqual(panel.preflight(self.model)[0], (40, 5120))

    def test_pilot_and_full_panel_require_every_round_to_match(self):
        for statuses in (
            ["matched"],
            ["matched", "matched"],
            ["different", "matched"],
            ["matched", "invalid"],
        ):
            with (
                self.subTest(statuses=statuses),
                patch.object(panel, "preflight", return_value=((36, 4096), "GPU", {})),
                patch.object(panel, "Path") as path,
                patch.object(panel, "serve", return_value=[{} for _ in statuses]) as serve,
                patch.object(panel, "verify_worker", return_value={}) as verify,
                patch.object(panel, "compare_runs", side_effect=[{"status": s} for s in statuses]),
                patch.object(panel, "save") as save,
            ):
                # Keep the permission check independent of the host filesystem.
                path.return_value.stat.return_value.st_mode = 0o700
                pilot = len(statuses) == 1
                code = panel.run(self.model, self.root, pilot=pilot)
                self.assertEqual(code, 0 if set(statuses) == {"matched"} else 3)
                self.assertEqual(
                    [call.args[3] for call in serve.call_args_list], ["control", "probe"]
                )
                for call in serve.call_args_list:
                    self.assertEqual(call.args[4], len(statuses))
                    self.assertEqual(
                        call.args[5], panel.QUESTIONS[:2] if pilot else panel.QUESTIONS
                    )
                verify.assert_called_once()
                self.assertEqual(save.call_args.args[1]["profile"], "pilot" if pilot else "panel")

    def mock_server(self):
        sock = self.enterContext(patch.object(panel.socket, "socket"))
        sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 9183)
        self.start = self.enterContext(patch.object(panel.subprocess, "Popen"))
        self.start.return_value.poll.return_value = None
        self.login = self.enterContext(patch.object(panel, "login", return_value="fake-key"))
        self.stop = self.enterContext(patch.object(panel, "stop"))
        self.post = self.enterContext(patch.object(panel, "post"))
        self.warm = self.enterContext(patch.object(panel, "ServiceClient"))
        self.inspect = self.enterContext(patch.object(panel, "inspect_service"))
        self.inspect.return_value = dict(
            total=dict(requests=48, changed=0, comparisons=36, errors=0)
        )
        self.enterContext(patch.object(panel, "render_service_html", return_value="ok"))
        (self.root / "reports").mkdir()

    def test_protocol_uses_isolated_sessions_and_opposite_round_order(self):
        self.mock_server()
        with patch.dict(
            os.environ, {"KVR_XI_VLLM": "1", "PYTHONPATH": "stale", "HF_TOKEN": "test"}
        ):
            for mode in ("control", "probe"):
                panel.serve(self.model, (36, 4096), self.root, mode, 2, panel.QUESTIONS)
                args, opts = self.start.call_args
                self.assertEqual(args[0][1:], ["--host", "127.0.0.1", "--port", "9183"])
                self.assertTrue(opts["start_new_session"])
                env = opts["env"]
                self.assertNotIn("HF_TOKEN", env)
                self.assertEqual(Path(env["XINFERENCE_HOME"]), self.root / mode / "home")
                self.assertEqual("KVR_XI_VLLM" in env, mode == "probe")
                if mode == "control":
                    self.assertNotIn("PYTHONPATH", env)
                else:
                    self.assertEqual(
                        env["PYTHONPATH"].split(os.pathsep), [str(panel.HOOK), str(panel.WORKER)]
                    )
                a, b = self.inspect.call_args_list[-2:]
                self.assertEqual(len(a.args[2]), 6)
                self.assertEqual(a.args[2], b.args[2][::-1])
                self.assertEqual(a.kwargs["concurrency"], [1, 2, 4])
                self.assertEqual(b.kwargs["concurrency"], [1, 4, 2])
                self.assertEqual(b.kwargs["max_tokens"], 64)
        self.assertEqual(self.warm.return_value.generate.call_count, 2)
        self.assertEqual(self.stop.call_count, 2)
        self.assertEqual(self.post.call_args.args[2], "DELETE")
        for report in (self.root / "reports").iterdir():
            self.assertNotIn("fake-key", report.read_text())

    def test_cleanup_on_startup_and_inference_errors(self):
        self.mock_server()
        self.login.side_effect = RuntimeError("login")
        with self.assertRaisesRegex(RuntimeError, "login"):
            panel.serve(self.model, (36, 4096), self.root, "control", 1, panel.QUESTIONS)
        self.post.assert_not_called()
        self.stop.assert_called_once_with(self.start.return_value)
        self.login.side_effect = None
        self.inspect.side_effect = RuntimeError("inspect")
        with self.assertRaisesRegex(RuntimeError, "inspect"):
            panel.serve(self.model, (36, 4096), self.root, "probe", 1, panel.QUESTIONS)
        self.assertEqual(self.post.call_args.args[2], "DELETE")
        self.assertEqual(self.stop.call_count, 2)

    def test_missing_private_records_and_export_guard(self):
        reply = dict(
            text="x",
            finish_reason="stop",
            xi_engine=dict(name="vLLM", replica=0, input_tokens=3, output_tokens=2),
        )
        report = dict(cases=[dict(reference=reply, control=reply, waves=[])])
        with (
            patch.dict(sys.modules, {"tokenizers": Mock()}),
            self.assertRaisesRegex(RuntimeError, "Incomplete"),
        ):
            panel.verify_worker(self.root, [report], self.model, 36)
        p = self.root / "result.json"
        with self.assertRaisesRegex(RuntimeError, "identifier"):
            panel.save(p, {"name": "kvr-" + "0" * 32})
        self.assertFalse(p.exists())
