"""Offline preflight for the original Qwen3-8B checkpoint on one CUDA device."""

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

_WEIGHTS = "863b796013d5ea72ecce59eb0e95c4589ea7e04c469a48daccf0824b105a3f1d"


def _check_files(model: Path, files: dict) -> str:
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if len(files) != 12 or digest != _WEIGHTS:
        raise ValueError("Expected the original Qwen3-8B 12-file manifest")
    for other in ("model.safetensors", "adapter_config.json"):
        if (model / other).exists():
            raise ValueError(f"Unexpected {model / other}, use the original five shards")
    for name, info in files.items():
        path = model / name
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Missing file or wrong size: {path}")
    config = json.loads((model / "config.json").read_bytes())
    expected = {
        "model_type": "qwen3",
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected config.json {key}, expected {value}")
    if config.get("use_sliding_window", config.get("sliding_window")):
        raise ValueError("Expected full attention without a sliding window")
    return digest


def check(home: Path, manifest: dict, *, verify: bool = True) -> dict[str, str | bool]:
    """Print volatile diagnostics separately and return a stable run identity."""
    try:
        if not hasattr(hashlib, "file_digest"):
            raise RuntimeError("Use Python 3.11 or later")
        model = home / "Qwen3-8B"
        files = manifest["files"]
        digest = _check_files(model, files)
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
            USE_TF="0",
            USE_FLAX="0",
            NVIDIA_TF32_OVERRIDE="0",
        )
        import torch
        import transformers

        if transformers.__version__ != "4.57.3":
            raise RuntimeError(f"Expected Transformers 4.57.3, found {transformers.__version__}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Make exactly one CUDA GPU visible")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 support required")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        if (
            torch.backends.cuda.matmul.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"
        ):
            raise RuntimeError("Could not disable TF32")
        gpu = torch.cuda.get_device_name()
        free = torch.cuda.mem_get_info()[0] / 2**30
        print(f"{gpu} | Torch {torch.__version__} | {free:.2f} GiB free", flush=True)
        if free < 19:
            raise RuntimeError("At least 19 GiB free GPU memory required")

        from transformers import AutoTokenizer, Qwen3ForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(
            model, local_files_only=True, trust_remote_code=False
        )
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hello"}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not tokens:
            raise ValueError("Qwen3 non-thinking chat template produced no tokens")
        if verify:
            print("Checking SHA-256 of all 12 local files...", flush=True)
            for name, info in files.items():
                with (model / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                        raise ValueError(f"SHA-256 mismatch: {model / name}")
        identity = {
            "gpu": gpu,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "model": "Qwen3-8B",
            "revision": manifest["hf_revision"],
            "weights": digest,
            "tf32": False,
        }
        level = "SHA-256 verified" if verify else "sizes only"
        print(f"PREFLIGHT_OK | {Qwen3ForCausalLM.__name__} | 12 files, {level}", flush=True)
        return identity
    except Exception as exc:
        print(f"PREFLIGHT_FAILED | {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise RuntimeError(f"Preflight failed: {exc}") from exc
