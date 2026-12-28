"""Rerun the Qwen3-8B panel offline on one BF16-capable CUDA device."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from kvretrace import first_difference
from kvretrace.core import _label
from kvretrace.hf import _Branch, _check_boundary, _fork, _restore

DATA = Path(__file__).resolve().parent / "data"
START, END, CAP = 12, 14, 64
POLICIES = ("B", "F")  # Native BF16 head, FP32 projection of BF16 states and weights.


def _fork_branch(branch, bits=16):
    return _Branch(branch.ids.copy(), _fork(branch.cache, bits))


def _event(clean, pulse, a, b):
    """Compare the two actual winners at their first disagreement."""
    c, p = clean.topk(2).values, pulse.topk(2).values
    return {
        "clean_margin": (c[0] - c[1]).item(),
        "pulse_margin": (p[0] - p[1]).item(),
        "clean_top_count": int((clean == c[0]).sum()),
        "pulse_top_count": int((pulse == p[0]).sum()),
        "linf": (clean - pulse).abs().max().item(),
        "clean_advantage": (clean[a] - clean[b]).item(),
        "pulse_advantage": (pulse[b] - pulse[a]).item(),
    }


def _path_stats(paths, eos, name):
    return {
        f"{name}_change": first_difference(paths["B"][0], paths["F"][0]),
        f"{name}_lengths": [len(paths[m][0]) for m in POLICIES],
        f"{name}_eos": [paths[m][0][-1] in eos for m in POLICIES],
    }


def _compare(clean, pulse, eos):
    import torch

    result = {"first": {}, "events": {}, **_path_stats(pulse, eos, "pulse")}
    for left in POLICIES:
        for right in POLICIES:
            key = left + right
            a, x = clean[left]
            b, y = pulse[right]
            step = first_difference(a, b)
            result["first"][key] = step
            if step is not None:
                if not END < step <= min(len(a), len(b)):
                    raise RuntimeError("Expected two active paths at the first disagreement")
                i = step - END - 1
                result["events"][key] = _event(x[i], y[i], a[step - 1], b[step - 1])
            if left == right:
                # Logit comparisons end at the first flip, inclusive.
                count = (step or len(a)) - END
                gaps = []
                for c, p in zip(x[:count], y[:count], strict=True):
                    tc, tp = c.topk(2).values, p.topk(2).values
                    gaps.append(torch.stack([tc[0] - tc[1], tp[0] - tp[1], (c - p).abs().max()]))
                result[key + "_gaps"] = torch.stack(gaps).tolist()
    return result


def evaluate(model, prompt_ids, eos, index, cap=CAP, *, weight=None):
    """Evaluate one raw prompt under torch.inference_mode(). Return no token IDs."""
    import torch
    from torch.nn.functional import linear

    if cap <= END or prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
        raise ValueError("Expected one nonempty prompt and at least one post-restore step")
    if prompt_ids.shape[1] + cap > model.config.max_position_embeddings:
        raise ValueError("Requested length exceeds model context")
    head = model.get_output_embeddings()
    if head.bias is not None or head.weight.dtype != torch.bfloat16:
        raise ValueError("Expected a bias-free BF16 output head")
    if weight is None:
        weight = head.weight.detach().float()

    hidden = None

    def capture(module, inputs, output):
        nonlocal hidden
        if inputs[0].dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
            raise RuntimeError("Expected BF16 states and native logits")
        if output.shape[:2] != (1, 1):
            raise RuntimeError("Expected one output vector per decision")
        hidden = inputs[0][0, -1].detach().clone(), output[0, -1].detach()

    def advance(branch, stop, policy="B"):
        nonlocal hidden
        scores = []
        while len(branch.ids) < stop and (not branch.ids or branch.ids[-1] not in eos):
            ids = prompt_ids if not branch.ids else prompt_ids.new_tensor([[branch.ids[-1]]])
            hidden = None
            out = model(
                input_ids=ids, past_key_values=branch.cache, use_cache=True, logits_to_keep=1
            )
            branch.cache = out.past_key_values
            logits = out.logits[0, -1]
            if hidden is None or not torch.equal(logits, hidden[1]):
                raise RuntimeError("Head hook disagrees with model logits")
            if policy == "F" and len(branch.ids) >= END:
                with torch.autocast(device_type=ids.device.type, enabled=False):
                    logits = linear(hidden[0].float().view(1, -1), weight)[0]
                if logits.dtype != torch.float32:
                    raise RuntimeError("Expected an FP32 projection")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite next-token scores")
            branch.ids.append(int(logits.argmax().item()))
            if len(branch.ids) > END:
                scores.append(logits.float())
        return branch.ids, scores

    with head.register_forward_hook(capture):
        return _evaluate_paths(advance, prompt_ids.shape[1], eos, index, cap)


def _evaluate_paths(advance, length, eos, index, cap):
    row = {"index": index, "input_tokens": length, "arms": {}}
    root = _Branch()
    advance(root, START)
    if root.ids[-1] in eos:
        row["arms"] = {b: {"status": "clean_eos_before_pulse"} for b in ("4", "8")}
        return row

    # The twelfth choice has not yet entered the cache.
    width = length + START - 1
    if root.cache.get_seq_length() != width:
        raise RuntimeError("Unexpected prefix length")
    base = _fork_branch(root)
    advance(base, END)
    if base.ids[-1] in eos:
        row["arms"] = {b: {"status": "clean_eos_during_pulse"} for b in ("4", "8")}
        return row
    if base.cache.get_seq_length() != width + END - START:
        raise RuntimeError("Unexpected number of new KV writes")

    order = POLICIES if index % 2 else POLICIES[::-1]
    clean = {m: advance(_fork_branch(base), cap, m) for m in order}
    row.update(_path_stats(clean, eos, "clean"))

    # Repeat the prefix from scratch, then check both continuations in reverse order.
    identity = _Branch()
    advance(identity, END)
    if (
        identity.ids != base.ids
        or _check_boundary(base.cache, identity.cache, width)["new_kv_linf"]
    ):
        raise RuntimeError("Clean prefix failed the identity check")
    for m in reversed(order):
        if advance(_fork_branch(identity), cap, m)[0] != clean[m][0]:
            raise RuntimeError("Unstable clean generation")
    row["identity"] = True
    del identity

    for bits in (4, 8) if index % 4 in (0, 1) else (8, 4):
        pulse = _fork_branch(root, bits)
        advance(pulse, END)
        step = first_difference(base.ids, pulse.ids)
        if step is not None:
            row["arms"][str(bits)] = {"status": "early_flip", "step": step}
            continue
        if pulse.cache.get_seq_length() != base.cache.get_seq_length():
            raise RuntimeError("Mismatched cache lengths")
        _restore(pulse.cache, base.cache, width)
        boundary = _check_boundary(base.cache, pulse.cache, width)

        # Only the auxiliary control replaces the two new writes as well.
        repaired = _fork_branch(pulse)
        _restore(repaired.cache, base.cache, width + END - START)
        if _check_boundary(base.cache, repaired.cache, width)["new_kv_linf"]:
            raise RuntimeError("Full KV repair failed")
        del repaired

        modes = order if bits == 4 else order[::-1]
        trial = {m: advance(_fork_branch(pulse), cap, m) for m in modes}
        row["arms"][str(bits)] = {"status": "eligible", **boundary, **_compare(clean, trial, eos)}
        del trial, pulse
    return row


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _resume(path, panel, chain):
    """Reject truncated, reordered or changed rows and mismatched settings."""
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at row {count}")
            checksum = row.pop("checkpoint_sha256", None)
            chain = _digest([chain, row])
            if (
                not line.endswith(b"\n")
                or count > len(panel)
                or row.get("index") != count
                or row.get("prompt") != panel[count - 1]["id"]
                or checksum != chain
            ):
                raise ValueError(f"Invalid checkpoint or changed environment at row {count}")
    return count, chain


def _verify_model(folder, files):
    # Don't let a different single-file checkpoint override the verified shards.
    if (folder / "model.safetensors").exists() or (folder / "adapter_config.json").exists():
        raise ValueError("Expected the original sharded checkpoint without an adapter")
    for name, info in files.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Missing or incorrect model file: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Model checksum mismatch: {name}")


def _read_prompts(path):
    prompts = json.loads(path.read_bytes())
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Expected a nonempty JSON array of prompts")
    seen = set()
    for item in prompts:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("text"), str)
            or not item["text"].strip()
        ):
            raise ValueError("Each prompt must have an id and nonempty text")
        name = _label(item.get("id"), "id")
        if name in seen:
            raise ValueError("Duplicate prompt id")
        seen.add(name)
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3-8B directory")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--prompts", type=Path, help="Local JSON array of {id, text} objects")
    parser.add_argument("--limit", type=int, help="Target total prompts (default: all)")
    parser.add_argument("--resume", action="store_true", help="Verify and extend an existing run")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must be a local directory")
    try:
        panel = _read_prompts(args.prompts or DATA / "prompts.json")
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if args.limit is None:
        args.limit = len(panel)
    if not 1 <= args.limit <= len(panel):
        parser.error(f"--limit must be between 1 and {len(panel)}")
    if args.resume and not args.output.is_file():
        parser.error("--resume requires an existing JSONL file")
    if not args.resume and args.output.exists():
        parser.error("Output exists. Choose a new file or use --resume")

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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if transformers.__version__ != "4.57.3":
        parser.error("Install transformers==4.57.3")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA device is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        parser.error("Could not disable TF32")

    manifest = json.loads((DATA / "model-manifest.json").read_bytes())
    chain = _digest(
        [
            panel,
            manifest,
            START,
            END,
            CAP,
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_name(),
            transformers.__version__,
        ]
    )
    start = 0
    if args.resume:
        start, chain = _resume(args.output, panel, chain)
        if start >= args.limit:
            print(f"Already completed {start} prompts")
            return
    if torch.cuda.mem_get_info()[0] / 2**30 < 19.5:
        parser.error("The BF16 model and FP32 head require at least 19.5 GiB free GPU memory")
    _verify_model(args.model, manifest["files"])
    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            use_safetensors=True,
            attn_implementation="eager",
            **opts,
        )
        .to("cuda")
        .eval()
    )
    if model.config.model_type != "qwen3" or getattr(model.config, "sliding_window", None):
        parser.error("Expected full-attention Qwen3")
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tokenizer.eos_token_id
    eos = set(stop if isinstance(stop, (list, tuple)) else [stop])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), args.output.open("ab" if args.resume else "xb") as output:
        weight = model.get_output_embeddings().weight.detach().float()
        for i in range(start, args.limit):
            prompt = panel[i]
            began = time.perf_counter()
            ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
            row = evaluate(model, ids, eos, i + 1, weight=weight)
            row.update(
                prompt=prompt["id"],
                seconds=round(time.perf_counter() - began, 3),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
            )
            chain = row["checkpoint_sha256"] = _digest([chain, row])
            output.write(json.dumps(row, allow_nan=False).encode() + b"\n")
            output.flush()
            os.fsync(output.fileno())
            print(f"[{i + 1}/{args.limit}] {prompt['id']}", flush=True)


if __name__ == "__main__":
    main()
