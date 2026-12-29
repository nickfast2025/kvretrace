"""Offline Xinference 5.1.0 control. Run as a script with the P0 sitecustomize hook."""

import argparse
import json
import os
import uuid
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from run import CASES, PREFIX, digest, require, verify


def load_model(path):
    require((path / "config.json").is_file(), "expected local Qwen3-0.6B weights")
    uid = "kvretrace-qwen3"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", XINFERENCE_MODEL_UID=uid)
    from xinference.model.llm import _ensure_model_metadata, match_llm
    from xinference.model.llm.transformers.core import PytorchChatModel

    _ensure_model_metadata()
    family = match_llm("qwen3", "pytorch", "0_6", "none", model_path=str(path))
    require(family is not None, "missing packaged Qwen3 metadata")
    config = dict(
        trust_remote_code=False, enable_thinking=False, torch_dtype="bfloat16", max_num_seqs=16
    )
    model = PytorchChatModel(uid, family, str(path), config)
    model.load()
    return model


def final_kv(cache, width, prompt_len, cap):
    """Read all prediction positions after generation, without adding a forward hook."""
    import torch

    columns = [t for layer in cache.layers for t in (layer.keys, layer.values)]
    shape = (width, 8, prompt_len + cap, 128)
    require(len(columns) == 56, "expected 28 cache layers")
    require(all(t.shape == shape and t.dtype == torch.bfloat16 for t in columns), "cache layout")
    # Last prompt position predicts token 1. The final alignment forward predicts padding.
    data = torch.stack([t[:, :, prompt_len - 1 : -1] for t in columns], dim=1)
    return data.permute(0, 3, 1, 2, 4).contiguous().view(torch.uint8).cpu().numpy()


def batch(model, case, tag, folder):
    from xinference.model.scheduler.request import InferenceRequest

    width, cap, prompt = CASES[case]
    reqs = []
    for _ in range(width):
        rid = PREFIX[tag] + uuid.uuid4().hex
        cfg = dict(request_id=rid, stream=False, n=1, temperature=0, max_tokens=cap)
        reqs.append(InferenceRequest([dict(role="user", content=prompt)], None, True, "chat", cfg))

    # Native legacy schedule: one prefill and chunks of 16 decode rounds.
    for decoded in range(16, cap + 1, 16):
        model.batch_inference(reqs)
        for req in reqs:
            require(not req.aborted and req.error_msg is None, "interrupted request")
            require(req.stopped == (decoded == cap), "unexpected retirement")
            require(len(req.new_tokens) == decoded + 1, "physical decode length")
            require(req.visible_new_tokens_count == min(decoded + 1, cap), "visible length")
            require(req.kv_cache is reqs[0].kv_cache, "split cache")
        prompt_len = len(reqs[0].prompt_tokens)
        require(
            reqs[0].kv_cache.layers[0].keys.shape == (width, 8, prompt_len + decoded, 128),
            "physical batch changed",
        )

    kv = final_kv(reqs[0].kv_cache, width, prompt_len, cap)
    replies = []
    for row, req in enumerate(reqs):
        req.kv_cache = None
        item = verify(json.dumps(req.completion[0]), folder, req.request_id, tag)
        require(item["tokens"] == cap and item["finish"] == "length", "early stop")
        ids_hash = digest(json.dumps(req.new_tokens[:cap]))
        prompt_hash = digest(json.dumps(req.prompt_tokens))
        if tag in ("L", "F"):
            require(item["shapes"] == [[1, width, row]], "row moved")
            require(
                item["ids_hash"] == ids_hash and item["prompt_hash"] == prompt_hash, "trace IDs"
            )
        if tag == "F":
            trace = json.loads((folder / f"{req.request_id}.json").read_bytes())
            for data, step in zip(kv[row], trace["steps"], strict=True):
                expected = [h for pair in step["kv"] for h in pair]
                require([sha256(t).hexdigest()[:32] for t in data] == expected, "trace KV mismatch")
        item.update(ids_hash=ids_hash, prompt_hash=prompt_hash, kv_hash=sha256(kv[row]).hexdigest())
        replies.append(item)
    return replies


def run(path, output, rounds):
    require(rounds > 0 and os.environ.get("KVR_XI_P0") == "1", "need positive rounds and P0")
    folder = Path(os.environ["KVR_XI_TRACE_DIR"])
    model = load_model(path.resolve())
    from xinference.model.llm.transformers import utils

    wrapped = utils._batch_inference_one_step_internal
    require(Path(wrapped.__code__.co_filename).name == "kvretr_hook.py", "P0 hook missing")
    order = ("stock", "A", "L", "F")
    baseline = {}
    with output.open("x", encoding="utf-8") as out:
        for i in range(rounds):
            cases = ("solo", "four", "burst")
            for case in cases if i % 2 == 0 else reversed(cases):
                for tag in order if i % 2 == 0 else reversed(order):
                    # Remove only the observer, preserving Xinference's inference_mode decorator.
                    fn = wrapped.__wrapped__ if tag == "stock" else wrapped
                    with patch.object(utils, "_batch_inference_one_step_internal", fn):
                        replies = batch(model, case, tag, folder)
                    ref = baseline.setdefault(case, replies)
                    pairs = list(zip(ref, replies, strict=True))
                    require(
                        all(
                            r["prompt_hash"] == baseline["solo"][0]["prompt_hash"] for r in replies
                        ),
                        "prompt changed",
                    )
                    matches = {
                        key: all(a[key] == b[key] for a, b in pairs)
                        for key in ("ids_hash", "text", "tokens", "kv_hash")
                    }
                    record = dict(
                        block=i + 1,
                        case=case,
                        tag=tag,
                        width=len(replies),
                        replies=replies,
                        matches_first_stock=matches,
                    )
                    print(json.dumps(record, separators=(",", ":")), file=out, flush=True)
                    print(i + 1, case, tag, matches, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    run(args.model_path, args.output, args.rounds)
