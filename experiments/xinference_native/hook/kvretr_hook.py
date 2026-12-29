"""Local probe for Qwen3 full-attention caches in Xinference 5.1.0."""

import json
import os
import re
import stat
import tempfile
from functools import wraps
from hashlib import sha256
from pathlib import Path
from weakref import WeakKeyDictionary

_TEST_ID = re.compile(r"kvr-[0-9a-f]{32}")
_LIGHT_ID = re.compile(r"kvl-[0-9a-f]{32}")


def _capture(reqs, cache, *, mixed_light=False):
    """Read the last real input position of rows about to sample a token."""
    rows = []
    for row, req in enumerate(reqs):
        rid = req.request_id
        if req.stopped or req.stream or not isinstance(rid, str) or not _TEST_ID.fullmatch(rid):
            continue
        rows.append((row, req, len(req.new_tokens)))
    if not rows:
        return []

    import torch

    # Cache and prompt padding are both on the left. Copy only the rightmost
    # column, before the next forward reuses the dense cache.
    with torch.inference_mode():
        columns = [t for layer in cache.layers for t in (layer.keys, layer.values)]
        dtype = columns[0].dtype
        if any(t.ndim != 4 or t.shape[0] != len(reqs) or t.dtype != dtype for t in columns):
            return []
        if mixed_light:
            # In mixed batches never pack K/V from control or light rows.
            packed = torch.stack(
                [t[row, :, -1, :] for row, _, _ in rows for t in columns]
            ).unflatten(0, (len(rows), len(columns)))
        else:
            packed = torch.stack([t[:, :, -1, :] for t in columns], dim=1)
            if len(rows) < len(reqs):
                packed = packed[[row for row, _, _ in rows]]
        # One device-to-host copy. The byte view preserves bfloat16 bit patterns.
        raw = packed.contiguous().view(torch.uint8).cpu().numpy()

    captured = []
    for (row, req, index), data in zip(rows, raw, strict=True):
        digests = [sha256(column).hexdigest()[:32] for column in data]
        kv = [[digests[i], digests[i + 1]] for i in range(0, len(digests), 2)]
        step = {"batch": len(reqs), "row": row, "kv": kv}
        captured.append((req, index, str(dtype), step))
    return captured


def _capture_light(reqs, out, light):
    """Observe output dimensions only, preserving untracked and filler row offsets."""
    batch = out.logits.shape[0]
    if batch != len(reqs):
        return []
    return [
        (req, len(req.new_tokens), None, {"batch": batch, "row": row})
        for row, req in enumerate(reqs)
        if id(req) in light and not req.stopped
    ]


def _publish(directory, tokenizer, req, dtype, steps):
    rid = req.request_id
    light = dtype is None
    if req.stream or not (_LIGHT_ID if light else _TEST_ID).fullmatch(rid):
        return
    count = req.completion[0]["usage"]["completion_tokens"]
    # Discard both the terminal stop token and the legacy 16-round padding.
    if not 0 < count <= len(steps) <= len(req.new_tokens) or count > req.visible_new_tokens_count:
        return
    ids = [int(i) for i in req.new_tokens[:count]]
    text = tokenizer.decode(
        ids,
        skip_special_tokens=True,
        spaces_between_special_tokens=False,
        clean_up_tokenization_spaces=True,
    )
    # A stop string can cut through a token. Do not claim exact alignment then.
    if req.completion[0]["choices"][0]["text"] != text:
        return
    payload = {
        "schema": "kvretrace.xi.light.v1" if light else "kvretrace.xi.v1",
        "request_id": rid,
        "chunk_id": req.chunk_id,
        "prompt_ids": req.prompt_tokens,
        "ids": ids,
        "pieces": tokenizer.convert_ids_to_tokens(ids),
        "decoded": [tokenizer.decode([token]) for token in ids],
        "text_sha256": sha256(text.encode()).hexdigest(),
        "steps": steps[:count],
        "dtype": dtype,
    }
    fd, temp = tempfile.mkstemp(dir=directory, prefix=".kvr-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
        os.replace(temp, directory / f"{rid}.json")
    finally:
        Path(temp).unlink(missing_ok=True)


def install(module):
    directory = Path(os.environ["KVR_XI_TRACE_DIR"])
    if not directory.is_absolute():
        return
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        return

    original = module._batch_inference_one_step_internal
    allow_light = os.environ.get("KVR_XI_P0") == "1"
    traces = WeakKeyDictionary()

    @wraps(original)
    def observe(xinf_model_obj, req_list, model_uid, model, tokenizer, *args, **kwargs):
        valid = [r for r in req_list if not r.stopped]
        prefill = [r for r in valid if r.is_prefill]
        tracked = []
        light = set()
        full = set()
        for req in valid:
            rid = req.request_id
            if req.stream or not isinstance(rid, str):
                continue
            if allow_light and _LIGHT_ID.fullmatch(rid):
                light.add(id(req))
            elif _TEST_ID.fullmatch(rid):
                full.add(id(req))
            else:
                continue
            tracked.append(req)
        if not tracked or getattr(model.config, "model_type", None) != "qwen3":
            return original(xinf_model_obj, req_list, model_uid, model, tokenizer, *args, **kwargs)

        def on_forward(_model, _inputs, kws, out):
            # Legacy Xinference creates a separate prefill forward for new arrivals,
            # then decodes the original valid list, including stopped filler rows.
            rows = valid if "past_key_values" in kws else prefill
            try:
                captured = []
                if not light:
                    captured = _capture(rows, out.past_key_values)
                else:
                    if full and any(id(r) in full and not r.stopped for r in rows):
                        captured = _capture(rows, out.past_key_values, mixed_light=True)
                    captured.extend(_capture_light(rows, out, light))
                for req, index, dtype, step in captured:
                    steps, first_dtype = traces.setdefault(req, ([], dtype))
                    if index != len(steps) or dtype != first_dtype:
                        traces.pop(req)
                        continue
                    steps.append(step)
            except Exception:
                # Missing steps cannot be published as complete sequences.
                for req in tracked:
                    traces.pop(req, None)

        handle = model.register_forward_hook(on_forward, with_kwargs=True)
        try:
            result = original(
                xinf_model_obj, req_list, model_uid, model, tokenizer, *args, **kwargs
            )
        finally:
            handle.remove()
        for req in tracked:
            if req.stopped and req in traces:
                steps, dtype = traces.pop(req)
                try:
                    _publish(directory, tokenizer, req, dtype, steps)
                except Exception:
                    # A failed diagnostic must never replace the model's response.
                    continue
        return result

    module._batch_inference_one_step_internal = observe
