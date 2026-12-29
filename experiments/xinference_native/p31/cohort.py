"""Native Xinference batch comparison for the locked multi-prompt experiment."""

import argparse
import copy
import json
import os
import sys
import uuid
from pathlib import Path

from panel import CAP, PLAN, QUESTIONS, plan_hash

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "p2"))
import causal as c  # noqa: E402


def emit(file, item):
    print(json.dumps(item, allow_nan=False, ensure_ascii=False), file=file, flush=True)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def load(path):
    c.require(
        not os.getenv("KVR_XI_TRACE_DIR") and not os.getenv("KVR_XI_P0"), "disable service hooks"
    )
    sys.path.insert(0, str(BASE / "p0"))
    from fixed import load_model

    return load_model(path.resolve())


def generate(model, prompt, width, step=None, change=None, capture=False):
    """A stock call unless a step is supplied. During replays hook just the selected step."""
    import torch
    from xinference.model.scheduler.request import InferenceRequest

    reqs = []
    for _ in range(width):
        cfg = dict(
            request_id="p31-" + uuid.uuid4().hex, stream=False, n=1, temperature=0, max_tokens=CAP
        )
        reqs.append(InferenceRequest([dict(role="user", content=prompt)], None, True, "chat", cfg))
    trace = {}
    count = 0

    def pre(_model, _args, kwargs):
        nonlocal count
        count += 1
        if count != step:
            return
        c.require(all(len(r.new_tokens) == step - 1 for r in reqs), "decode timing")
        ids = kwargs["input_ids"]
        c.require(
            ids.shape == (width, 1) and ids.flatten().tolist() == [r.new_tokens[-1] for r in reqs],
            "step inputs",
        )
        p = len(reqs[0].prompt_tokens)
        tensors = c.columns(kwargs["past_key_values"])
        c.require(
            len(tensors) == 56
            and all(
                t.shape == (width, 8, p + step - 2, 128) and t.dtype == torch.bfloat16
                for t in tensors
            ),
            "step cache",
        )
        if capture:
            trace["args"] = copy.deepcopy(kwargs)
        if change:
            trace["write"] = change(tensors)

    def post(_model, _args, _kwargs, out):
        if count == step:
            trace["scores"] = out.logits[:, -1].detach().clone()

    hooks = []
    if step is not None:
        c.require(2 <= step <= CAP, "invalid intervention step")
        hooks.append(model._model.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(model._model.register_forward_hook(post, with_kwargs=True))
    try:
        for n in range(16, CAP + 1, 16):
            model.batch_inference(reqs)
            c.require(all(not r.aborted and r.error_msg is None for r in reqs), "native error")
            c.require(
                all(len(r.new_tokens) == n + 1 for r in reqs), "unexpected physical decode rounds"
            )
            if any(r.stopped for r in reqs):
                break
    finally:
        for hook in hooks:
            hook.remove()
    r = reqs[0]
    c.require(
        all(q.stopped and q.kv_cache is r.kv_cache for q in reqs), "rows stopped asynchronously"
    )
    c.require(all(q.prompt_tokens == r.prompt_tokens for q in reqs), "prompt mismatch")
    end = r.visible_new_tokens_count
    ids = list(r.new_tokens[:end])
    params = list(
        r.get_generate_configs(model._tokenizer.eos_token_id, model.get_builtin_stop_token_ids())[
            -4:
        ]
    )
    tensors = c.columns(r.kv_cache)
    p = len(r.prompt_tokens)
    c.require(
        len(tensors) == 56
        and all(t.shape == (width, 8, p + n, 128) and t.dtype == torch.bfloat16 for t in tensors),
        "unexpected final shape",
    )
    kv = torch.stack([t[0] for t in tensors])
    peer = []
    for j, q in enumerate(reqs[1:], 1):
        other = torch.stack([t[j] for t in tensors])
        if not change:
            c.require(
                q.visible_new_tokens_count == end
                and q.new_tokens[:end] == ids
                and torch.equal(kv.view(torch.int16), other.view(torch.int16)),
                "nonidentical peers",
            )
        peer.append([c.ids_hash(q.new_tokens[: q.visible_new_tokens_count]), c.tensor_hash(other)])
    meta = dict(
        prompt_hash=c.ids_hash(r.prompt_tokens),
        prompt_len=p,
        tokens=end,
        finish=r.finish_reason,
        ids_hash=c.ids_hash(ids),
        kv_hash=c.tensor_hash(kv),
        params=params,
        peers=peer,
    )
    if step is not None:
        c.require("scores" in trace and len(ids) >= step, "missed replay")
        trace["score_hash"] = c.tensor_hash(trace["scores"][0])
        trace["decision"] = c.decision(
            dict(raw={step: trace["scores"][0]}, ids=ids, prompt=r.prompt_tokens, params=params),
            step,
            ids[step - 1],
        )
    return dict(meta=meta, kv=kv, ids=ids, prompt=list(r.prompt_tokens), params=params, **trace)


def compare(refs):
    import torch

    a, b = refs[1], refs[4]
    c.require(a["prompt"] == b["prompt"] and a["params"] == b["params"], "input mismatch")
    report = dict(arms={str(w): r["meta"] for w, r in refs.items()}, step=None)
    if any(len(r["ids"]) != CAP or r["meta"]["finish"] != "length" for r in refs.values()):
        return dict(report, status="short")
    step = c.difference(a["ids"], b["ids"])
    report["step"] = step
    p = len(a["prompt"])
    # Prefill has no incoming KV. With no split, inspect all visible prediction positions.
    length = 0 if step == 1 else p + (step or CAP + 1) - 2
    diff = a["kv"][:, :, :length] != b["kv"][:, :, :length]
    coords = torch.nonzero(diff.any(dim=(1, 3)).T)
    report["changed_history"] = int(diff.sum())
    if len(coords):
        pos, col = coords[0].tolist()
        report["earliest"] = dict(
            position=pos, step=max(1, pos - p + 2), layer=col // 2 + 1, part="KV"[col % 2]
        )
    if step is None:
        return dict(report, status="same")
    report["pair"] = [r["ids"][step - 1] for r in (a, b)]
    return dict(
        report, status="prefill" if step == 1 else "eligible" if len(coords) else "no_history"
    )


def baseline(model, out):
    import torch

    with torch.inference_mode(), out.open("x", encoding="utf8") as f:
        for i, (key, prompt) in enumerate(QUESTIONS.items()):
            refs = {w: generate(model, prompt, w) for w in ((1, 4) if i % 2 == 0 else (4, 1))}
            info = compare(refs)
            emit(f, dict(key=key, plan=plan_hash(), **info))
            print(i + 1, key, info["status"], info["step"], info.get("pair"), flush=True)
            del refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "plan.json").open("x", encoding="utf8") as fp:
        emit(fp, dict(plan=PLAN, digest=plan_hash()))
    print("PLAN", plan_hash(), len(QUESTIONS), flush=True)
    baseline(load(args.model_path), args.out / "baseline.jsonl")
