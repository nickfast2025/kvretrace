"""Local Qwen3-0.6B cache intervention. Never install this in a serving process."""

import argparse
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path

CAP = 112
SPLIT = 99
WIDTHS = {1: "solo", 4: "four"}
# (prediction about to start, first column, exclusive last column, position range)
# K/V column pairs alternate, with layer numbers starting at one in the report.
PLANS = {
    "early_pair": (3, 2, 4, "new"),
    "early_key": (3, 2, 3, "new"),
    "early_value": (3, 3, 4, "new"),
    "early_all": (3, 0, 56, "new"),
    "history": (99, 0, 56, "all"),
    "prompt": (99, 0, 56, "prompt"),
    "generated": (99, 0, 56, "generated"),
    "self_history": (99, 0, 56, "all"),
    "self_early": (3, 2, 4, "new"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def band(name, prompt_len):
    step, first, last, block = PLANS[name]
    length = prompt_len + step - 2
    ranges = {
        "new": (prompt_len, prompt_len + 1),
        "all": (0, length),
        "prompt": (0, prompt_len),
        "generated": (prompt_len, length),
    }
    start, stop = ranges[block]
    require(0 <= start < stop <= length, "position bounds")
    return step, slice(first, last), slice(start, stop)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ids_hash(ids):
    return digest(json.dumps(ids).encode())


def tensor_hash(x):
    import torch

    return digest(x.contiguous().view(torch.uint8).cpu().numpy())


def columns(cache):
    return [x for layer in cache.layers for x in (layer.keys, layer.values)]


def delta(a, b):
    return int((a != b).sum().item())


def transplant(cache, target, source, name, prompt_len):
    """Only row 0 changes. Verify the full before and after states, including untouched cells."""
    import torch

    step, cols, pos = band(name, prompt_len)
    length = prompt_len + step - 2
    tensors = columns(cache)
    before = torch.stack([t[0] for t in tensors])
    expected = target[:, :, :length].clone()
    require(torch.equal(before, expected), "target history drifted before intervention")
    expected[cols, :, pos] = source[cols, :, pos]
    changed = delta(before, expected)
    require(not (name.startswith("self") and changed), "self-copy changed a value")
    for j in range(cols.start, cols.stop):
        tensors[j][0, :, pos, :].copy_(source[j, :, pos, :])
    actual = torch.stack([t[0] for t in tensors])
    require(torch.equal(actual, expected), "incorrect write")
    return dict(before_step=step, start=pos.start, stop=pos.stop, changed_values=changed)


def baseline_record(path):
    refs = {}
    for line in path.read_text(encoding="utf8").splitlines():
        w = json.loads(line)
        if w["tag"] == "stock" and w["block"] == 1 and w["case"] in WIDTHS.values():
            refs[w["width"]] = w["replies"]
    require(set(refs) == set(WIDTHS), "missing P0 controls")
    return refs


def difference(a, b):
    require(len(a) == len(b), "sequence lengths")
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None)


def native(model, prompt, width, name, refs, anchor=None, callback=None, at=SPLIT):
    """Run the original Xinference sampler. Capture row zero; peers remain untouched."""
    import torch
    from xinference.model.scheduler.request import InferenceRequest

    reqs = []
    for _ in range(width):
        cfg = dict(
            request_id="p2-" + uuid.uuid4().hex, stream=False, n=1, temperature=0, max_tokens=CAP
        )
        reqs.append(InferenceRequest([dict(role="user", content=prompt)], None, True, "chat", cfg))
    target = refs.get(width)
    donor = refs.get(5 - width)
    intervention = None
    step = 0
    raw = {}

    def pre(_model, _args, kwargs):
        nonlocal step, intervention
        step += 1
        require(all(len(r.new_tokens) == step - 1 for r in reqs), "request step mismatch")
        if step == 1:
            require("past_key_values" not in kwargs, "unexpected initial cache")
            return
        ids = kwargs["input_ids"]
        require(ids.shape == (width, 1), "unexpected input rows")
        if step not in (3, SPLIT, at):
            return
        p = len(reqs[0].prompt_tokens)
        require(ids.flatten().tolist() == [r.new_tokens[-1] for r in reqs], "decode token mismatch")
        c = kwargs["past_key_values"]
        ts = columns(c)
        require(
            len(ts) == 56 and all(x.shape == (width, 8, p + step - 2, 128) for x in ts),
            "cache shape",
        )
        if name in PLANS and step == PLANS[name][0]:
            require(intervention is None, "duplicate write")
            source = target if name.startswith("self") else donor
            require(reqs[0].new_tokens == source["ids"][: step - 1], "donor prefix")
            require(reqs[0].prompt_tokens == source["prompt"], "donor prompt")
            intervention = transplant(c, target["kv"], source["kv"], name, p)
        if step == at and callback:
            callback(kwargs)

    def post(_model, _args, _kwargs, out):
        if step <= SPLIT:
            raw[step] = out.logits[0, -1].detach().clone()

    h1 = model._model.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = model._model.register_forward_hook(post, with_kwargs=True)
    try:
        for decoded in range(16, CAP + 1, 16):
            model.batch_inference(reqs)
            for req in reqs:
                require(not req.aborted and req.error_msg is None, "inference failure")
                require(req.stopped == (decoded == CAP), "unexpected stop")
                require(len(req.new_tokens) == decoded + 1, "wrong decode length")
                require(req.kv_cache is reqs[0].kv_cache, "cache split")
    finally:
        h1.remove()
        h2.remove()
    require(step == CAP + 1 and (intervention is not None) == (name in PLANS), "missed step")
    p = len(reqs[0].prompt_tokens)
    tensors = columns(reqs[0].kv_cache)
    require(
        all(t.shape == (width, 8, p + CAP, 128) and t.dtype == torch.bfloat16 for t in tensors),
        "unexpected cache layout",
    )
    ids = list(reqs[0].new_tokens[:CAP])
    kv = torch.stack([t[0] for t in tensors])
    verified = []
    for row, r in enumerate(reqs):
        require(r.visible_new_tokens_count == CAP, "short output")
        require(r.prompt_tokens == reqs[0].prompt_tokens, "different input")
        row_ids = r.new_tokens[:CAP]
        row_kv = kv if row == 0 else torch.stack([t[row] for t in tensors])
        if row > 0:
            base = target if target else {"ids": ids, "kv": kv}
            require(row_ids == base["ids"] and torch.equal(row_kv, base["kv"]), "peer drift")
        observed = {
            "prompt_hash": ids_hash(r.prompt_tokens),
            "ids_hash": ids_hash(row_ids),
            "kv_hash": tensor_hash(row_kv[:, :, p - 1 : -1].permute(2, 0, 1, 3)),
        }
        if anchor and name == "base":
            require(all(anchor[width][row][k] == v for k, v in observed.items()), "P0 mismatch")
        verified.append(observed)
    params = reqs[0].get_generate_configs(
        model._tokenizer.eos_token_id, model.get_builtin_stop_token_ids()
    )[-4:]
    state = dict(prompt=reqs[0].prompt_tokens, ids=ids, kv=kv, raw=raw, params=params)
    record = dict(
        name=name, width=width, peers_verified=width - 1, write=intervention, **verified[0]
    )
    if target:
        until = PLANS[name][0] - 1 if name in PLANS else (at - 1 if callback else CAP)
        require(ids[:until] == target["ids"][:until], "pre-write output drift")
        require(torch.equal(raw[2], target["raw"][2]), "early scores drifted")
        if until >= 98:
            require(torch.equal(raw[98], target["raw"][98]), "pre-99 scores drifted")
        if name.startswith("self") or name == "repeat":
            require(
                ids == target["ids"]
                and torch.equal(kv, target["kv"])
                and torch.equal(raw[99], target["raw"][99]),
                "negative control drift",
            )
    return state, record


def decision(state, step, actual=None):
    """Reapply installed sampling processors to a clone with the exact prior IDs."""
    import torch
    from xinference.model.llm.transformers.utils import prepare_logits_processor

    params = state["params"]
    temp, penalty, top_p, _ = params
    require(temp < 1e-5 or top_p < 1e-8, "expected greedy decoding")
    logits = state["raw"][step].clone()[None]
    proc = prepare_logits_processor(*params)
    if proc:
        inputs = None
        if penalty > 1:
            inputs = torch.as_tensor(
                [state["prompt"] + state["ids"][: step - 1]], device=logits.device
            )
        logits = proc(inputs, logits)
    scores = logits[0]
    values, ids = torch.topk(scores, 2)
    choice = int(ids[0])
    if actual is not None:
        require(choice == actual, "processed token replay failed")
    return dict(
        winner=choice,
        runner_up=int(ids[1]),
        top_scores=values.float().tolist(),
        ties=int((scores == values[0]).sum()),
        step=step,
    )


def describe(refs, width, state, record):
    """Only choice/original use the first split. Ignore step-99 fields if the prefix changed."""
    a, b = refs[1]["ids"][SPLIT - 1], refs[4]["ids"][SPLIT - 1]
    logits = state["raw"][99].float()
    target = refs[width]
    first = difference(state["ids"], target["ids"])
    token = state["ids"][98]
    test_at = min(first or SPLIT, SPLIT)
    choice = decision(state, test_at, state["ids"][test_at - 1])
    original = decision(target, test_at, target["ids"][test_at - 1])
    require(state["params"] == target["params"], "sampling config drift")
    return dict(
        **record,
        choice=choice,
        original=original,
        sampling=state["params"],
        first_change=first,
        shared_prefix98=first is None or first >= 99,
        token99=token,
        candidate_scores=[float(logits[a]), float(logits[b])],
        raw_margin=float(logits[a] - logits[b]),
        raw_top_ties=int((logits == logits.max()).sum()),
        raw_token_at_max=bool(logits[token] == logits.max()),
        changed_scores=delta(logits, target["raw"][99]),
        matches_donor112=state["ids"] == refs[5 - width]["ids"],
        matches_target112=state["ids"] == target["ids"],
    )


def controls(refs):
    import torch

    a, b = refs[1], refs[4]
    require(a["prompt"] == b["prompt"], "prompt IDs changed")
    p = len(a["prompt"])
    split = difference(a["ids"], b["ids"])
    require(split == 99, f"expected split at 99, observed {split}")
    x, y = a["kv"], b["kv"]
    diff = x[:, :, : p + 97] != y[:, :, : p + 97]
    earliest = torch.nonzero(diff.any(dim=(1, 3)).T)
    pos, col = map(int, earliest[0].tolist())
    return dict(
        prompt_len=p,
        first_cache_position=pos,
        first_layer=col // 2 + 1,
        changed_prompt=delta(x[:, :, :p], y[:, :, :p]),
        changed_history=int(diff.sum()),
        first_pair_counts=[int(diff[i, :, p].sum()) for i in (2, 3)],
        first_split=split,
        tokens=[a["ids"][98], b["ids"][98]],
    )


def load(path):
    require(not os.environ.get("KVR_XI_TRACE_DIR"), "unset KVR_XI_TRACE_DIR")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p0"))
    from fixed import load_model
    from run import BIKE

    return load_model(path), BIKE


def run(path, output, anchor, reverse):
    import torch

    model, prompt = load(path)
    refs = {}
    base = {}
    with torch.inference_mode(), output.open("x", encoding="utf8") as out:

        def save(item):
            print(json.dumps(item, allow_nan=False), file=out, flush=True)
            print(
                item.get("width"),
                item.get("name"),
                "token99",
                item.get("token99"),
                "margin",
                item.get("raw_margin"),
                "change",
                item.get("first_change"),
                flush=True,
            )

        for width in WIDTHS:
            state, info = native(model, prompt, width, "base", refs, anchor)
            refs[width], base[width] = state, info
        meta = controls(refs)
        print(meta, flush=True)
        save(dict(name="control_summary", p0_verified=anchor is not None, **meta))
        for width in WIDTHS:
            save(describe(refs, width, refs[width], base[width]))
        plans = (
            "self_history",
            "history",
            "early_pair",
            "early_all",
            "prompt",
            "generated",
            "early_key",
            "early_value",
            "self_early",
            "repeat",
        )
        if reverse:
            plans = tuple(reversed(plans))
        for i, name in enumerate(plans):
            for width in (4, 1) if i % 2 == 0 else (1, 4):
                state, item = native(model, prompt, width, name, refs)
                save(describe(refs, width, state, item))
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--p0", type=Path, help="Optional fixed.jsonl for matched historical controls")
    ap.add_argument("--reverse", action="store_true", help="Run intervention arms in reverse order")
    args = ap.parse_args()
    run(args.model_path, args.output, baseline_record(args.p0) if args.p0 else None, args.reverse)
