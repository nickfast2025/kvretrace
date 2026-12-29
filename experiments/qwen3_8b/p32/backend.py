"""Offline Transformers reference. No Xinference server or extra packages are needed."""

import copy
from types import SimpleNamespace

from cohort import c
from panel import CAP

PARAMS = [0.0, 1.1, 0.95, 40]
STOP = {151643, 151644, 151645}


def load(folder, layers=36):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    m = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .eval()
        .to("cuda:0")
    )
    cfg = m.config
    c.require(
        (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim) == (layers, 8, 128),
        "unexpected model layout",
    )
    c.require(
        all(p.device.type == "cuda" and p.dtype == torch.bfloat16 for p in m.parameters()),
        "incomplete BF16 GPU model",
    )
    return SimpleNamespace(_model=m, _tokenizer=tok, layers=layers)


def processors():
    from transformers import (
        LogitsProcessorList,
        RepetitionPenaltyLogitsProcessor,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    return LogitsProcessorList(
        [
            RepetitionPenaltyLogitsProcessor(PARAMS[1]),
            TopKLogitsWarper(PARAMS[3]),
            TopPLogitsWarper(PARAMS[2]),
        ]
    )


def rank(proc, history, raw):
    import torch

    scores = proc(history, raw[None].clone())[0]
    values, indices = torch.topk(scores, 2)
    return scores, values, indices


def decision(state, step, actual=None):
    import torch

    raw = state["raw"][step]
    ids = state["prompt"] + state["ids"][: step - 1]
    c.require(state["params"] == PARAMS, "unexpected settings")
    scores, values, indices = rank(processors(), torch.tensor([ids], device=raw.device), raw)
    winner, runner = indices.tolist()
    if actual is not None:
        c.require(winner == actual, "sampler replay")
    return dict(
        winner=winner,
        runner_up=runner,
        top_scores=values.float().tolist(),
        ties=int((scores == values[0]).sum()),
        step=step,
    )


def generate(model, prompt, width, step=None, change=None, capture=False):
    import torch

    c.require(width in (1, 4) and (step is None or 2 <= step <= CAP), "unsupported batch or step")
    tok = model._tokenizer
    text = tok.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix = tok.encode(text)
    prompt_length = len(prefix)
    tokens = torch.tensor([prefix] * width, device="cuda:0")
    histories = tokens
    proc = processors()
    trace = {}
    cache = None
    # Keep physical width fixed. Stop markers only affect each row's visible prefix.
    for i in range(1, CAP + 2):
        length = prompt_length + i - 1
        start = 0 if i == 1 else length - 1
        args = dict(
            input_ids=tokens,
            attention_mask=torch.ones((width, length), device=tokens.device, dtype=torch.long),
            position_ids=torch.arange(start, length, device=tokens.device).repeat(width, 1),
            use_cache=True,
        )
        if cache is not None:
            args["past_key_values"] = cache
        if i == step:
            ts = c.columns(cache)
            c.require(
                len(ts) == 2 * model.layers
                and all(
                    t.shape == (width, 8, length - 1, 128) and t.dtype == torch.bfloat16 for t in ts
                ),
                "wrong history",
            )
            if capture:
                trace["args"] = copy.deepcopy(args)
            if change:
                trace["write"] = change(ts)
        result = model._model(**args)
        cache = result.past_key_values
        raw = result.logits[:, -1]
        if i == step:
            trace["scores"] = raw.clone()
        if i <= CAP:
            tokens = torch.stack(
                [rank(proc, histories[j : j + 1], raw[j])[2][0] for j in range(width)]
            ).view(width, 1)
            histories = torch.cat([histories, tokens], 1)
        del raw, result, args
    seqs = histories[:, prompt_length:].tolist()

    def visible(seq):
        return seq[: next((j + 1 for j, k in enumerate(seq) if k in STOP), CAP)]

    ids = visible(seqs[0])
    ts = c.columns(cache)
    c.require(
        len(ts) == 2 * model.layers
        and all(t.shape == (width, 8, prompt_length + CAP, 128) for t in ts),
        "final cache layout",
    )
    kv = torch.stack([t[0] for t in ts])
    peers = []
    for j in range(1, width):
        other = torch.stack([t[j] for t in ts])
        if not change:
            c.require(
                seqs[j] == seqs[0] and torch.equal(kv.view(torch.int16), other.view(torch.int16)),
                "peer difference",
            )
        peers.append([c.ids_hash(visible(seqs[j])), c.tensor_hash(other)])
    meta = dict(
        prompt_hash=c.ids_hash(prefix),
        prompt_len=prompt_length,
        tokens=len(ids),
        finish="stop" if ids[-1] in STOP else "length",
        ids_hash=c.ids_hash(ids),
        kv_hash=c.tensor_hash(kv),
        params=PARAMS,
        peers=peers,
    )
    if step is not None:
        c.require(len(ids) >= step, "ended before intervention")
        row = trace["scores"][0]
        trace["score_hash"] = c.tensor_hash(row)
        trace["decision"] = decision(
            dict(prompt=prefix, ids=ids, params=PARAMS, raw={step: row}), step, ids[step - 1]
        )
    return dict(meta=meta, kv=kv, ids=ids, prompt=prefix, params=PARAMS, **trace)
