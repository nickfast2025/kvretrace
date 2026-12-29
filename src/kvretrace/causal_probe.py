"""Offline, bounded single-value interventions on natural BF16 batch differences."""

from pathlib import Path

from .core import first_difference


def _require(test, reason):
    if not test:
        raise ValueError(f"Causal probe inconclusive: {reason}")


def _same(a, b):
    import torch

    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _columns(cache):
    return [x for layer in cache.layers for x in (layer.keys, layer.values)]


def _choice(scores, step):
    import torch

    values, ids = torch.topk(scores, 2)
    _require(torch.isfinite(values).all(), "need two finite candidates")
    return dict(
        step=step,
        winner=int(ids[0]),
        runner_up=int(ids[1]),
        ties=int((scores == values[0]).sum()),
        top_scores=values.float().tolist(),
    )


def _forward(model, proc, history, cache):
    """Greedy topk on each row independently, preserving the physical model width."""
    import torch

    width, length = history.shape
    start = 0 if cache is None else length - 1
    out = model(
        input_ids=history[:, start:].contiguous(),
        attention_mask=history.new_ones((width, length)),
        position_ids=torch.arange(start, length, device=history.device).repeat(width, 1),
        past_key_values=cache,
        use_cache=True,
    )
    raw = out.logits[:, -1].clone()
    _require(torch.isfinite(raw).all(), "non-finite logits")
    scores = [proc(h[None], r[None].clone())[0] for h, r in zip(history, raw, strict=True)]
    next_ids = torch.stack([torch.topk(s, 2).indices[0] for s in scores])[:, None]
    return out.past_key_values, next_ids, raw, scores[0]


def _snapshot(cache, layers, width, length):
    import torch

    cols = _columns(cache)
    _require(
        len(cols) == 2 * layers
        and all(
            t.ndim == 4
            and t.shape[0] == width
            and t.shape[2] == length
            and t.dtype == torch.bfloat16
            for t in cols
        ),
        "full-length BF16 dynamic cache required",
    )
    kv = torch.stack([t[0] for t in cols])
    _require(torch.isfinite(kv).all(), "non-finite KV")
    return kv


def _roll(model, proc, prefix, steps, width, *, at=None, patch=None, peer=None):
    """Keep width fixed to the cap. A stop in either baseline excludes that case."""
    import torch

    history = prefix.repeat(width, 1)
    cache = None
    record = {}
    for i in range(1, steps + 1):
        if i == at and patch is not None:
            patch(cache)
        cache, ids, raw, scores = _forward(model, proc, history, cache)
        if i == at:
            record.update(raw=raw, choice=_choice(scores, i))
            _require(record["choice"]["winner"] == int(ids[0, 0]), "unstable topk selection")
        history = torch.cat((history, ids), dim=1)
    seqs = history[:, prefix.shape[1] :].tolist()
    kv = _snapshot(cache, model.config.num_hidden_layers, width, history.shape[1] - 1)
    record.update(ids=seqs[0], kv=kv)
    ref = record if peer is None else peer
    for j in range(1, width):
        _require(
            seqs[j] == ref["ids"]
            and _same(torch.stack([t[j] for t in _columns(cache)]), ref["kv"]),
            "untouched batch row changed",
        )
    if peer is not None:
        _require(_same(record["raw"][1:], peer["raw"][1:]), "peer logits drift")
    return record


def _groups(layers):
    for i in range(0, 2 * layers, 2):
        yield [i, i + 1]
        yield [i]
        yield [i + 1]
    yield list(range(0, 2 * layers, 2))
    yield list(range(1, 2 * layers, 2))
    yield list(range(2 * layers))


def _screen(model, proc, history, one, four, step, row):
    """One-step screening on fresh histories. Search at most six responsive columns."""
    import torch
    from transformers import DynamicCache

    length = history.shape[1] - 1
    a, b = (t["kv"][:, :, :length] for t in (one, four))
    counts = (a != b).sum(dim=(1, 2, 3)).tolist()

    def trial(cols, span=None):
        edited = a.clone(memory_format=torch.contiguous_format)
        if span is None:
            for j in cols:
                edited[j].copy_(b[j])
        else:
            j = cols[0]
            idx = span.unbind(1)
            edited[j][idx] = b[j][idx]
        cache = DynamicCache(
            ddp_cache_data=[
                (k[None], v[None]) for k, v in zip(edited[::2], edited[1::2], strict=True)
            ]
        )
        _, _, raw, scores = _forward(model, proc, history, cache)
        choice = _choice(scores, step)
        if not cols:
            _require(
                _same(raw, one["raw"]) and choice == one["choice"],
                "unmodified one-step replay drift",
            )
        else:
            row["probes"] += 1
        return choice, raw

    row.update(group_hits=0, probes=0)
    trial([])
    hits = []
    for cols in _groups(len(counts) // 2):
        choice, raw = trial(cols)
        flip = choice["winner"] != row["pair"][0]
        row["group_hits"] += int(flip)
        if flip and len(cols) == 1 and counts[cols[0]]:
            hits.append((cols[0], choice, raw))
    row.update(full=choice, full_flip=flip)
    for j, choice, raw in sorted(hits, key=lambda hit: counts[hit[0]])[:6]:
        span = torch.nonzero(a[j] != b[j])
        while len(span) > 1:
            for half in span.chunk(2):
                outcome, candidate_raw = trial([j], half)
                if outcome["winner"] != row["pair"][0]:
                    span, choice, raw = half, outcome, candidate_raw
                    break
            else:
                break
        if len(span) == 1:
            trial([])
            return (j, *span[0].tolist()), choice, raw
    trial([])
    return None


def _edit(cache, target, source, coord, length, mode):
    """Verify the entire incoming target row before, during and after the patch."""
    import torch

    cols = _columns(cache)
    before = target["kv"][:, :, :length]
    _require(_same(torch.stack([t[0] for t in cols]), before), "history drift before write")
    j, h, p, k = coord
    cell = cols[j][0, h, p, k]
    cell.copy_((target if mode == "self" else source)["kv"][coord])
    diff = torch.stack([t[0] for t in cols]).view(torch.int16) != before.view(torch.int16)
    _require(
        torch.nonzero(diff).tolist() == ([] if mode == "self" else [list(coord)]), "write footprint"
    )
    if mode == "undo":
        cell.copy_(before[coord])
        _require(_same(torch.stack([t[0] for t in cols]), before), "undo failed")


def _confirm(model, proc, prefix, steps, stop, refs, row, hit):
    import torch

    step = row["step"]
    coord, choice, raw = hit
    length = prefix.shape[1] + step - 2

    def run(width, mode):
        target, source = refs[width], refs[5 - width]

        def write(cache):
            _edit(cache, target, source, coord, length, mode)

        result = _roll(model, proc, prefix, steps, width, at=step, patch=write, peer=target)
        # Keep peer widths fixed through the cap, but never compare a patched
        # row's generated IDs or writes after its first stop. The prediction
        # of EOS consumes its predecessor, so no KV for EOS itself is visible.
        for count, token in enumerate(result["ids"], 1):
            if token in stop:
                result["ids"] = result["ids"][:count]
                result["kv"] = result["kv"][:, :, : prefix.shape[1] + count - 1]
                break
        _require(result["ids"][: step - 1] == target["ids"][: step - 1], "prefix drift")
        if mode in ("self", "undo"):
            _require(match(target, result), "negative control drift")
        if width == 1 and mode == "swap":
            _require(
                result["choice"] == choice and _same(result["raw"], raw), "swap not reproduced"
            )
        return result

    def match(a, b):
        return a["ids"] == b["ids"] and _same(a["raw"], b["raw"]) and _same(a["kv"], b["kv"])

    run(1, "self")
    swap = run(1, "swap")
    run(1, "undo")
    reverse = run(4, "swap")
    _require(match(swap, run(1, "swap")), "repeat swap drift")
    first = first_difference(reverse["ids"], refs[4]["ids"])
    j, h, p, k = coord
    values = [refs[w]["kv"][coord] for w in (1, 4)]
    row.update(
        replicated=True,
        repeat_same=True,
        after=choice,
        layer=j // 2 + 1,
        part="KV"[j % 2],
        head=h,
        position=p,
        feature=k,
        values=[float(x) for x in values],
        words=[f"{int(x.view(torch.int16)) & 0xFFFF:04x}" for x in values],
        both_donor_tokens=swap["ids"][step - 1] == refs[4]["ids"][step - 1],
        both_donor_outputs=swap["ids"] == refs[4]["ids"],
        reverse_first=first,
        reverse_donor_token=reverse["ids"][step - 1] == refs[1]["ids"][step - 1],
    )
    if first is not None and first > step:
        for mode in ("undo", "self"):
            run(4, mode)
            _require(match(reverse, run(4, "swap")), "delayed reverse not reproduced")
        row["delay"] = dict(
            first=first,
            lag=first - step,
            repeats=2,
            controls=2,
            pair=[r["ids"][first - 1] for r in (refs[4], reverse)],
            same_step_logits=_same(reverse["raw"][0], refs[4]["raw"][0]),
        )


def _measure(model, proc, prefix, steps, stop):
    import torch

    n = prefix.shape[1]
    refs = {w: _roll(model, proc, prefix, steps, w) for w in (1, 4)}
    row = dict(key="local", prompt_len=n, step=None)
    if any(stop.intersection(r["ids"]) for r in refs.values()):
        return dict(row, status="short")
    one, four = refs[1], refs[4]
    step = first_difference(one["ids"], four["ids"])
    if step:
        row.update(step=step, pair=[r["ids"][step - 1] for r in (one, four)])
    if step == 1:
        return dict(row, status="prefill", changed_history=0)
    length = n + (step or steps + 1) - 2
    diff = one["kv"][:, :, :length] != four["kv"][:, :, :length]
    row["changed_history"] = int(diff.sum())
    coords = torch.nonzero(diff.any(dim=(1, 3)).T)
    if len(coords):
        p, col = coords[0].tolist()
        row["earliest"] = dict(
            position=p, layer=col // 2 + 1, part="KV"[col % 2], step=max(1, p - n + 2)
        )
    del one, four, diff
    if step is None:
        return dict(row, status="same")
    if not row["changed_history"]:
        return dict(row, status="no_history")
    for w in (4, 1):
        repeat = _roll(model, proc, prefix, steps, w, at=step)
        _require(
            refs[w]["ids"] == repeat["ids"] and _same(refs[w]["kv"], repeat["kv"]),
            "unmodified baseline drift",
        )
        refs[w] = repeat
    a, b = (refs[w]["choice"] for w in (1, 4))
    row.update(
        status="eligible",
        one=a,
        four=b,
        same_candidates={a["winner"], a["runner_up"]} == {b["winner"], b["runner_up"]},
    )
    history = torch.cat((prefix, prefix.new_tensor([refs[1]["ids"][: step - 1]])), dim=1)
    hit = _screen(model, proc, history, refs[1], refs[4], step, row)
    if hit is not None:
        _confirm(model, proc, prefix, steps, stop, refs, row, hit)
    return row


def probe_case(model_path, prompt, *, steps=64, device="auto", include_text=False):
    """Compare one vs four rows, then try fixed-width patches using local BF16 weights.

    Only the first shared-prefix split is searched. Controls and replicates use fresh
    complete forwards in the same process. No model downloads or generation sampling.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty prompt is required")
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive step limit")
    if type(include_text) is not bool:
        raise ValueError("include_text must be boolean")
    folder = Path(model_path).expanduser()
    if not folder.is_dir():
        raise ValueError("Provide a local model directory")
    if (folder / "adapter_config.json").exists():
        raise ValueError("Use a standalone checkpoint without adapters")

    import torch
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        LogitsProcessorList,
        RepetitionPenaltyLogitsProcessor,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if (
        target.type not in ("cpu", "cuda")
        or target.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise ValueError("Use CPU or available CUDA")
    options = dict(local_files_only=True, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(folder, **options)
    if cfg.model_type not in ("qwen3", "llama") or getattr(cfg, "quantization_config", None):
        raise ValueError("Expected an unquantized Qwen3 or Llama checkpoint")
    if getattr(cfg, "sliding_window", None) or any(
        kind != "full_attention" for kind in getattr(cfg, "layer_types", None) or ()
    ):
        raise ValueError("Sliding or hybrid attention is unsupported")
    tok = AutoTokenizer.from_pretrained(folder, **options)
    if tok.chat_template:
        ids = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        ids = tok.encode(prompt)
    if not ids or len(ids) + steps - 1 > cfg.max_position_embeddings:
        raise ValueError("Empty input or requested length exceeds model context")
    prefix = torch.tensor([ids], device=target, dtype=torch.long)
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            config=cfg,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **options,
        )
        .to(target)
        .eval()
    )
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    stop = set(eos if isinstance(eos, (tuple, list)) else [eos])
    # Preserve a finite runner-up even for very confident decisions.
    proc = LogitsProcessorList(
        [
            RepetitionPenaltyLogitsProcessor(1.1),
            TopKLogitsWarper(40),
            TopPLogitsWarper(0.95, min_tokens_to_keep=2),
        ]
    )
    with torch.inference_mode():
        row = _measure(model, proc, prefix, steps, stop)
    if include_text:

        def decode(i):
            return tok.decode([i], clean_up_tokenization_spaces=False)

        row["prompt"] = prompt
        tokens = set(row.get("pair", []))
        for k in ("one", "four", "full", "after"):
            if k in row:
                tokens.update([row[k]["winner"], row[k]["runner_up"]])
        tokens.update(row.get("delay", {}).get("pair", []))
        row["labels"] = {str(i): decode(i) for i in sorted(tokens)}
        if "position" in row and row["position"] < len(ids):
            row["position_token"] = decode(ids[row["position"]])
    env = dict(
        model=type(model).__name__,
        layers=cfg.num_hidden_layers,
        groups=3 * cfg.num_hidden_layers + 3,
        step_limit=steps,
        attention="sdpa",
        dtype="bfloat16",
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=str(target),
        chat_template=bool(tok.chat_template),
        repetition_penalty=1.1,
        top_k=40,
        top_p=0.95,
        min_tokens_to_keep=2,
    )
    return row, env
