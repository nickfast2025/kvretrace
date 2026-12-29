"""Stepwise, unquantized batch-width probes for local Transformers checkpoints."""

from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _record(backbone):
    """Observe row zero of each single-token forward, in execution order."""
    import torch

    handles = []
    values = {}

    def tap(name, module, *, before=False):
        def capture(_, args, output=None):
            value = args[0] if before else output
            if isinstance(value, tuple):
                value = value[0]
            # Keep only one row alive, including for wide intermediate MLP tensors.
            values[name] = value[0].detach().reshape(-1).clone()

        register = module.register_forward_pre_hook if before else module.register_forward_hook
        handles.append(register(capture))

    def collect(cache):
        if len(cache.layers) != len(backbone.layers):
            raise ValueError("Expected one dynamic KV cache per layer")
        for i, layer in enumerate(cache.layers, 1):
            for tag, tensor in (("K", layer.keys), ("V", layer.values)):
                values[f"L{i}.{tag}"] = tensor[0, :, -1, :].reshape(-1)
        if any(t.dtype != torch.bfloat16 for t in values.values()):
            raise ValueError("Expected BF16 activations and KV writes")
        layout = {name: t.numel() for name, t in values.items()}
        packed = torch.cat(list(values.values()))
        values.clear()
        return layout, packed

    try:
        tap("embedding", backbone.embed_tokens)
        for i, layer in enumerate(backbone.layers, 1):
            prefix = f"L{i}."
            tap(prefix + "input_norm", layer.input_layernorm)
            attn = layer.self_attn
            for name in ("q_proj", "q_norm", "k_proj", "k_norm", "v_proj"):
                if hasattr(attn, name):  # Llama has no separate Q/K norms.
                    tap(prefix + name, getattr(attn, name))
            tap(prefix + "attention_before_o", attn.o_proj, before=True)
            tap(prefix + "o_proj", attn.o_proj)
            tap(prefix + "after_attention_residual", layer.post_attention_layernorm, before=True)
            tap(prefix + "pre_mlp_norm", layer.post_attention_layernorm)
            tap(prefix + "gate_proj", layer.mlp.gate_proj)
            tap(prefix + "up_proj", layer.mlp.up_proj)
            tap(prefix + "before_down", layer.mlp.down_proj, before=True)
            tap(prefix + "down_proj", layer.mlp.down_proj)
            tap(prefix + "block", layer)
        tap("final_norm", backbone.norm)
        yield collect
    finally:
        for handle in handles:
            handle.remove()


def _differences(base, test):
    import torch

    layout, ref = base
    other_layout, observed = test
    if list(layout.items()) != list(other_layout.items()):
        raise ValueError("The two forwards have different observation points")
    if not (torch.isfinite(ref).all() & torch.isfinite(observed).all()):
        raise ValueError("Non-finite activations or KV writes")
    # Match the archived diagnostics' BF16 bit comparison. Compute all counts
    # together to avoid synchronizing the device once per hook.
    changed = ref.view(torch.int16) != observed.view(torch.int16)
    ends = torch.tensor(list(layout.values()), device=ref.device).cumsum(0) - 1
    totals = changed.cumsum(0, dtype=torch.int32).index_select(0, ends)
    counts = totals.diff(prepend=totals.new_zeros(1)).tolist()
    hits = {k: n for k, n in zip(layout, counts, strict=True) if n}
    kv = {k: n for k, n in hits.items() if k.endswith((".K", ".V"))}
    return {
        "first": next((k for k in hits if k not in kv), None),
        "first_kv": next(iter(kv), None),
        "different_elements": hits,
        "kv_elements": sum(kv.values()),
    }


def _scores(ref, test, decode):
    import torch

    if not (torch.isfinite(ref).all() & torch.isfinite(test).all()):
        raise ValueError("Non-finite next-token logits")

    def top_two(logits):
        # torch.topk does not guarantee low-ID tie breaking.
        scores = logits.clone()
        best = int(scores.argmax())
        scores[best] = -torch.inf
        return best, int(scores.argmax())

    a, b = top_two(ref), top_two(test)
    return {
        "reference": a[0],
        "observed": b[0],
        "logit_elements": int((ref != test).sum()),
        "scores": [
            {"id": n, "label": decode(n), "ref": float(ref[n]), "test": float(test[n])}
            for n in sorted(set(a + b))
        ],
    }


def _compare(model, ids, prefix, reference_width, width, steps, eos, decode):
    import torch
    from transformers import DynamicCache

    def duplicate(n):
        indices = torch.zeros(n, dtype=torch.long, device=ids.device)
        return DynamicCache(
            ddp_cache_data=[
                (layer.keys.index_select(0, indices), layer.values.index_select(0, indices))
                for layer in prefix.layers
            ]
        )

    def forward(cache, n):
        result = model(
            input_ids=ids.new_full((n, 1), token),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        if result.past_key_values is not cache or cache.get_seq_length() != ids.shape[1] + i - 1:
            raise ValueError("Expected a full-length dynamic cache appended in place")
        return result.logits[0, -1].clone(), collect(cache)

    base, test = duplicate(reference_width), duplicate(width)
    token = int(ids[0, -1])
    records = []
    stop = "limit"
    with _record(model.model) as collect:
        for i in range(1, steps + 1):
            a, ref = forward(base, reference_width)
            b, observed = forward(test, width)
            row = {
                "index": i,
                "input": decode(token),
                "input_id": token,
                **_differences(ref, observed),
                **_scores(a, b, decode),
            }
            records.append(row)
            if row["reference"] != row["observed"]:
                stop = "choice_changed"
                break
            token = row["reference"]
            if token in eos:
                stop = "eos"
                break
    return {"width": width, "steps": records, "stop": stop}


def run_batch_probe(
    model_path: str | Path,
    prompt: str,
    *,
    reference_width: int,
    widths: Iterable[int],
    steps: int,
    device: str = "auto",
) -> dict:
    """Compare identical rows at different batch widths, in eager BF16.

    Prefill the prompt except its last token once at width one. Each pair
    uses two independent copies of that prefix. Compare row zero after each
    shared input, stopping at the first different greedy choice or EOS.
    The report contains prompt and decoded token text.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty prompt is required")
    widths = list(widths)
    if not widths or any(type(n) is not int or n < 1 for n in (reference_width, *widths, steps)):
        raise ValueError("Specify at least one test width and positive integer widths and steps")
    if len(set(widths)) != len(widths):
        raise ValueError("Duplicate test widths")
    folder = Path(model_path).expanduser()
    if not folder.is_dir():
        raise ValueError("Provide a local model directory")

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    settings = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(folder, **settings)
    if config.model_type not in ("qwen3", "llama") or getattr(config, "quantization_config", None):
        raise ValueError("Expected an unquantized Qwen3 or Llama checkpoint")
    if getattr(config, "sliding_window", None) or any(
        kind != "full_attention" for kind in getattr(config, "layer_types", None) or ()
    ):
        raise ValueError("Sliding or hybrid attention is unsupported")
    tokenizer = AutoTokenizer.from_pretrained(folder, **settings)
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(target)
    if not ids.shape[1] or ids.shape[1] - 1 + steps > config.max_position_embeddings:
        raise ValueError("Empty input or requested length exceeds model context")
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            config=config,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            **settings,
        )
        .to(target)
        .eval()
    )
    stop = model.generation_config.eos_token_id
    if stop is None:
        stop = tokenizer.eos_token_id
    eos = set(stop if isinstance(stop, (tuple, list)) else [stop])

    def decode(token):
        return tokenizer.decode([token], clean_up_tokenization_spaces=False) or f"<id {token}>"

    with torch.inference_mode():
        prefix = DynamicCache()
        if ids.shape[1] > 1:
            prefix = model.model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        runs = [
            _compare(model, ids, prefix, reference_width, n, steps, eos, decode) for n in widths
        ]
    return {
        "schema": "kvretrace.batch.v1",
        "model": folder.resolve().name,
        "source": "local",
        "reference_width": reference_width,
        "device": str(target),
        "dtype": "bfloat16",
        "environment": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
            "attention": "eager",
            "model_type": config.model_type,
            "layers": len(model.model.layers),
            "prompt_tokens": ids.shape[1],
            "step_limit": steps,
        },
        "cases": [{"id": "local", "prompt": prompt, "gold": None, "runs": runs}],
    }
