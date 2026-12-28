"""Optional single-request greedy probe for Transformers 4.57.3."""

from dataclasses import dataclass, field
from pathlib import Path


def _roundtrip(tensor, bits):
    """Simulate symmetric quantization along head_dim. No physical packing."""
    if bits == 16:
        return tensor.clone()  # Identity control, including on a float32 CPU.
    import torch

    limit = (1 << (bits - 1)) - 1
    width = tensor.shape[-1]
    padded = torch.nn.functional.pad(tensor.float(), (0, -width % 32))
    groups = padded.unflatten(-1, (-1, 32))
    scale = groups.abs().amax(dim=-1, keepdim=True) / limit
    scale.masked_fill_(scale == 0, 1.0)
    codes = (groups / scale).round().clamp_(-limit, limit)
    return (codes * scale).flatten(-2)[..., :width].to(tensor.dtype)


def _fork(cache, bits):
    from transformers import DynamicCache

    pairs = [
        (_roundtrip(layer.keys, bits), _roundtrip(layer.values, bits)) for layer in cache.layers
    ]
    return DynamicCache(ddp_cache_data=pairs)


def _restore(target, clean, width):
    """Replace exactly the first width positions, retaining any later writes."""
    for layer, source in zip(target.layers, clean.layers, strict=True):
        for dst, src in ((layer.keys, source.keys), (layer.values, source.values)):
            if min(dst.shape[-2], src.shape[-2]) < width:
                raise ValueError("Cache too short to restore the requested prefix")
            dst[..., :width, :].copy_(src[..., :width, :])


@dataclass
class _Branch:
    ids: list[int] = field(default_factory=list)
    cache: object = None


def _check_boundary(clean, restored, width):
    """Verify old slots and reduce new-slot error one layer at a time."""
    import torch

    peaks = []
    for ref, seen in zip(clean.layers, restored.layers, strict=True):
        for a, b in ((ref.keys, seen.keys), (ref.values, seen.values)):
            if not torch.equal(a[..., :width, :], b[..., :width, :]):
                raise ValueError("Restored KV prefix differs from the clean prefix")
            diff = a[..., width:, :].float() - b[..., width:, :].float()
            peaks.append(diff.abs().amax())
    peak = torch.stack(peaks).amax()
    if not torch.isfinite(peak):
        raise ValueError("Non-finite new KV deviation")
    return {"old_kv_linf": 0.0, "new_kv_linf": float(peak.item())}


def _probe(model, prompt_ids, eos, bits, start, duration, max_new_tokens, *, capture=False):
    import torch

    signal = []

    def stopped(branch):
        return bool(branch.ids) and branch.ids[-1] in eos

    def step(branch):
        tokens = prompt_ids if not branch.ids else prompt_ids.new_tensor([[branch.ids[-1]]])
        outputs = model(
            input_ids=tokens, past_key_values=branch.cache, use_cache=True, logits_to_keep=1
        )
        branch.cache = outputs.past_key_values
        logits = outputs.logits[0, -1]
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite next-token logits")
        branch.ids.append(int(logits.argmax().item()))
        return logits

    def advance(branch, stop):
        while len(branch.ids) < stop and not stopped(branch):
            step(branch)

    def compare(other, stop):
        # Advance in lockstep only while the inputs still match. Never stack
        # vocabularies across the decode horizon.
        if capture and base.ids == other.ids:
            while len(base.ids) < stop and not stopped(base):
                clean = step(base).float()
                disturbed = step(other).float()
                top = clean.topk(2).values
                flip = base.ids[-1] != other.ids[-1]
                signal.append(
                    {
                        "step": len(base.ids),
                        "linf": (clean - disturbed).abs().amax().item(),
                        "margin": (top[0] - top[1]).item(),
                        "flip": flip,
                    }
                )
                if flip:
                    break
        advance(base, stop)
        advance(other, stop)

    end = start + duration
    base, control = _Branch(), _Branch()
    advance(control, max_new_tokens)
    control.cache = None
    advance(base, start)
    arms = {"base": base.ids, "copy": control.ids}
    if capture:
        arms["signal"] = signal
    if stopped(base):
        # No read occurred under the intervention. Keep these rows in the denominator.
        return {**arms, "pulse": base.ids.copy(), "full": base.ids.copy()}

    width = prompt_ids.shape[1] + start - 1
    if base.cache.get_seq_length() != width:
        raise ValueError("Expected a full-length dynamic KV cache")
    full = _Branch(base.ids.copy(), _fork(base.cache, bits))
    compare(full, end)
    if stopped(full):
        arms["pulse"] = full.ids.copy()
    else:
        # Before the first restored read, full and pulse have identical histories.
        pulse = _Branch(full.ids.copy(), _fork(full.cache, 16))
        _restore(pulse.cache, base.cache, width)
        if base.ids == pulse.ids:
            if capture:
                arms.update(_check_boundary(base.cache, pulse.cache, width))
            # Counterfactual control. Replace the new writes too, then decode freely.
            back = _Branch(pulse.ids.copy(), _fork(pulse.cache, 16))
            _restore(back.cache, base.cache, width + duration)
            advance(back, max_new_tokens)
            arms["back"] = back.ids
            back.cache = None
        if capture:
            compare(pulse, max_new_tokens)
        else:
            advance(pulse, max_new_tokens)
        arms["pulse"] = pulse.ids
        pulse.cache = None
    advance(base, max_new_tokens)
    advance(full, max_new_tokens)
    arms["full"] = full.ids
    return arms


def run_probe(
    model_path: str,
    prompt: str,
    *,
    bits: int = 4,
    start: int = 32,
    duration: int = 8,
    max_new_tokens: int = 128,
    device: str = "auto",
    model_label: str = "local",
    case_id: str = "probe",
    capture: bool = True,
) -> dict:
    """Greedy trace from a local full-attention Qwen3 or Llama safetensors directory.

    Use a raw prompt with normal tokenizer special tokens. At selection of token
    start (one-based), KV holds the prompt and start - 1 generated tokens. Quantize
    that prefix once. The next duration decisions read it, writing native-precision
    KV. Before decision start + duration + 1, pulse restores the old prefix. Full
    keeps it quantized. For still-matching histories, back also restores all new KV
    from the reference. This is a diagnostic using a clean oracle. Bits 16 means
    identity. All traces contain generated IDs only and include EOS if selected.

    With capture, compare FP32 logits on equal prefixes through the first flip
    inclusive. Report the clean top-two gap and maximum absolute logit change.
    If still aligned and active at restoration, verify the old prefix and measure
    the maximum new-write deviation across K and V in all layers. Capture retains
    only the current step's logits, plus scalar records. Each branch still needs
    a full dynamic cache. Eager attention makes long prompts memory-intensive.
    """
    if type(bits) is not int or bits not in (4, 8, 16):
        raise ValueError("bits must be 4, 8 or 16")
    if any(type(n) is not int or n < 1 for n in (start, duration, max_new_tokens)):
        raise ValueError("start, duration and max_new_tokens must be positive integers")
    if start + duration >= max_new_tokens:
        raise ValueError("max_new_tokens must exceed start + duration")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A non-empty prompt is required")
    folder = Path(model_path).expanduser()
    if not folder.is_dir():
        raise ValueError("Provide a local model directory")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Use CPU or CUDA")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    settings = {"local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(folder, **settings)
    if config.model_type not in ("qwen3", "llama"):
        raise ValueError("Only Qwen3 and Llama full-attention checkpoints are supported")
    if getattr(config, "sliding_window", None) or any(
        kind != "full_attention" for kind in getattr(config, "layer_types", None) or ()
    ):
        raise ValueError("Sliding or hybrid attention is unsupported")
    tokenizer = AutoTokenizer.from_pretrained(folder, **settings)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    if not ids.shape[1] or ids.shape[1] + max_new_tokens > config.max_position_embeddings:
        raise ValueError("Empty input or requested length exceeds model context")
    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            config=config,
            use_safetensors=True,
            dtype=torch.bfloat16 if target.type == "cuda" else torch.float32,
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
    with torch.inference_mode():
        arms = _probe(
            model, ids.to(target), eos, bits, start, duration, max_new_tokens, capture=capture
        )
    return {"model": model_label, "id": case_id, "restore_after": start + duration, **arms}
