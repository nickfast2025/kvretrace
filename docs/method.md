# Where an error can survive

[Overview](../README.md) · [Trace format](traces.md) · [Qwen3-8B paired output heads](../experiments/qwen3_8b/README.md)

## A short intervention

Each step counts one chosen output token, starting at 1. At the moment token *s* has been chosen, a standard autoregressive cache holds the whole prompt and the first *s − 1* generated tokens. Call those slots **old**. The next forward pass consumes token *s*.

1. Decode a clean reference and a duplicate control. If the chosen IDs disagree, exclude the pair as unstable.
2. After choosing token *s*, perturb the old K and V once. Use this version for *d* decisions and append new K and V at the model's working precision.
3. After decision *R = s + d*, restore only the old slots. Compare them directly with the reference. Measure the maximum absolute difference in the newly written slots separately.
4. Continue both paths greedily. Log numerical differences only while their inputs match, including the first decision that selects different tokens. Once the inputs differ, the two comparands have changed.
5. For matching prefixes, run a separate branch which also receives clean copies of the new writes. This control requires a second run. It tests where a change was retained. It does not locate a particular faulty layer or provide a deployable repair.

The sustained branch keeps the perturbed old prefix throughout. New writes always use native precision. On the live probe we simulate symmetric signed quantization within each attention head, in groups of 32 along the head dimension, with zero padding for a short final group. For INT4 or INT8 the scale is the group's maximum absolute value divided by 7 or 127, with a scale of 1 for zero groups. We round, clamp, rescale and convert back to the original dtype. This measures numerical effects without bit packing. It cannot measure memory savings or throughput.

## Read the curve

At step *t*, compare logits for the same next-token decision. The plotted gap is the largest absolute difference over the vocabulary. The margin is the clean winner's lead over the clean runner-up. If the margin exceeds twice the gap, that winner cannot be displaced at this step. A smaller margin does not imply a flip.

The peak/first ratio compares the largest observed post-restore gap through the first different token (or the observation limit) with the gap on step *R + 1*. When the first value is zero the ratio is undefined. The peak includes the first point by construction. It is a descriptive statistic sensitive to horizon length. It does not measure a general gain factor. Cache entries and logits have different units.

## Two recorded examples

These are illustrative cases chosen after exploring several prompts and settings, not an estimate of prevalence. The first intervention lasts two steps. Its post-restore difference peaks at step 25, when the clean margin is 7.375. No token changes then. The second illustrates a clean tie at the first changed token. In both examples replacing the new writes recovered the clean sequence within the observation horizon. We did not grade these text completions.

| Example | Bits | Start | Duration | Restore after | First change | Max new tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| basil | 4 | 12 | 2 | 14 | 62 (+48) | 64 |
| rainbow | 8 | 8 | 4 | 12 | 31 (+19) | 56 |

For a fresh run install the HF extra and set the path to a local Qwen3-0.6B safetensors directory. The two trailing newlines in the second prompt matter. The probe uses raw text without a chat template.

```python
from kvretrace import audit, run_probe

checkpoint = "/path/to/Qwen3-0.6B"
for label, prompt, bits, start, duration, cap in [
    ("basil", "Write a short guide to growing basil indoors.", 4, 12, 2, 64),
    ("rainbow", "Explain how a rainbow forms in three short paragraphs.\n\n", 8, 8, 4, 56),
]:
    row = run_probe(
        checkpoint,
        prompt,
        bits=bits,
        start=start,
        duration=duration,
        max_new_tokens=cap,
        model_label="Qwen3-0.6B",
        case_id=label,
        device="cuda",
    )
    print(audit([row])["cases"][0])
```

Recorded with an RTX 4070 Laptop GPU, BF16, eager attention, greedy decoding, Python 3.11.9, PyTorch 2.9.1+cu128 and Transformers 4.57.3. Both probes were repeated. The identity controls reproduced the baseline. Floating point behavior, ties and tokenization can change across systems. A CPU probe uses FP32. The optional live runner supports local full-attention Qwen3 and Llama checkpoints in safetensors format and never requests remote model code. It can hold several caches at once. Use short prompts.

| Input | SHA-256 |
| --- | --- |
| model.safetensors | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| tokenizer.json | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| config.json | `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd` |

## Three-model study

`kvretrace demo --study` aggregates anonymized measurements from separate research runs. Each of three base checkpoints generated answers for the same 128 [GSM8K](https://github.com/openai/grade-school-math) prompts with two examples, greedy decoding and a 224-token cap. The study used a custom single-device layer-by-layer implementation, BF16 weights, a group size of 32, and FP32 scales. It intervened on ordinary K and V or the native MLA latent and position key. It did not use the Qwen probe. No model weights, questions, generated text or token arrays are included.

We selected 32 tokens before the INT4 intervention and restored the old prefix after token 40. The control was a clean duplicate within the experiment. Some paths shared clean cache storage. All 384 controls matched. In 123 pairs at least one sequence ended by restoration. Another 53 had already diverged. The remaining 208 pairs span 111 distinct questions. Model-local labels are anonymized separately and cannot be joined by ID.

| Model | Eligible | Later differences | Beyond 8 | Lost / gained | Clean writes matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-LLM 7B | 68 | 13 | 8 | 0 / 0 | 13 / 13 |
| DeepSeekMoE 16B | 75 | 25 | 19 | 0 / 1 | 25 / 25 |
| DeepSeek-V2-Lite | 65 | 11 | 7 | 1 / 0 | Untested |

![Offline study report](report.png)

32 of the 49 first differences involved a top tie in at least one branch. Of 34 differences missed by an eight-token check, 24 involved ties. Strict scoring required the expected integer final line and stopping condition. The loss occurred at +10 and involved a changed number and a formatting failure. The gain occurred at +2. These are paired observations subject to selection, format and length effects. They do not rank model architectures or quantify production risk.

The package ships scalar observations for re-aggregation. Exact regeneration of this separate study requires the original research environment and inputs. The public probe does not run DeepSeek MLA or MoE internals.

## Related work

[KVPress](https://github.com/NVIDIA/kvpress) provides compression methods and benchmarks. [KVDiagnosis](https://github.com/ChosenQC/KVDiagnosis) studies paired compression failures. [ExactKV](https://github.com/utkarshg20/ExactKV) analyzes first divergence using verification. [Testing Quantized KV-Cache Maintenance](https://arxiv.org/abs/2611.30720) studies history restoration. The question here is narrower. When the original prefix returns, can writes made in the meantime still change later choices?
