# Qwen3-8B · What counts as recovery?

[KV Retrace](../../README.md) · [中文摘要](../../docs/zh.md) · [Protocol](data/protocol.json) · [Measurements](../../src/kvretrace/qwen3_8b.ndjson) · [Prompts](data/prompts.json)

**Both paths can agree more often while the restored path reproduces the original service less often.** If you need to preserve a deployed BF16 response, keep that reference fixed.

## Inspect the recorded experiment

From the repository root with Python 3.11 or later, run the following commands. The panel works offline without Torch, a GPU or a checkpoint.

```sh
python -m pip install .
kvretrace panel --window 8 --html panel.html --json panel.json
kvretrace panel --window 32
```

Open the HTML locally. Filter by which comparisons split, switch between BB and FF, and inspect the margins and maximum logit difference up to the first different token. An unchanged sequence means only that the observed tokens matched through the end of this run.

![Paired head report with the two comparisons displayed side by side](../../docs/panel.png)

## One example

Select `zh-explain-01` at INT4. Under either common output policy, the clean and restored runs agree through token 64. However, the BF16 response and the FP32-head response first differ at token 20. A check that switches both sides would miss this change to the original BF16 response.

## Experiment

The [run plan and environment](data/protocol.json) cover 128 authored prompts held apart from the initial eight-prompt pilot. They span English and Chinese, with 16 prompts in each language × domain cell. We used raw text, single-sequence greedy decoding and eager attention on one RTX 4090 with Torch 2.12.1+cu130, Transformers 4.57.3 and TF32 disabled.

1. Generate 12 tokens normally. The cache covers the prompt and the first 11 generated tokens. The most recent choice is the next input.
2. Fork the cache. On a disturbed path (the *pulse*), apply one simulated symmetric INT4 or INT8 quantize/dequantize round trip to the old keys and values, in groups of 32. Let decisions 13 and 14 read this history. Keep the new writes in BF16. No weights are quantized.
3. Exclude a width from the post-restore analysis if a token has already changed. Otherwise restore **only the old slots**, check tensor equality layer by layer and record the largest absolute difference on the two new writes. A separate full-repair control checks tensor equality after replacing the new writes too. It does not generate a repaired continuation in this study.
4. From decision 15, run two heads on the clean state and two on the perturbed-then-restored state. B uses the native BF16 output layer. F projects the existing BF16 hidden state with the existing BF16 output weights, both cast to FP32. The model body remains BF16. Each path feeds back its own greedy tokens until EOS or 64 generated tokens. Clean runs repeat from scratch under both policies.
5. Record each pair's first different token. Compare scores only up to and including that decision, while the input tokens still agree. This panel measures token stability. It contains no answer grades, elapsed-time comparison or physical GPU migration.

## Main result

All 128 clean repeats matched. Before restoration, 18 INT4 and 5 INT8 runs split, with one prompt in common. This leaves 110 and 123 individually eligible prompts. The main analysis uses the **106 prompts eligible at both widths**, each contributing two paired comparisons per cell. The first letter names the clean path. The second names the restored path.

| Clean reference | Restored B | Restored F |
| --- | ---: | ---: |
| B · BF16 | BB 105/212 (49.53%) | BF 122/212 (57.55%) |
| F · FP32 head | FB 109/212 (51.42%) | FF 82/212 (38.68%) |

| Change in disagreement vs BB | Percentage points | Prompt bootstrap 95% interval | Prompts with fewer / same / more splits |
| --- | ---: | ---: | ---: |
| FF · switch both heads | −10.85 | [−18.87, −2.83] | 35 / 56 / 15 |
| BF · switch restored head only | +8.02 | [+1.89, +14.62] | 13 / 67 / 26 |

Switching heads changed the **clean** sequence for 53/128 prompts. Across the 212 comparisons, 45 split only under BB, 22 only under FF, 60 under both and 85 under neither. The same-policy result therefore cannot establish that switching the restored side preserves an existing response.

The [supplementary analysis](analysis.py) averages paired differences over both widths per prompt, then resamples 106 whole prompts with replacement 100,000 times (seed 20261229, percentile bounds). The intervals describe sensitivity to the observed prompt mix. These authored prompts do not estimate a deployment population.

```sh
python -m pip install numpy
python experiments/qwen3_8b/analysis.py
```

## Where and when the output changes

- **Late changes.** An eight-token check after restoration misses 75 of 105 BB splits and 57 of 82 FF splits. A 32-token check misses 28 and 22 respectively. The longest available post-restore window is 50 decisions.
- **Ties.** At the first BB split, 38 pairs have a clean-side tie for first place, 49 a disturbed-side tie and 18 a unique winner on each side. All 45 BB-only splits occur in the tied groups. In four of these 45, FF had already followed a different common prefix. All 18 unique-winner pairs still split under FF. These exploratory groups cannot isolate a single cause.
- **Error size.** INT4 produced a larger maximum deviation in the new KV writes than INT8 on all 106 prompts. On 14 prompts only INT8 split under BB. The largest cache error alone does not order individual outcomes.

### Recognition versus advance warning

On the restored path, flag a step if the gap between the two highest scores is at most 0.125. This exploratory threshold was chosen after viewing the data. Use `--margin` to vary it. The one-step test skips the final observation of every sequence because it has no comparable next step. Three splits for each policy occur immediately after restoration, leaving no previous post-restore step.

| Policy and target | Observed steps | Alerts | Hits / eligible splits |
| --- | ---: | ---: | ---: |
| BB · current token | 7,572 | 437 | 91 / 105 |
| BB · next token | 7,360 | 344 | 5 / 102 |
| FF · current token | 8,141 | 334 | 67 / 82 |
| FF · next token | 7,929 | 265 | 2 / 79 |

A small margin often coincided with a split. Most alerts did not coincide with a split, and few splits were flagged one step in advance. A predictive rule would need independent validation.

## Run a new panel

Use an existing local [Qwen3-8B checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) matching [these file hashes](data/model-manifest.json), a compatible CUDA installation and at least 19.5 GiB of free GPU memory. The script checks local files and never downloads weights. Install a CUDA-enabled Torch build appropriate for your machine first. Run these commands from the checkout.

```sh
python -m pip install ".[hf]"
python experiments/qwen3_8b/run.py --model /path/to/Qwen3-8B --output run.ndjson --limit 8
python experiments/qwen3_8b/run.py --model /path/to/Qwen3-8B --output run.ndjson --resume
kvretrace panel run.ndjson --html my-panel.html --json my-panel.json
```

To test your own prompts, add `--prompts my-prompts.json` on both invocations. Use a JSON array such as `[{"id":"case01","text":"Explain how a compass works."}]` and choose a limit no larger than its length. Each ID must be unique. Omit `--limit` for all prompts. IDs appear in reports, so keep them anonymous. Keep private results outside version control. The runner flushes completed rows and checks their order, contents and environment before resuming. A partial final line fails validation. The public runner is a portable adaptation of the capture script. Hardware and library changes can change exact outputs.

## Integrate a different recorder

```python
import json
from pathlib import Path

from kvretrace import audit_panel, render_panel_html

with open("run.ndjson", encoding="utf-8") as stream:
    report = audit_panel(map(json.loads, stream), restore_after=14, window=8)
print(report["matched"])
Path("review.html").write_text(render_panel_html(report), encoding="utf-8")
```

Use one object per line. The [bundled file](../../src/kvretrace/qwen3_8b.ndjson) is a complete example. This format describes four continuations per width. The simpler [audit format](../../docs/traces.md) accepts pairs of token sequences.

| Field | Meaning |
| --- | --- |
| `prompt` | Unique printable ID, up to 160 characters |
| `identity` | Must be true after independent clean-repeat checks |
| `clean_lengths`, `clean_change` | Generated lengths in B,F order and first B vs F split step, or null if equal |
| `arms` | Exactly two entries keyed by `"4"` and `"8"` |
| Eligible arm | `status` set to `eligible`, `old_kv_linf` equal to zero, nonnegative `new_kv_linf`, and `pulse_lengths` and `pulse_change` analogous to the clean fields |
| `first` inside an eligible arm | BB, BF, FB and FF first split steps, or null through the recorded end. All steps are absolute, one-based generated-token indices |
| `BB_gaps`, `FF_gaps` | Triples of clean top-two margin, pulse top-two margin and maximum absolute logit difference from the first post-restore decision through the first split inclusive or the shared end |
| Early split | Set arm `status` to `early_flip` and supply `step` at or before restoration |
| Clean EOS | Both arms have the same `clean_eos_before_pulse` or `clean_eos_during_pulse` status. Omit clean measurements and identity |

The reader checks that first differences are compatible across all four paths and that each score series covers the required steps. It trusts the recorder's measurements. Extra fields, including optional event details and checkpoint digests, are excluded from the report. The recorded file omits run times and memory counters and contains no token arrays. This supports recomputing the summaries. Independent token verification requires a new model run.

`kvretrace panel -` accepts standard input. The default boundary is after token 14. Use `--restore-after` with external records to change it. Exit codes are 0 for a completed comparison, 2 for invalid data or paths, and 3 for no jointly eligible prompts. The JSON report preserves per-width counts even when a prompt is excluded from the paired grid.
