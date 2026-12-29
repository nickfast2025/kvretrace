# Locate the first visible difference across batch sizes

[Overview](../README.md) · [中文快速上手](zh.md)

Two runs can select the same token even when their internal values differ. Compare a target row against copies of itself, keeping the prefix and each input token fixed. Inspect the first observed change in the forward pass, new KV writes, scores and decisions separately. These observations narrow down where to investigate. Establishing causation requires a controlled intervention.

## Start with a recorded comparison

```sh
kvretrace batch --html batch.html --json batch.json
kvretrace batch --case addition-129 --widths 15,2
```

Open the HTML file locally. Use the language button for Chinese or English. Choose a case, switch the test batch size and select an input step. Expand the count below the step table to inspect each changed observer. The CLI prints the first selected case and the available case IDs. Both exports contain all selected comparisons. Choose new output paths for each run.

| Example at 16 vs 15 rows | First forward difference | New writes | Decision |
| --- | --- | --- | --- |
| `addition-129` | Step 3, layer 3 input normalization | Layer 3 K and V differ | 79 changes to 89 |
| `second_smallest-000` | Step 2, block 22 output | First at layer 23 | Scores change, choice stays D |
| `maximum-000` | Step 3, final normalization | Match | All four scores match |
| `lookup-000` | None observed | Match | All four scores match |

The [bundled measurements](../src/kvretrace/batch_8b.ndjson) record Qwen3-8B on an RTX 4080 SUPER. The first line contains the environment, source archive hashes, answer token IDs and suffix. Each subsequent line contains one question with all test widths. Of 14 questions, 10 had previously changed choice during a replay experiment and 4 were controls. These selected examples cannot estimate a general error rate.

* Prefill the original 16-row batch once, then copy the target row's intact prefix to every position of each new batch. Compare row zero against a 16-copy reference. Its four scores matched the original batch. The reference's self-comparison is excluded.
* Read three fixed tokens in order, a newline, `Answer` and `:`. Score the four space-prefixed option letters only after the third input. Equal maxima are resolved by the smaller token ID. The winning letter determines the numeric answer.
* Observe embeddings, intermediate modules in layers 1–3, all 36 block outputs, final normalization and the new key and value of each layer. A block-output difference at layer 22 cannot localize a particular module inside that layer.
* No cache quantization or repair occurs during this comparison. The archived run checked the instrumented final hidden state and scores against an uninstrumented pass.

## Probe a local model

See the [Qwen3-8B live comparison](../experiments/qwen3_8b/live/#arithmetic-prompt) for the same arithmetic prompt with full-vocabulary decoding. All four widths selected C (89) first, including the reference. A repeatable choice can still be wrong.

```sh
python -m pip install ".[hf]"
kvretrace batch --model ./Qwen3-0.6B --prompt-file prompt.txt --reference 16 --widths 1,2,15,16 --steps 8 --device auto --html local.html --json local.json
```

Use an existing unquantized, full-attention Qwen3 or Llama safetensors directory. Loading is local only with remote code disabled. Provide a UTF-8 prompt file or `--prompt`. Output files include the original prompt, token text and IDs. Check them before sharing.

The local probe uses BF16 and eager attention. Prefill all but the last prompt token once at width one. Each width pair gets separate copies of that prefix. The first measured input is the last prompt token. Compare row zero at every step, feeding the shared greedy token back until the first disagreement, common EOS or step limit. Each pair reruns the reference. Include the reference size among the test widths to check repeatability. If that control differs, investigate run-to-run instability before attributing differences to width.

The probe records module outputs throughout every layer, including available Q/K norms, and the actual current-position K/V. It scores the full vocabulary and retains the union of the two highest candidates per side for display. Local prompts have no answer key. The recorded four-choice task and local free generation have different scoring rules.

Memory increases with prefix length and the sum of the two widths. Start with a short prompt. The hooks and synchronization add overhead, so use an uninstrumented run for latency measurements. This test isolates repeated rows under one backend. A production scheduler can also change row contents, padding and kernels.

## Read the result programmatically

```python
from kvretrace import probe_batch, recorded_batch, render_batch_html

report = recorded_batch(case="addition-129", widths=[15, 2])
for run in report["cases"][0]["runs"]:
    print(run["width"], run["summary"])
```

The same format is returned by `probe_batch(model_path, prompt, reference_width=16, widths=[1, 2], steps=8)`. The schema is `kvretrace.batch.v1`. Step and layer numbers start at one.

| Field on a run | Meaning |
| --- | --- |
| `summary.first_forward` | Earliest step and first forward tap in execution order, with the layer number, point name and count of differing BF16 bit patterns. Embeddings and final normalization have a null layer. |
| `summary.first_kv` | Earliest step with different current-position cache writes, ordered by layer and then K before V. K/V are read back separately from forward taps. |
| `summary.first_score` / `first_choice` | First **scored** step with differing logits or a differing selected token ID. Null means no such event was observed. |
| `summary.reference_correct` / `observed_correct` | Correctness of each final choice against the known key. Null for free generation. |
| `steps[].different_elements` | Nonzero difference counts at observed points. The observation coverage depends on the probe. |
| `steps[].logit_elements` | Count of numerically different scores over the scored set. Null on an unscored input. |
| `stop` | Fixed suffix completed, first changed choice, EOS or step limit. |

A report only covers the observed steps and hooks. Token IDs or text alone cannot locate an internal difference. Use the local probe to collect the missing observations.
