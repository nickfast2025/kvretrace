# KV Retrace

**Same model, same question, no sampling. Why can changing the batch size change the answer?**

[中文](docs/zh.md) · [Single-value experiments](docs/causal.md) · [Batch diagnostics](docs/batch.md) · [Service checks](docs/inspect.md) · [Trace format and CI](docs/traces.md)

## Two requests, two different outcomes

In one two-client wave on **Xinference + vLLM, Qwen3-8B**, both replies first showed a KV difference at step 2, layer 1. One followed the serial reply for 41 tokens and changed at **token 42**. The other matched through the 64-token limit. The worker processed 43 packed input rows for one request and 2 for the other at step 2.

![Two requests first show KV drift at step 2. Only the second reply changes its output at token 42.](docs/service-steps.png)

Green means the generated prefix matches the serial reference. Red marks a different prefix. An underline marks the first observed KV difference. Answer correctness is graded separately when a target is available. The timeline shows when a difference appeared, leaving its cause open.

[Explore both models offline](experiments/xinference_vllm/evidence/) · [Run on one GPU](experiments/xinference_vllm/REPRODUCE.md) · [Test your endpoint](docs/inspect.md)

## What happens when the batch changes?

In a recorded Qwen3-8B test, we asked **39 + 40**. We reused the same uncompressed prefix, fed three fixed tokens and scored four options. We varied how many copies of the question ran together.

| Batch size | First observed difference from 16 rows | Answer |
| --- | --- | --- |
| 16 | Reference | **79** |
| 15 | Step 3, layer 3 | **89** · two options tied |
| 2 | Step 2, layer 2 | **79** |

**Consistency and correctness are separate checks.** In a [live RTX 4090 test with `--model`](experiments/qwen3_8b/live/), the same prompt used full-vocabulary decoding. Every batch size picked C (89) first. All eight generated tokens matched across batch sizes, even though the correct option was D (79). The two tests used different decoding protocols and GPUs.

**Batching for throughput** can change matrix shapes. The GPU may then add terms in a different order, slightly changing [floating-point rounding](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations). When two candidates are close, a tiny difference can change the winner. KV Retrace shows where a difference first becomes visible and whether it changes the choice. This example does not identify a specific kernel or measure an error rate.

**Saving GPU memory** can affect a run in two different ways. [Quantizing the cache](https://huggingface.co/docs/transformers/en/kv_cache#quantized-cache) rounds stored values. If KV space runs short, [vLLM can pause and recompute a request](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption). The new batch may have a different shape. We varied batch size directly here, without quantization or memory pressure.

## Try a real case without a GPU

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace view experiments/xinference_vllm/evidence/qwen3-8b/probe-1.json --html water.html
kvretrace batch --html batch.html
kvretrace causal --html causal.html --json causal.json
```

Open **water.html** and expand `water` to inspect the two replies above. In **batch.html**, switch between 15 and 2 rows to inspect the arithmetic example. All three reports use recorded runs and need only Python 3.11+ to generate. No weights are downloaded.

**Can one measured difference matter?** In **causal.html**, the water-jug prompt first split at step 31 when we compared one row with four. As a separate test, we kept four rows and copied one cached BF16 value from the single-row run into the first row before step 31. The full raw score vector still had the same fingerprint at that step. The next **21 token choices matched**. At step 52 the original four-row run chose ` and` and the edited run chose ` (`. Two more runs reproduced the split. Neither control changed the output. Switch between the three views or filter the 32 recorded comparisons.

![Qwen3-8B water-jug example with the batch split at step 31 and the edited four-row run first differing at step 52](docs/causal.png)

**What reproduced on the live model?** [Four fresh Qwen3-8B processes](experiments/qwen3_8b/live/#water-jug-prompt) found the same layer 4 key. Copying that one value into the single-row run changed step 31 from `###` to `##` and matched the four-row reference for all 112 tokens. The reverse edit showed no split through step 112. The step 52 result above belongs to a different edit, a layer 1 value.

| Question | Command |
| --- | --- |
| Could one measured difference change a token? | [`kvretrace causal`](docs/causal.md) |
| Which step and layer first showed a difference? | [`kvretrace batch`](docs/batch.md) |
| Do responses change under concurrent requests? | [`kvretrace inspect`](docs/inspect.md) |
| Where did a recorded reply first diverge? | [`kvretrace view`](docs/inspect.md#read-a-saved-inspection) |
| Does a temporary low-precision read affect later tokens? | [`kvretrace demo` and `probe`](docs/method.md) |
| Do my paired traces pass a regression check? | [`kvretrace audit`](docs/traces.md) |

The edited value stayed in the cache. This case measures a change in token choice, with no answer grading. The separate restoration experiment below tests what happens after the disturbed prefix is replaced.

## What happens after restoring the prefix?

We let Qwen3-0.6B read a low-precision prefix for **two decoding steps**. We restored every old key and value and checked them against a clean run. The model generated **47 more identical tokens**. At the next step one run chose `benefits` and the other chose `importance`.

Why the delay? The two steps had written different **new** keys and values, even while the model was choosing the same tokens. Replacing those writes with their clean counterparts recovered the reference sequence through the end of this test.

![Recorded Qwen3-0.6B trace with a verified prefix restoration after step 14, a post-restore peak at step 25 and first changed token at step 62](docs/recovery.png)

```sh
kvretrace demo --html basil.html
kvretrace panel --html panel.html --json panel.json
```

Open `basil.html` locally. Hover over a marked step to inspect the next-token score difference and the clean model's lead over the runner-up. The demo uses recorded measurements. It downloads no model.

At steps 13–14 the model read the old prefix after one simulated INT4 round trip. New writes remained BF16. After restoring the old prefix, we measured the largest absolute logit difference across the vocabulary and the clean winner's lead over the runner-up.

| Step | Max logit difference | Clean lead | What happened |
| ---: | ---: | ---: | --- |
| 15 | 0.578 | 6.188 | First decision after restoration. Both runs chose the same token. |
| 25 | 1.281 | 7.375 | Post-restore peak, 2.22× the first value. The tokens still matched. |
| 62 | 0.500 | 0.125 | The difference was smaller, but the winner changed. |

That ratio describes the observed rebound in this example. The gap fluctuated and was larger during the intervention. A token change alone says nothing about which answer is better.

## Check an OpenAI-compatible test service

Use the standard-library client to test a deployment you control. For a Xinference endpoint, replace `my-model` with the launched model UID. Preview the workload before sending traffic.

```sh
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompts examples/inspect.ndjson --concurrency 1,2,4 --dry-run
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompts examples/inspect.ndjson --concurrency 1,2,4 --html service.html --json service.json
```

Two serial replies establish a repeat control. For each stable prompt the client sends concurrent copies and compares each reply against the first. Native generated token IDs enable token positions when available. Text-only responses provide Unicode character positions. Client concurrency alone cannot establish GPU batch size, cache path or layer location. See the [service inspection guide](docs/inspect.md) for supported fields, exit codes and limitations.

On a [direct vLLM service](docs/inspect.md#compare-scores-on-a-direct-vllm-service), add `--token-ids --logprobs` to see whether the selected tokens received different scores even when the returned text matched. The report distinguishes identical scores, missing evidence and a split at the first token.

## Where did a batch-size change first show up?

Open `batch.html`. On the same **39 + 40** prompt, 16 identical rows picked **79**. With 15 rows the first two inputs matched at every observed point. On the third input, 20 components differed at layer 3's input normalization output. The two leading choices tied, and the smaller token ID won **89**. Switch to 2 rows. The first visible difference moves to step 2, yet both batches pick **79**.

Select a step to see its candidate scores and expand the changed components by layer. The report separates forward differences, newly written K/V, score changes and changed choices. The [batch diagnostic guide](docs/batch.md) describes the 14 selected examples, coverage limits, and local Qwen3 and Llama probes.

```sh
python -m pip install ".[hf]"
kvretrace batch --model ./Qwen3-0.6B --prompt "The capital of France is" --reference 16 --widths 1,2,15,16 --steps 8 --html local.html
```

The local probe follows greedy decisions until the first different token, EOS or the step limit. Local HTML and JSON include the prompt and token text. Review them before sharing.

## Does a more precise output head restore the original response?

Open `panel.html` to explore **128 new Qwen3-8B prompts**. Change the reference and the conclusion reverses. In 106 prompts the clean and disturbed sequences still agreed at restoration for both simulated KV precisions. Each contributes an INT4 and an INT8 comparison.

| Clean head | Restored head | Pairs with a different token by step 64 |
| --- | --- | ---: |
| BF16 | BF16 | 105/212 (49.5%) |
| FP32 | FP32 | 82/212 (38.7%) |
| BF16 | FP32 | 122/212 (57.5%) |

Switching both output heads reduced disagreement. **Keeping the original BF16 reference and switching only the restored side increased it.** Even the clean run changed on 53/128 prompts when its output head changed. This measures token agreement. We did not grade answer quality.

Filter by which policy split, inspect the runner-up margin on both paths, or change `--window` to see how many late splits a short check misses. The [full experiment](experiments/qwen3_8b/README.md) includes the four-way comparison, prompt-level uncertainty, local GPU runner and input format for `kvretrace panel run.ndjson`.

## Reproduce the intervention

The optional local probe runs five greedy paths with shared prefixes where possible. It measures drift **only while both paths have the same inputs**. This keeps later differences in wording from contaminating the numerical comparison.

```sh
python -m pip install ".[hf]"
kvretrace probe /path/to/Qwen3-0.6B --device cuda --label Qwen3-0.6B --id basil --prompt "Write a short guide to growing basil indoors." --bits 4 --start 12 --duration 2 --max-new-tokens 64 --html live.html
```

Use a local full-attention Qwen3 or Llama checkpoint with safetensors. A matching checkpoint and settings still allow hardware-dependent differences. Try `--bits 16` as the identity control. See the [measurement protocol](docs/method.md) for model hashes, caveats and a second trace with a tie.

## How often would a short check miss a change?

```sh
kvretrace demo --case rainbow --html rainbow.html
kvretrace demo --study --window 8 --html study.html
kvretrace audit examples/traces.ndjson --window 2 --json summary.json
```

In a separate [three-model study](docs/method.md#three-model-study), 208 pairs were still aligned and generating at restoration. Of 49 later divergences, **34 first appeared beyond eight tokens**. One eligible answer lost credit and one gained credit. The three models shared questions. These are descriptive counts for one intervention.

The one loss first diverged at **+10**, outside the eight-token check. Across the 49 observed divergences, a 32-token check would still have missed 10. Choose a window using full traces from your own workload.

## Test a change in your engine

If you develop KV compression or cache recovery, record three runs per prompt under the same decoding settings. Save generated token IDs for a clean baseline, a clean repeat and the run with temporary perturbation. Include the restoration step. The [trace format](docs/traces.md) describes optional measurements and scores.

- **Inference engineers** can compare deviations in the restored prefix and new writes. Token IDs alone locate the first change. To trace its numerical origin, also record KV and logit measurements.
- **Release engineers** can use `--fail-on missed` to flag late changes or `--fail-on loss` with paired scores to flag lost answers. Check unstable controls and excluded cases before interpreting a pass.

The reader runs locally on CPU. Reports omit token arrays and retain the labels you supply. The live probe simulates numerical effects on one device and makes no throughput or cross-device transport claims.

[MIT](LICENSE) · Feedback is welcome via [issues](https://github.com/nickfast2025/kvretrace/issues). Please use synthetic tokens for bug reports. Raw traces may reveal text.
