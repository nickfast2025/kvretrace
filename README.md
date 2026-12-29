# KV Retrace

**Find where two inference runs diverge. Test whether changing a single KV cache value changes a later token.**

[中文](docs/zh.md) · [Single-value experiments](docs/causal.md) · [Batch diagnostics](docs/batch.md) · [Service checks](docs/inspect.md) · [Trace format and CI](docs/traces.md)

## Try a real case without a GPU

In a Qwen3-8B run we changed one cached BF16 value before step 31. The full raw score vector still had the same fingerprint at that step. The next **21 token choices matched**. At step 52 the original run chose ` and` and the edited run chose ` (`. Two more runs reproduced the split. Neither control changed the output.

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace causal --html causal.html --json causal.json
```

Open **causal.html** in a browser. It starts on the water-jug prompt. Switch between the batch comparison, forward edit and reverse edit. Select another prompt or filter the 32 recorded comparisons. Python 3.11+ is sufficient for recorded reports. No weights are downloaded.

![Qwen3-8B water-jug example with the batch split at step 31 and the edited four-row run first differing at step 52](docs/causal.png)

| Question | Command |
| --- | --- |
| Could one measured difference change a token? | [`kvretrace causal`](docs/causal.md) |
| Which step and layer first showed a difference? | [`kvretrace batch`](docs/batch.md) |
| Do responses change under concurrent requests? | [`kvretrace inspect`](docs/inspect.md) |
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
kvretrace batch --html batch.html --json batch.json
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
