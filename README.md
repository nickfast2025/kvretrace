# KV Retrace

**Trace how a temporary KV cache error survives restoration and changes later tokens.**

[中文](docs/zh.md) · [Experiment protocol](docs/method.md) · [Trace format and CI](docs/traces.md) · [Release](https://github.com/nickfast2025/kvretrace/releases/latest)

We let Qwen3-0.6B read a low-precision prefix for **two decoding steps**. We restored every old key and value and checked them against a clean run. The model generated **47 more identical tokens**. At the next step one run chose `benefits` and the other chose `importance`.

Why the delay? The two steps had written different **new** keys and values, even while the model was choosing the same tokens. Replacing those writes with their clean counterparts recovered the reference sequence through the end of this test.

![Recorded Qwen3-0.6B trace with a verified prefix restoration after step 14, a post-restore peak at step 25 and first changed token at step 62](docs/recovery.png)

## See it offline

Python 3.11+, no runtime dependencies for the demo or trace reader.

```sh
git clone https://github.com/nickfast2025/kvretrace.git
cd kvretrace
python -m pip install .
kvretrace demo --html basil.html
```

Open `basil.html` locally. Hover over a marked step to inspect the next-token score difference and the clean model's lead over the runner-up. The demo uses recorded measurements. It downloads no model.

| Step | What happened in this trace |
| --- | --- |
| 13–14 | Read the old prefix after one simulated INT4 round trip. New writes remained BF16. |
| 15 | First decision after restoration. Maximum absolute logit difference **0.578**. |
| 25 | The difference reached **1.281**, or 2.22× the first post-restore value. Both runs still chose the same token. |
| 62 | The difference was smaller, **0.516**, but the baseline's lead was just 0.125. The chosen tokens differed. |

That ratio describes the observed rebound in this example. The gap fluctuated and was larger during the intervention. A token change alone says nothing about which answer is better.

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

Already have traces from your own engine? Supply [paired generated IDs](docs/traces.md) to measure the delay and check recovery. Optional score labels let you track losses separately from gains. The aggregate reader runs on CPU. The live probe simulates numerical effects on one device and makes no throughput or cross-device transport claims.

[MIT](LICENSE) · Feedback is welcome via [issues](https://github.com/nickfast2025/kvretrace/issues). Please use synthetic tokens for bug reports. Raw traces may reveal text.
