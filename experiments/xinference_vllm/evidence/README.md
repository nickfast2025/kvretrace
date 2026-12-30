# Concurrent chat replies on two Qwen3 models

How long can a reply agree with the serial run after the first visible KV difference?
On Qwen3-8B, a water-jug reply matched for **41 tokens** even though the newest
V fingerprint already differed at step 2 in layer 1. Another request in the
same two-client wave had a K difference at step 2 and matched through token 64.
At that step the worker processed 43 packed token rows for the first request
and 2 for the other, compared with 1 in the serial run. This pattern repeated
in both rounds. Client concurrency alone does not specify the worker batch.
The observations establish timing, leaving the cause of the split open.

## Inspect the saved evidence

Run from the repository root after installing KV Retrace. These commands work
offline without model weights or a GPU.

```sh
E=experiments/xinference_vllm/evidence
kvretrace view "$E/qwen3-8b/probe-1.json" --html water.html
kvretrace view "$E/qwen3-0.6b/probe-1.json" --html bicycle.html
python experiments/xinference_vllm/compare_runs.py "$E/qwen3-8b/control-1.json" "$E/qwen3-8b/probe-1.json"
python -m unittest discover -s tests -p test_xiv_evidence.py
```

Open the first report at `water` and the second at `bicycle`. Each folder
contains two rounds of `control-N.json` (observer off) and `probe-N.json`
(observer on). The `control` field *inside* each case is its serial repeat.
Both services used the public alias `kvretrace-qwen3`. Check the model and
run settings in [the 8B audit](qwen3-8b/audit.json) or
[the 0.6B audit](qwen3-0.6b/audit.json). See the [GPU protocol](../REPRODUCE.md)
to collect new observations.

## What changed

| Model and GPU | Traced steps | Layers | Pairs with KV differences | Replies with a token change | Matched through stop | Matched only through the limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B · RTX 4090 | 4,148 | 36 | 72/72 | 20/72 | 26/72 | 26/72 |
| Qwen3-0.6B · RTX 4070 Laptop | 4,400 | 28 | 72/72 | 4/72 | 24/72 | 44/72 |

Only the following prompts changed. Each count compares concurrent replies with
that round's serial reference. Positions start at 1.

| Model and prompt | Two clients | Four clients |
| --- | --- | --- |
| 8B · `water` | 2/4 at token 42 | 8/8 at token 42 |
| 8B · `zh-summary` | 2/4 at token 26 | 8/8 at token 11 |
| 0.6B · `bicycle` | 4/4 at token 19 | 0/8 through token 64 |

The 8B water-jug responses all reached the 64-token limit. In the Chinese
explanation, the serial replies stopped normally while all four-client replies
reached the limit. On 0.6B the two-client bicycle replies diverged after a
layer-2 K and V difference at step 2. With four clients the generated prefix
matched throughout the window despite a KV difference.

Only addition and identifier extraction had exact answer strings. On the traced
concurrent replies, 8B matched 24/24 and 0.6B matched 12/24. The smaller model
consistently returned `39 + 40 = 79.` for the target `79`, including in serial
runs. Neither model gained or lost an exact match under concurrency. The other
four prompts were ungraded. These are repeated observations on six prompts,
with different hardware for each model. They cannot establish a general error
rate or rank model reliability.

## Controls and limits

Xinference 5.1.0 served one vLLM 0.16.0 replica using BF16, eager execution,
synchronous scheduling, FlashAttention, temperature zero, thinking off and
prefix caching off. Each deployment had one excluded warm-up and two rounds.
Each round issued two serial requests and waves of two and four clients for
each prompt. Round two reversed prompt and wave order. That gives 48 requests
per round, 96 per mode and **192 per model**. The 72 comparison pairs come
from the concurrent requests in probe mode alone.

All 192 requests per model matched an engine event. The test host independently
decoded each model's 96 traced replies. Both rounds matched across modes on
visible text, finish reason and input/output token counts, preserving duplicates
within a wave. Only the probe recorded token choices and worker observations.
Each step sampled fingerprints at the newest input position. The first mismatch
cannot quantify error magnitude or isolate a particular kernel.

Client medians in milliseconds pool the two rounds within each mode.

| Model | All requests, off → on | Four clients, off → on |
| --- | ---: | ---: |
| Qwen3-8B | 1,249.53 → 1,334.04 | 1,353.58 → 1,554.12 |
| Qwen3-0.6B | 1,012.69 → 1,097.48 | 1,027.72 → 1,169.90 |

Observer-off always ran first. Host load, synchronization and client validation
can affect these times. The comparison cannot isolate observer overhead.

The report files retain public prompts, replies and derived comparisons.
Raw logs, worker fingerprints, token sequences, credentials and internal
request IDs stayed on the test host. Replaying a report checks its summaries
and visible comparisons. A new deployment is required to check the raw traces.
