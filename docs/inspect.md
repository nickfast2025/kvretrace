# Check an OpenAI-compatible test service

[Overview](../README.md) · [中文](zh.md) · [Local layer probes](batch.md)

Use `kvretrace inspect` with a test deployment you control. It sends real requests unless you specify `--dry-run`. Model weights and GPU libraries are unnecessary on the client. Use the served model UID on Xinference. Use the configured model name for a direct vLLM server. Server versions vary in which optional fields they support.

## Plan and run

```sh
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompts examples/inspect.ndjson --concurrency 1,2,4 --dry-run
kvretrace inspect --endpoint http://localhost:9997/v1 --model my-model --prompts examples/inspect.ndjson --concurrency 1,2,4 --html service.html --json service.json
```

The example file has two prompts, giving at most 16 requests and 1,024 requested output tokens with the default cap of 64. The dry run validates the configuration without connecting, verifying credentials or estimating prices. Use new export filenames. Start small on an isolated test service.

Set the API base including any `/v1` prefix. The default client appends `/chat/completions` and sends one user message. For plain text use `--api completions`, which appends `/completions`. Both use non-streaming generation with temperature zero and one output. Use `--api-key-env TEST_SERVICE_KEY` to read a bearer key from that environment variable. Use HTTPS outside a trusted local test setting. The direct client bypasses environment proxies, refuses redirects, verifies HTTPS certificates, limits responses to 4 MiB and never retries. `--timeout` sets the socket timeout in seconds.

For one question, replace `--prompts` with `--prompt "Describe five surprising uses for a bicycle."`. For several questions supply UTF-8 JSON Lines.

```json
{"id":"addition","prompt":"What is 39 + 40? Reply with just the integer.","expected":"79"}
{"id":"bicycle","prompt":"Describe five surprising uses for a bicycle."}
```

Keep IDs unique and free of sensitive information. The optional `expected` field enables exact string matching after stripping surrounding whitespace. Only completed pairs with `finish_reason=stop` and nonblank visible replies are graded. This rule suits short, constrained answers. It cannot measure the semantic quality of prose.

## What the client measures

1. Process prompts one at a time. For each prompt, send two serial requests. An unstable or inconclusive control skips concurrent comparisons for that prompt.
2. For each requested level above one, release that many identical copies together. The client records maximum overlap in its own HTTP call intervals. Each level runs once. Two serial controls always run, even when 1 is omitted. Levels must be distinct and between 1 and 64.
3. Compare each reply with the first serial response. An HTTP failure in the control or an entirely failed group stops further traffic. Partial group failures remain visible. Totals exclude failed and inconclusive comparisons from the denominator. Each group contains correlated copies of one prompt. Count changed prompts separately from changed replies.
4. HTML and JSON omit the endpoint, key, raw token arrays, prompts, targets and response text by default. Model names and case IDs are visible. `--include-text` exports prompts, optional targets and visible responses. Review before sharing. The service itself receives every prompt.

### Optional evidence

For an isolated, operator-controlled Xinference 5.1.0 worker, the [experimental local probe](../experiments/xinference_native/README.md) adds `--xi-trace-dir`. It requires Qwen3 on the tested Transformers 4.57.3 legacy batch path. It reports the physical batch rows and per-layer newest-position KV fingerprints through the first differing prediction. Private worker files contain recoverable tokens. The observer may affect scheduling. Use it only for local diagnostics.

* `--token-ids` requests `return_token_ids`. Verify support before enabling it. Positions in `first_token` are one-based positions in the raw generated ID arrays. If IDs are missing, unusable, conflict with the reported count, or include separately signaled reasoning, compare only the visible text. `first_char` counts Unicode code points starting at one. Never infer token positions by re-tokenizing a returned string. Different available prompt IDs invalidate the pair.
* `--logprobs` requests selected-token log probabilities. Combine with `--token-ids`. Only aligned, complete arrays can populate `first_logprob`, the first change in the log probability of a shared selected token before a token split. This does not measure the full logit vector or a top-two margin.
* `cached_tokens` is the service-reported prompt reuse count when present. Its source can include native prefix reuse or a KV handoff. It cannot establish which cache path was taken.
* A length difference after a normal stop counts at the first unmatched position. A shorter unfinished prefix or incompatible termination status without an observed difference is inconclusive. Matching capped responses establish agreement only within the returned window.

### Compare scores on a direct vLLM service

Run this against an isolated service that supports [return_token_ids](https://docs.vllm.ai/en/v0.16.0/serving/openai_compatible_server/). Replace the model name and address. Use `--api chat` for chat completions. Do not pass `--xi-trace-dir` to a vLLM deployment.

```sh
kvretrace inspect --endpoint http://127.0.0.1:8000/v1 --model my-model \
  --api completions --prompts examples/inspect.ndjson --concurrency 1,2,4 \
  --max-tokens 112 --token-ids --logprobs --html scores.html --json scores.json
```

Read the two serial controls first. A score difference there means even a serial repeat varied. Check a single client slot in the details before relating two changes. The earliest score difference and earliest token difference in a group can come from different replies.

| Per-reply evidence | Meaning |
| --- | --- |
| `logprob_steps: null` | Token IDs or aligned scores unavailable on at least one side. |
| `logprob_steps: 0` | Both arrays were available but the first selected tokens differed. |
| Positive `logprob_steps` | Count of shared tokens checked. A null `first_logprob` here means exact agreement in the returned scores over those steps. |
| `max_logprob_delta` | Largest absolute difference over those same steps, or null if none were comparable. |

For example, if tokens first differ at step 53, compare scores only through step 52. A nonzero difference can be tiny. It does not imply a wrong answer. `total.logprob` counts valid concurrent pairs as `measured`, `no_shared_tokens` or `unavailable`. Among measured pairs, `changed` counts any score difference and `changed_with_matching_output` counts the subset with matching output. `control_drift` separately counts matching serial controls with differing scores. Score differences alone do not fail the output gates. Reports omit the original score arrays.

For step and layer information, use the [experimental vLLM worker](../experiments/vllm_native/README.md) on an isolated local test server. Add `--vllm-trace-dir` and `--token-ids` on the client. This mode checks actual packed input rows and the newest KV position on each prediction. An ordinary HTTP endpoint cannot provide that evidence on its own.

#### Local vLLM integration check

On one RTX 4070 Laptop GPU we used vLLM 0.16.0, PyTorch 2.9.1+cu128 and Qwen3-0.6B in BF16. The isolated server used eager execution, FlashAttention, no prefix caching, a 512-token context and up to eight sequences. We restarted it with `VLLM_BATCH_INVARIANT=1` and repeated the checks. Each run used its own serial reference.

With the two prompts in `examples/inspect.ndjson`, we ran both completions and chat with a 112-token cap in orders 1,2,4 and 1,4,2. With batch invariance off, selected-token logprobs varied in 48/48 concurrent comparisons, and generated IDs changed in 30/48. With it on, neither difference was observed in 48 comparisons. The serial text itself changed across settings for the bicycle completion and the addition chat. No answer was graded in this capped comparison.

In the bicycle completion with batch invariance off, the first score difference was at step 2 and the first different token was at step 22 in both orders. A separate 16-token run only caught the score difference. These are correlated replies to two prompts on one setup. The service check cannot establish a KV mechanism or predict a deployment's accuracy.

### Compare actual worker paths

With `--xi-trace-dir` the same inspection also compares physical batch width and row at **each** shared prediction. This adds no HTTP requests. The HTML shows one example per wave, preferring paired token splits and then KV drift. Its batch, KV and token positions all come from that same reply. Expand the worker table to see every slot. Client slots, prediction steps and layers start at one. Physical worker rows start at zero and widths may include padding.

In JSON, `native.schedule` describes one observation window. Its last step is the first paired token split, or the final paired prediction if no split was observed. Distinct sequences that use the same set of widths can still differ.

| Field | Interpretation |
| --- | --- |
| `status` | `aligned` if both fields agree throughout, `row_only` for a row difference at equal widths, `batch_changed` for any width difference even if a row differed earlier |
| `segments` | First step and every transition, each with two widths and two row indices in reference, test order |
| `first_batch`, `first_row` | Independent first mismatches, or null if none in the checked window |
| `aligned_steps` | Number of consecutive matching predictions from the start |
| `first_kv_aligned` | Whether both fields matched through the first observed KV mismatch. Null if no KV mismatch was observed |

`total.schedule` groups valid concurrent pairs into aligned, batch changed, row only or unknown. Missing paths, including plain HTTP or older exports, cannot establish alignment. `split_aligned` and `split_unaligned` count paired ID changes. A normal stop before the other sequence ends is reported separately in `stop_boundaries`. `kv_without_output_change` counts matching outputs with observed KV drift. `control_drift` counts serial controls with matching outputs but different worker paths or KV fingerprints. Review such controls before interpreting the concurrent run. Existing exit codes still evaluate output behavior.

Matching widths and rows do not verify other batch members, kernel choice or the cause of a change. A difference in physical paths can be useful evidence about the effect of concurrency. To isolate other factors, repeat with matching paths. The native comparison only sees the latest input position at each prediction.

### Reading a result

The CLI shows the earliest position in each test group. Open the standalone bilingual HTML file to see per-request evidence. JSON uses schema `kvretrace.inspect.v1`. Each case has a reference, repeat control and an ordered list of waves. Slots refer to the client submission order. No engine row, GPU batch size, layer or root cause can be inferred from client overlap. Routing, cache state, kernels, request timing and other activity may all change. The local `batch` probe is a separate controlled experiment.

| Exit | Meaning |
| --- | --- |
| 0 | Dry run or comparable test completed. Without a gate, changes are reported without failing. |
| 1 | `--fail-on divergence` detected a changed reply, or `--fail-on loss` detected the loss of an exact target string match. |
| 2 | Invalid inputs, configuration or export path. |
| 3 | Incomplete evidence, unstable control, failed request, missing overlap or no comparisons. A loss gate also requires all comparisons to be graded. |

Inconclusive evidence takes precedence over a gate failure. A text-only comparison can satisfy the divergence gate. For a strict ID-only policy require `total.token_pairs == total.comparisons` and a nonzero denominator in the JSON as well.

## Python

```python
from kvretrace import inspect_service

plan = inspect_service(
    "http://localhost:9997/v1",
    "my-model",
    [{"id": "q1", "prompt": "Name a primary color."}],
    concurrency=[1, 2, 4],
    dry_run=True,
)
print(plan)
```

## Read a saved inspection

Use an `inspect --json` export to regenerate the same standalone bilingual timeline. This runs offline. Choose a new HTML path for each report.

```sh
kvretrace view service.json --html replay.html
kvretrace view experiments/xinference_vllm/evidence/qwen3-8b/probe-1.json --html water.html
```

The timeline opens the first prompt with a token split. Labels give the number of clients and the slot in submission order. Green means all generated IDs through that step matched the serial reference. Red starts with the first different ID and continues even if an individual later token matches. A different normal stop is labeled at the boundary. A length limit only establishes what happened inside the observed window. Long rows show up to 64 steps near the first split or KV observation.

An underline marks the first difference in a sampled KV fingerprint. A box marks the first different token ID. A serial worker drift warning means the two serial replies matched but internal observations differed. Text-only, failed and inconclusive comparisons have no token grid. Exact-match grades require a supplied target and completed visible replies. Reports exported with `--include-text` can contain sensitive prompts and replies. Keep those reports private.

## Xinference integration check

For **Xinference 5.1.0 with vLLM 0.16.0**, use the [single-replica walkthrough](../experiments/xinference_vllm/README.md). Local chat inspection with `--xi-vllm-log` verifies the engine event, replica index and usage per request. Adding `--xi-vllm-trace-dir` checks the engine's final token sequence against the sampled worker steps and the reply text digest. The two direct worker flags target different protocols. This experiment requires a dedicated local deployment.

The [six-prompt panel](../experiments/xinference_vllm/REPRODUCE.md) starts isolated observer-off and observer-on deployments. [Both recorded models](../experiments/xinference_vllm/evidence/) matched across modes by output group in both rounds. On Qwen3-8B the four-client median rose from 1,353.58 to 1,554.12 ms (14.8%). The fixed run order and scheduling effects make this a descriptive comparison. The experimental probe depends on vLLM internals and can affect timing.

### Transformers backend

We tested the authenticated chat and text completions endpoints of a local Xinference 5.1.0 deployment with one Qwen3-0.6B replica, the Transformers 4.57.3 backend, BF16, thinking disabled and an RTX 4070 Laptop GPU. This configuration provided visible text without aligned generated IDs, even when we requested IDs and log probabilities. A missing bearer credential produced HTTP 401 and stopped the check after one request.

To reproduce the window comparison, set `XI_BASE` to the API base including `/v1`, `XI_UID` to the model UID and `XI_KEY` to a test bearer credential. The following examples use a public prompt. Each command sends up to six requests, including two serial controls.

```sh
for limit in 64 512
do
  kvretrace inspect --endpoint "$XI_BASE" --model "$XI_UID" --api-key-env XI_KEY \
    --prompt "Describe five surprising uses for a bicycle." --concurrency 1,4 \
    --max-tokens "$limit" --include-text --html "chat-$limit.html" --json "chat-$limit.json"
done
```

In the original 1,2,4,16 run and a repeat with the concurrent levels reversed, all four copies at concurrency four matched the serial text through the 64-token cap. The short reply was 300 characters. With a 512-token cap, the serial and concurrent replies ended normally and shared the same first 467 characters. Character 468 changed the wording from `expeditions` to `long-distance trips`. Check the actual shared prefix before comparing different limits. A change in the limit can itself affect scheduling. The same split position is not required for successful integration.

`total.compared_cases` counts prompts with at least one valid concurrent comparison. `total.capped_pairs` counts valid pairs with at least one length-limited reply. The legacy JSON field `correct` records literal target matching only. A formatted answer can contain the right number yet fail that check. Treat repeated copies as correlated. This exercise provides no population error rate or attribution to a specific cache mechanism.
