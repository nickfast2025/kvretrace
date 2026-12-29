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
* `--logprobs` requests selected-token probabilities. Combine with `--token-ids`. Only aligned, complete arrays can populate `first_logprob`, the first change in the log probability of a shared selected token before a token split. This does not measure the full logit vector or a top-two margin.
* `cached_tokens` is the service-reported prompt reuse count when present. Its source can include native prefix reuse or a KV handoff. It cannot establish which cache path was taken.
* A length difference after a normal stop counts at the first unmatched position. A shorter unfinished prefix or incompatible termination status without an observed difference is inconclusive. Matching capped responses establish agreement only within the returned window.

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

## Xinference integration check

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
