# Locate the first observed KV difference on a local vLLM worker

Run a public test prompt on a dedicated Linux GPU. Compare a repeated serial request with concurrent copies through their first different token. The worker reads the newly written K and V at the last input position of each prediction. The client checks prompt IDs, request identity, input positions, generated IDs and lengths before comparing any fingerprints.

The tested configuration uses vLLM 0.16.0, a local Qwen3 causal model, BF16, FlashAttention and one GPU. Use synchronous eager scheduling without prefix reuse, speculative decoding or split prefills. The worker depends on version-specific vLLM internals. Other layouts are outside the scope of this experiment.

## Start the test server

Run from the checkout root in the vLLM environment. Set `MODEL` to your local checkpoint. Use a private directory on a Linux filesystem. Worker files contain token IDs that can reveal the input and output.

```sh
umask 077
export KVR_VLLM_TRACE_DIR="$(mktemp -d /tmp/kvr.XXXXXXXX)"
echo "$KVR_VLLM_TRACE_DIR"
export PYTHONPATH="$PWD/experiments/vllm_native"
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_BATCH_INVARIANT=0
vllm serve "$MODEL" --served-model-name kvr-qwen3 --host 127.0.0.1 --port 18142 \
  --dtype bfloat16 --max-model-len 512 --max-num-batched-tokens 512 \
  --max-num-seqs 8 --gpu-memory-utilization 0.86 --generation-config vllm \
  --enforce-eager --no-enable-prefix-caching --attention-backend FLASH_ATTN \
  --no-async-scheduling --worker-cls kvr_worker.ProbeWorker
```

## Collect a paired report

In another terminal on the same machine, copy the printed directory into `KVR_VLLM_TRACE_DIR`. Run from the checkout root with the same user account.

```sh
PYTHONPATH="$PWD/src" python -m kvretrace inspect \
  --endpoint http://127.0.0.1:18142/v1 --model kvr-qwen3 --api completions \
  --prompt "Describe five surprising uses for a bicycle." --concurrency 1,2,4 \
  --max-tokens 64 --token-ids --logprobs --vllm-trace-dir "$KVR_VLLM_TRACE_DIR" \
  --html probe.html --json probe.json
```

Read the serial repeat first. For a single concurrent reply, compare `native.first_kv`, `first_logprob` and `first_token`. Steps and layers start at 1. Step 1 samples only the last prompt position. At step 2 the worker reads the KV just written for the first generated token. Only shared selected tokens have comparable log probabilities.

Each schedule segment includes packed input token counts and zero-based token rows, plus active request counts and request indices. A prefill can contribute many tokens. A client concurrency of four does not guarantee a four-row forward pass. “Aligned” means equal packed widths and token rows.

Restart the server without `--worker-cls kvr_worker.ProbeWorker` and repeat the client command without `--vllm-trace-dir` using fresh output names for an uninstrumented control. Reading back KV can change scheduling. Matching returned text cannot establish identical execution. A first visible difference alone cannot establish its cause or an accuracy loss. Keep the raw traces private and stop the server after testing.
