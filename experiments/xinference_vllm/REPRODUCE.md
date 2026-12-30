# Reproduce a concurrent chat comparison

Use [the recorded 0.6B and 8B reports](evidence/README.md) for a CPU-only
walkthrough. The steps below collect fresh evidence from one local GPU.
[panel.py](panel.py) starts its own Xinference services on loopback. It does
not need a running server, credentials or changes to an existing installation.

## Prepare a test host

Use a dedicated Linux or WSL environment with a single visible NVIDIA GPU
supporting native BF16 and FlashAttention. Run from the root of a checkout.
Activate a Python 3.12 environment with `xinference-local` beside its
Python executable. Use Xinference 5.1.0, vLLM 0.16.0,
PyTorch 2.9.1 and Transformers 4.57.3 installed together. The recorded
environments also used xoscar 0.13.0 and FastAPI 0.136.3. The worker and
output hooks depend on vLLM internals. Other versions need separate validation.

Choose a local unquantized Qwen3 checkpoint with its original tokenizer,
configuration, safetensors files and shard index if sharded. Verify its
provenance before use. The runner loads one model at a time and leaves
dependency installation and checkpoint downloads to the operator.

| Checkpoint | Layers | Suggested GPU | vLLM memory fraction | Evidence |
| --- | ---: | --- | ---: | --- |
| Qwen3-0.6B | 28 | 8 GB | 0.48 | [RTX 4070 Laptop](evidence/qwen3-0.6b/audit.json) |
| Qwen3-8B | 36 | 24 GB | 0.86 | [RTX 4090](evidence/qwen3-8b/audit.json) |
| Qwen3-14B | 40 | 48 GB | 0.86 | Experimental profile, no recorded run |

## Collect one panel

Set `MODEL` to a checkpoint directory. Use a private Linux filesystem for
`OUT` that honors owner-only permissions. On WSL, a directory under
`$HOME` works even when the checkout lives on a mounted drive.

```bash
export PYTHONPATH="$PWD/src"
MODEL=/path/to/Qwen3-8B
OUT="$HOME/kvretrace-runs"
PANEL=experiments/xinference_vllm/panel.py

python -Bu "$PANEL" --model "$MODEL" --out "$OUT" --check-only
```

Look for `CHECK_OK`. Preflight checks the environment, local file names,
model metadata and available GPU memory. It does not start a service,
verify weight contents or guarantee the model will fit. The 14B profile
requires at least 36 GiB total device memory. Every profile also requires
its memory fraction plus 0.35 GiB free.

```bash
python -Bu "$PANEL" --model "$MODEL" --out "$OUT"
```

For a shorter startup check, append `--pilot` to that command. It runs
addition and bicycle once per mode, 32 measured requests in total.
The pilot omits the 8B water-jug case. Each invocation creates a new
`xiv-*` directory. The runner stops the test services and leaves the host
running.

## What runs

1. Start an isolated Xinference home, create a local test account, and
   deploy one vLLM replica. Use BF16, eager execution, synchronous
   scheduling, FlashAttention, temperature zero, a 512-token context and
   64 generated tokens at most. Thinking and prefix caching are disabled.
2. Exclude one warm-up. For each of six public prompts, run two serial
   controls, then send concurrent copies in groups of two and four. Reverse
   the order of both prompts and groups in round two.
3. Stop the first deployment and repeat with a fresh home and the worker
   observer enabled. Both modes match each reply to one engine event. The
   observer also checks actual prompt IDs, generated IDs and the newest
   KV position at each sampled step. The runner separately decodes traced
   replies with the local tokenizer and checks them against the HTTP text.
4. Compare visible text, finish reason and input/output token counts by
   prompt and concurrency, preserving duplicates regardless of reply order.
   A full run has 192 measured requests per model, including 96 observed
   requests and 72 observed concurrent comparisons.

## Read the results

Open `probe-1.html` in the directory printed after `REPORTS`. A full run
also has `probe-2.html`. Use `audit.json` for versions, deployment settings, layer and
step counts. To repeat the visible comparison for one round, set `R` to
that printed directory and run the following command.

```bash
R=/path/to/xiv-XXXXXXXX/reports
python experiments/xinference_vllm/compare_runs.py "$R/control-1.json" "$R/probe-1.json"
```

For a completed panel, exit code 0 means both modes matched on the checked
outputs in every round. Code 3 means a comparison differed or was invalid.
Read `compare-*.json` and preserve the run. An exception can leave partial
reports. Inspect the corresponding private server log locally.

The within-mode `changed` count compares concurrent replies with the serial
reference. A successful observer check is compatible with a nonzero count.
Exact string matches measure only the two specified targets. A token split
can reflect a wording change. GPU readback can affect scheduling, and the
control deployment always runs first. Expect hardware and load to affect
timings and split positions.

**Share only reviewed files from `reports/`.** They contain prompts and
visible replies. Keep the sibling `control/` and `probe/` directories private.
They contain service state, logs, internal request IDs and recoverable token
sequences. The runner retains them on the test host.
