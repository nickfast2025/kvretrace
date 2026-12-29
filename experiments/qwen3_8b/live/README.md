# Qwen3-8B with the public KV Retrace CLI

[中文概述](../../../docs/zh.md) · [Measurements](observations.json) · [Tested source](https://github.com/nickfast2025/kvretrace/tree/6435239613446286460938aa985ddcb4dbf30908)

We loaded Qwen3-8B on one RTX 4090 with KV Retrace 0.3.0. Two runs each started one fresh `batch` process and two fresh `causal` processes. These are repeats of **two prompts**, with no sampling, cache quantization or induced memory pressure. They measure repeatability on this setup and cannot estimate a population error rate.

## Arithmetic prompt

For **39 + 40**, `batch --model` shared a prefilled prefix and scored the full vocabulary at each step. The first generated token was ` C` (ID 356) for every width. Reading the options gives C = 89 and D = 79, so **every width made the same wrong choice**. This is a manual check of the first option. The CLI leaves free generation ungraded.

| Rows compared with 16 | First visible forward difference | First new KV difference | First score difference | First token change |
| --- | --- | --- | --- | --- |
| 16 (repeat control) | None | None | None | None |
| 15 | None | None | None | None |
| 2 | Step 1, layer 1 `gate_proj` (4,284) | Step 1, layer 2 K (356) | Step 1 | None |
| 1 | Step 1, layer 1 `q_proj` (8) | Step 1, layer 1 K (342) | Step 1 | None |

Parentheses count differing components at the indicated observation point. “None” covers the eight observed steps. The two batch JSON exports were byte-identical.

The [built-in example](../../../docs/batch.md) used an RTX 4080 SUPER, three fixed suffix tokens and a choice among four option letters. Here the last prompt token was the first measured input and the model generated freely. The step counts and answers cannot isolate a hardware effect.

## Water-jug prompt

The four `causal --model` JSON exports were byte-identical. One row and the first of four identical rows first chose different tokens at step 31. Before that prediction, 4,247,643 historical KV components differed. The probe then held the one-row batch size fixed.

| Step 31 comparison | Top scores after processing | Selected token |
| --- | --- | --- |
| One row | 33.5, 33.5 | `###` |
| First of four rows | 33.5, 33.25 | `##` |
| One row with all historical KV from the first of four rows | 33.5, 33.5 | `###` |
| One row with one K component from row zero | 33.75, 33.5 | `##` |

The copy changed one BF16 key at **layer 4, KV head 3, input position 13, component 10**, counting from one and including the chat template. Its value changed from 0.01422119140625 to 0.0101318359375. In the JSON, layer numbers start at one and head, position and component indices start at zero.

Each process ran the forward edit twice, verified that only one component changed, wrote back the original value as a control and separately undid a swap before inference. The [probe](../../../src/kvretrace/causal_probe.py) found that the edited sequence matched the first of four rows for all 112 token IDs. It saved the equality flag `both_donor_outputs`. The full sequences are unavailable for offline comparison. The entire-history test covered step 31 only.

The reverse K edit showed no token change through step 112. The [earlier step 52 split](../../../docs/causal.md) was a reverse edit of a **layer 1 V** in a separate search. One K was sufficient to change the forward decision here. The experiment does not establish a unique cause, a delay common to both edits, or whether either solution measured four liters correctly.

## Inspect or repeat

The [measurement file](observations.json) includes the environment, the two public prompts, a compact extract from the batch report and one copy of the water-jug report. The hashes refer to the original CLI JSON exports. We ran BF16 inference with TF32 disabled on Python 3.12.3, Torch 2.12.1+cu130 and Transformers 4.57.3. Peak allocated GPU memory was 15.845 GiB for the batch probe and 15.503 GiB for each water-jug probe. Memory requirements can vary.

From the repository root with KV Retrace installed, run the following to create a new `live-8b` directory. This first step needs no GPU. It keeps the prompts byte-for-byte intact, including the final colon in the arithmetic prompt.

```sh
python - <<'PY'
import json
from pathlib import Path
from kvretrace import render_causal_html

data = json.loads(Path("experiments/qwen3_8b/live/observations.json").read_bytes())
out = Path("live-8b")
out.mkdir()
for name, text in {
    "addition.txt": data["batch_extract"]["prompt"],
    "water.txt": data["water"]["rows"][0]["prompt"],
    "recorded-key.html": render_causal_html(data["water"]),
}.items():
    (out / name).write_bytes(text.encode("utf-8"))
PY
```

Open `live-8b/recorded-key.html` to inspect the K edit. To measure again, use a compatible CUDA environment with the [local checkpoint](../data/model-manifest.json) and the HF extra. Each invocation loads the weights anew. The batch probe uses eager attention and the causal probe uses SDPA.

```sh
set -e
export NVIDIA_TF32_OVERRIDE=0
model=./Qwen3-8B
for run in 1 2; do
  dir="live-8b/run-$run"
  mkdir "$dir"
  kvretrace batch --model "$model" --device cuda --prompt-file live-8b/addition.txt \
    --reference 16 --widths 16,15,2,1 --steps 8 --html "$dir/batch.html" --json "$dir/batch.json"
  for probe in water repeat; do
    kvretrace causal --model "$model" --device cuda --prompt-file live-8b/water.txt \
      --steps 112 --include-text --html "$dir/$probe.html" --json "$dir/$probe.json"
  done
  cmp "$dir/water.json" "$dir/repeat.json"
done
cmp live-8b/run-1/batch.json live-8b/run-2/batch.json
cmp live-8b/run-1/water.json live-8b/run-2/water.json
```

Check that 16 vs 16 is stable before interpreting other widths. `cmp` checks repeatability on your setup, including version metadata. A different split, coordinate or no split can be a valid result on another setup. The commands include the public prompts in the reports.
