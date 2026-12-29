# Test the effect of a single KV value

[Overview](../README.md) · [中文](zh.md) · [Batch comparison](batch.md) · [Service inspection](inspect.md)

Use `kvretrace causal` to ask a narrow question. Given two runs with the same input, can copying one measured historical key or value from one run into the other change a future token? This is an offline intervention. It never edits a server or its weights.

## Explore the recorded run

```sh
kvretrace causal --html causal.html --json causal.json
kvretrace causal --case reason-08
```

The built-in Qwen3-8B panel contains 32 prompts. It starts with the water-jug problem. Each view compares two different runs.

| View | Reference | Change | Result on the water-jug prompt |
| --- | --- | --- | --- |
| Batch only | One row | Same input repeated in four rows, observe row zero | Step 31 changes from `###` to `##` |
| Forward | One row | Copy a measured value from four rows into one row | A single replacement changes step 31 to `##`. Copying the entire history leaves step 31 unchanged |
| Reverse | Four rows | Copy the original one-row value into row zero of four | Choices agree at steps 31 through 51. Step 52 changes from ` and` to ` (` |

The reverse replacement changed one BF16 value from −0.027587890625 to −0.0274658203125. The two raw vocabulary score vectors at the edit step had matching fingerprints. Intermediate steps 32–51 were compared by token ID only. The value remained in the cache. To test explicit prefix restoration instead, use the [temporary perturbation experiment](method.md).

In this run 11 prompts produced identical tokens through step 112 despite measurable KV differences. One prompt differed at prefill, leaving 20 prompts for the history search. Five yielded a replicated single edit. In four, both forward repeats matched the four-row token sequence through step 112. All 20 eligible pairs shared the same two leading candidates at their first split, with tied leaders on exactly one side. The search found five hits in ten cases with a one-row tie and none in ten with a four-row tie. The search direction was fixed and this grouping was exploratory. The counts do not estimate an error rate or establish that ties predict incorrect answers.

## Run a local experiment

Install the optional dependencies with `python -m pip install ".[hf]"`. Supply a local, unquantized, full-attention Qwen3 or Llama safetensors checkpoint. No model download or remote code is requested by the probe.

For the same water-jug prompt with `--model`, see the [Qwen3-8B commands and measured K edit](../experiments/qwen3_8b/live/#water-jug-prompt). The search selected a different coordinate from the recorded V edit above. The reverse results differ.

```sh
kvretrace causal --model ./Qwen3-0.6B --prompt "Explain why warm bread smells different from cold bread in several paragraphs." --steps 112 --device cuda --html edit.html --json edit.json
```

Start with a short prompt. A search can require hundreds of forward calls and several complete generations. The default limit is 64 steps. Use `--prompt-file question.txt` instead of `--prompt` to keep the question out of shell history. The default device is automatic. CPU and CUDA implementations may yield different results. No split or no confirmed edit is a valid observation.

The probe uses a chat template with thinking disabled when available, otherwise raw text. It uses BF16, SDPA, a repetition penalty of 1.1, top-k 40 and top-p 0.95. It keeps at least two candidates for finite score reporting and selects the first of the two highest scores. This local probe and the frozen 8B runner have different execution details. Treat their outputs as separate measurements.

1. Run the prompt once with one row and once with four identical rows. Compare the first row. Stop the analysis if a baseline ends early. A split at the very first token has no incoming history.
2. For a later split, repeat the baselines. Capture historical keys and values preceding that prediction. Replay the single-row decision with unchanged history as a control.
3. Test each layer's K and V together and separately, then all keys, all values and the full history. Narrow at most six responsive individual tensors by subdividing their differing entries. Whole-history edits are one-step tests. Failure to find an individual hit in this search does not exclude other coordinates or interactions.
4. For a hit, hold batch width, prompt and step fixed. Check the physical write footprint. Repeat the replacement twice. A same-value write and a swap immediately undone must preserve the reference. Keep the four-row peers unchanged.
5. Swap the same coordinate in the opposite direction. If the first changed token occurs later, test it twice more with both controls. These repeats reuse the loaded model. They are separate from the independent confirmation process used in the archived panel.

## Audit an existing P3.2 run

```sh
kvretrace causal --archive result.zip --delay follow-up.json --html replay.html --json replay.json
```

Use the full 32-question output of the [frozen P3.2 runner](../experiments/qwen3_8b/p32/README.md). A partial pilot, the executable runner ZIP and arbitrary service logs are incompatible. Supply the optional matching follow-up file to check the delayed reverse repeats. Without it, a recorded delay is displayed as an observation only. Validation covers the full panel before `--case` selection. It checks consistency of the recorded protocol, search, controls, confirmations and counts. It cannot authenticate data or recompute a model from fingerprints.

## Reading an export

- `source` distinguishes recorded, archive and local measurements. `summary` and `observations` apply to selected cases only. `answer_graded` is false.
- `rows[].step` is the first natural batch split, counted from one. `earliest` describes the earliest differing cached position found. It does not identify the cause.
- `one`, `four`, `full` and `after` describe the original one-row, original four-row, full-history and single-value decisions at that step. `ties` counts processed scores sharing first place. Missing scores were not measured.
- For a replicated edit, `layer` starts at one. JSON `head`, `position` and `feature` start at zero. CLI and HTML display coordinates from one. Positions include template tokens. `values` and `words` are ordered one row then four.
- `reverse_first` is the first split against the unmodified four-row run. A null value means no split was seen within the comparison. A missing field means no reverse run. `delay.lag` is the distance from intervention to the first changed token, including the intervention step among the matching choices. `delay.same_step_logits` concerns the edit step only.
- Imported and live reports omit prompts and token strings unless `--include-text` is supplied. Numeric candidate IDs, coordinates, device details and model metadata can still be sensitive. The bundled example includes its public prompts.
- Choose fresh output paths. Exit 0 means a completed comparison, including a valid negative result. Exit 3 means the selected baselines all stopped early. Invalid inputs or failed controls return 2.

For a service endpoint, use [inspect](inspect.md). An HTTP response alone cannot establish which cache coordinate is sufficient to change a token.
