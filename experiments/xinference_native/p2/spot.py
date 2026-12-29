"""Confirm a frozen, previously screened coordinate on the original prompt. No reselection."""

import argparse
import json
from pathlib import Path

from causal import (
    WIDTHS,
    baseline_record,
    columns,
    controls,
    describe,
    load,
    native,
    require,
    tensor_hash,
)

# V in layer 2. Position 23 (zero-based) holds generated token 4, written predicting 5.
COORD = (3, 0, 23, 21)
EXPECTED = {1: 0.279296875, 4: 0.28125}
ORDER = (
    (1, "self"),
    (1, "late"),
    (1, "undo"),
    (4, "late"),
    (1, "early"),
    (4, "early"),
    (1, "undo"),
    (1, "late"),
    (1, "self"),
)


def swap(tensors, target, donor, action):
    import torch

    j, h, s, k = COORD
    n = tensors[0].shape[2]
    actual = torch.stack([t[0] for t in tensors])
    require(
        torch.equal(actual.view(torch.int16), target[:, :, :n].view(torch.int16)),
        "pre-write mismatch",
    )
    value = tensors[j][0, h, s, k]
    value.copy_(donor[COORD] if action != "self" else target[COORD])
    after = torch.stack([t[0] for t in tensors])
    changed = (after.view(torch.int16) != actual.view(torch.int16)).nonzero().tolist()
    require(changed == ([] if action == "self" else [list(COORD)]), "wrong BF16 footprint")
    if action == "undo":
        value.copy_(target[COORD])
    final = torch.stack([t[0] for t in tensors])
    bits = (final.view(torch.int16) != actual.view(torch.int16)).sum().item()
    require(bits == int(action in ("late", "early")), "unexpected changed words")
    return dict(transient_words=len(changed), net_words=bits, positions=n)


def run(path, output, anchor):
    import torch

    model, prompt = load(path)
    refs = {}
    with torch.inference_mode(), output.open("x", encoding="utf8") as f:

        def save(item):
            print(json.dumps(item, allow_nan=False), file=f, flush=True)

        for w in WIDTHS:
            state, _ = native(model, prompt, w, "base", refs, anchor)
            refs[w] = state
        meta = controls(refs)
        require(meta["prompt_len"] == 20 and meta["tokens"] == [30627, 1293], "different case")
        for w in WIDTHS:
            require(float(refs[w]["kv"][COORD]) == EXPECTED[w], "different donor value")
        save(dict(name="locked", coordinate=COORD, values=EXPECTED, **meta))
        for i, (w, action) in enumerate(ORDER):
            step = 6 if action == "early" else 99
            checks = []

            def callback(kwargs, width=w, mode=action, log=checks):
                log.append(
                    swap(
                        columns(kwargs["past_key_values"]),
                        refs[width]["kv"],
                        refs[5 - width]["kv"],
                        mode,
                    )
                )

            state, record = native(model, prompt, w, action, refs, callback=callback, at=step)
            require(len(checks) == 1, "intervention count")
            info = describe(refs, w, state, record)
            if action in ("self", "undo"):
                require(
                    info["matches_target112"]
                    and tensor_hash(state["kv"]) == tensor_hash(refs[w]["kv"])
                    and info["changed_scores"] == 0,
                    "negative control mismatch",
                )
            info.update(
                index=i,
                before_step=step,
                word_check=checks[0],
                scores_hash=tensor_hash(state["raw"][99]),
            )
            save(info)
            print(w, action, "first", info["first_change"], info["choice"], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--p0", type=Path)
    args = parser.parse_args()
    run(args.model_path, args.output, baseline_record(args.p0) if args.p0 else None)
