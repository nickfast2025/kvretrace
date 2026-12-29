"""Exploratory fixed-step screen, followed by a fresh Xinference rollout for selected hits."""

import argparse
import copy
import json
from pathlib import Path

from causal import (
    SPLIT,
    WIDTHS,
    baseline_record,
    columns,
    controls,
    decision,
    delta,
    describe,
    load,
    native,
    require,
    tensor_hash,
)


def selectors(layers=28):
    for layer in range(layers):
        j = 2 * layer
        for cols in ((j, j + 1), (j,), (j + 1,)):
            yield dict(cols=list(cols))
    yield dict(cols=list(range(0, layers * 2, 2)))
    yield dict(cols=list(range(1, layers * 2, 2)))
    yield dict(cols=list(range(layers * 2)))


def write(kwargs, baseline, source, spec):
    """Rebuild the chosen row from original storage. Patches contain measured donor values only."""
    import torch

    tensors = columns(kwargs["past_key_values"])
    length = len(baseline["prompt"]) + SPLIT - 2
    cols = spec["cols"]
    require(len(set(cols)) == len(cols) and all(0 <= j < 56 for j in cols), "column bounds")
    require(all(t.shape[2] == length for t in tensors), "wrong time")
    a = baseline["kv"][:, :, :length]
    b = source["kv"][:, :, :length]
    changed = 0
    for j in cols:
        actual = tensors[j][0]
        require(torch.equal(actual, a[j]), "stale state")
        if "range" in spec:
            require(len(cols) == 1, "range needs a single K or V column")
            lo, hi = spec["range"]
            index = torch.nonzero(a[j] != b[j])
            require(0 <= lo < hi <= len(index), "difference index")
            xyz = index[lo:hi].unbind(dim=1)
            actual[xyz] = b[j][xyz]
            require(torch.equal(actual[xyz], b[j][xyz]), "failed sparse write")
        else:
            actual.copy_(b[j])
            require(torch.equal(actual, b[j]), "failed column write")
        changed += delta(actual, a[j])
    if "range" in spec:
        require(changed == hi - lo, "write count")
    return changed


def replay(model, refs, inputs, width, save):
    import torch

    target, donor = refs[width], refs[5 - width]
    original = target["ids"][98]
    peers = None
    p = len(target["prompt"])
    length = p + 97
    saved = inputs[width]
    require(target["ids"][:98] == donor["ids"][:98], "unmatched prefix")
    require(
        torch.equal(
            torch.stack([t[0] for t in columns(saved["past_key_values"])]),
            target["kv"][:, :, :length],
        ),
        "capture mismatch",
    )
    require(saved["input_ids"].shape == (width, 1), "wrong input")
    counter = 0

    def probe(spec, phase):
        nonlocal peers, counter
        counter += 1
        args = copy.deepcopy(saved)
        num = write(args, target, donor, spec)
        logits = model._model(**args).logits[:, -1]
        if peers is None:
            require(
                not spec["cols"] and torch.equal(logits[0], target["raw"][99]), "invalid replay"
            )
            peers = logits[1:].clone()
        else:
            require(torch.equal(logits[1:], peers), "peer logits changed")
        row = logits[0].clone()
        result = decision({**target, "raw": {99: row}}, 99)
        if not spec["cols"]:
            require(
                torch.equal(row, target["raw"][99]) and result["winner"] == original,
                "unpatched replay drift",
            )
        record = dict(
            phase=phase,
            width=width,
            spec=spec,
            changed_values=num,
            choice=result,
            flipped=result["winner"] != original,
            score_hash=tensor_hash(row),
        )
        save(record)
        return record

    probe({"cols": []}, "baseline")
    hits = []
    for spec in selectors():
        r = probe(spec, "screen")
        if r["flipped"]:
            require(r["changed_values"] > 0, "control changed")
            hits.append(r)
    print(width, "screen", len(hits), "hits", flush=True)

    # Exploratory search only. A failed split does not rule out smaller sufficient sets.
    def size(r):
        return r["changed_values"]

    singles = [r for r in hits if len(r["spec"]["cols"]) == 1]
    candidates = list(hits)
    for seed in sorted(singles, key=size)[:6]:
        col = seed["spec"]["cols"]
        lo, hi = 0, size(seed)
        while hi - lo > 1:
            middle = (lo + hi) // 2
            for x, y in ((lo, middle), (middle, hi)):
                r = probe(dict(cols=col, range=[x, y]), "narrow")
                if r["flipped"]:
                    candidates.append(r)
                    lo, hi = x, y
                    break
            else:
                break
        if hi - lo == 1:
            break
    probe({"cols": []}, "repeat")
    print(
        width,
        "probes",
        counter,
        "smallest tested hit",
        min(map(size, candidates), default=None),
        flush=True,
    )
    if not candidates:
        return
    best = min(candidates, key=size)
    spec = best["spec"]
    changed = []

    def confirm(kwargs):
        changed.append(write(kwargs, target, donor, spec))

    state, record = native(
        model, prompt=target["question"], width=width, name="focus", refs=refs, callback=confirm
    )
    info = describe(refs, width, state, record)
    require(changed == [size(best)], "confirmation write")
    require(
        info["first_change"] == 99 and info["token99"] == best["choice"]["winner"],
        "confirmation token",
    )
    require(tensor_hash(state["raw"][99]) == best["score_hash"], "confirmation logits")
    require(
        torch.equal(
            state["kv"][:, :, :length],
            torch.stack([t[0] for t in columns(_edited(saved, target, donor, spec))]),
        ),
        "confirmation history",
    )
    result = dict(phase="confirmed", spec=spec, changed_values=changed[0], **info)
    if changed[0] == 1:
        coords = (state["kv"][:, :, :length] != target["kv"][:, :, :length]).nonzero()
        require(len(coords) == 1, "not a singleton")
        j, h, s, k = coords[0].tolist()
        result["scalar"] = dict(
            layer=j // 2 + 1,
            part="KV"[j % 2],
            head=h,
            position=s,
            feature=k,
            original=float(target["kv"][j, h, s, k]),
            donor=float(donor["kv"][j, h, s, k]),
        )
    save(result)
    print("CONFIRMED", width, spec, changed, info["token99"], flush=True)


def _edited(saved, target, donor, spec):
    check = copy.deepcopy(saved)
    write(check, target, donor, spec)
    return check["past_key_values"]


def main(path, output, anchor):
    import torch

    model, prompt = load(path)
    refs = {}
    inputs = {}
    with torch.inference_mode(), output.open("x", encoding="utf8") as f:

        def save(item):
            print(json.dumps(item, allow_nan=False), file=f, flush=True)

        for width in WIDTHS:

            def capture(kwargs, w=width):
                inputs[w] = copy.deepcopy(kwargs)

            state, info = native(model, prompt, width, "base", refs, anchor, callback=capture)
            refs[width] = {**state, "question": prompt}
        save(dict(phase="controls", **controls(refs)))
        for width in WIDTHS:
            replay(model, refs, inputs, width, save)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--p0", type=Path)
    opts = parser.parse_args()
    main(opts.model_path, opts.output, baseline_record(opts.p0) if opts.p0 else None)
