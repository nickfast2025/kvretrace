"""Independent process. Read locked hits only, with no new position selection."""

import argparse
from pathlib import Path

from cohort import c, emit, generate, load, read
from panel import QUESTIONS, plan_hash
from search import fingerprint, inputs, replay_refs

ORDER = ((1, "self"), (1, "swap"), (1, "undo"), (4, "reverse"), (1, "swap"))


def locked(out):
    rows = inputs(out)
    lock = dict(
        plan=plan_hash(),
        baseline=fingerprint(out / "baseline.jsonl"),
        search=fingerprint(out / "search.jsonl"),
    )
    c.require(read(out / "lock.json") == [lock], "unlocked or changed data")
    searches = read(out / "search.jsonl")
    c.require([x["key"] for x in searches] == [b["key"] for b in rows], "incomplete search")
    for trial, b in zip(searches, rows, strict=True):
        c.require(trial["step"] == b["step"] and trial["pair"] == b["pair"], "changed split")
    return list(zip(rows, searches, strict=True))


def patch(tensors, source, other, coord, action):
    import torch

    c.require(action in {"swap", "self", "reverse", "undo"}, "action")
    j, h, s, k = coord
    n = tensors[0].shape[2]
    before = torch.stack([t[0] for t in tensors]).view(torch.int16)
    c.require(torch.equal(before, source[:, :, :n].view(torch.int16)), "pre-write mismatch")
    cell = tensors[j][0, h, s, k]
    cell.copy_(source[coord] if action == "self" else other[coord])
    middle = torch.stack([t[0] for t in tensors]).view(torch.int16)
    changes = torch.nonzero(middle != before).tolist()
    c.require(changes == ([] if action == "self" else [list(coord)]), "BF16 footprint")
    if action == "undo":
        cell.copy_(source[coord])
    final = torch.stack([t[0] for t in tensors]).view(torch.int16)
    c.require(torch.equal(final, before if action in {"undo", "self"} else middle), "net write")
    return dict(transient=len(changes), net=int(action in ("swap", "reverse")), positions=n)


def verify(model, baseline, screen, *, generate_fn=generate):
    import torch

    refs = replay_refs(model, baseline, False, generate_fn)
    hit = screen["winner"]
    coord = tuple(hit["coord"])
    step, key = baseline["step"], baseline["key"]
    c.require([float(refs[w]["kv"][coord]) for w in (1, 4)] == hit["values"], "frozen values")
    c.require(
        hit["n"] == 1 and hit["flipped"] and coord[2] < len(refs[1]["prompt"]) + step - 2,
        "frozen coordinate",
    )
    c.require(
        refs[1]["score_hash"] == screen["trials"][0]["score_hash"]
        and refs[4]["score_hash"] == screen["donor_hash"],
        "unmodified scores changed",
    )
    trials = []
    for w, action in ORDER:
        target, donor = refs[w], refs[5 - w]

        def edit(ts, t=target, d=donor, mode=action):
            return patch(ts, t["kv"], d["kv"], coord, mode)

        trial = generate_fn(model, QUESTIONS[key], w, step, change=edit)
        meta = trial["meta"]
        c.require(
            trial["prompt"] == target["prompt"] and trial["params"] == target["params"],
            "input change",
        )
        c.require(trial["ids"][: step - 1] == target["ids"][: step - 1], "pre-step drift")
        c.require(
            meta["peers"] == target["meta"]["peers"]
            and torch.equal(trial["scores"][1:], target["scores"][1:]),
            "other row changed",
        )
        n = min(len(trial["ids"]), len(target["ids"]))
        first = c.difference(trial["ids"][:n], target["ids"][:n])
        if first is None and n != max(len(trial["ids"]), len(target["ids"])):
            first = n + 1
        if action in ("self", "undo"):
            c.require(
                meta == target["meta"] and trial["score_hash"] == target["score_hash"],
                "control failure",
            )
        info = dict(
            width=w,
            action=action,
            meta=meta,
            write=trial["write"],
            choice=trial["decision"],
            score_hash=trial["score_hash"],
            first=first,
            donor_token=trial["ids"][step - 1] == donor["ids"][step - 1],
            donor_output=trial["ids"] == donor["ids"],
        )
        trials.append(info)
    swaps = [t for t in trials if t["action"] == "swap"]
    matched = all(
        t["choice"] == hit["choice"] and t["score_hash"] == hit["score_hash"] and t["first"] == step
        for t in swaps
    )
    return dict(
        key=key, step=step, coord=coord, values=hit["values"], trials=trials, replicated=matched
    )


def run(path, out):
    import torch

    cases = [(row, test) for row, test in locked(out) if test["winner"] is not None]
    model = load(path) if cases else None
    with torch.inference_mode(), (out / "confirm.jsonl").open("x", encoding="utf8") as f:
        for i, (row, test) in enumerate(cases, 1):
            result = verify(model, row, test)
            emit(f, result)
            trial = result["trials"][1]
            print(
                i,
                len(cases),
                row["key"],
                result["replicated"],
                trial["donor_token"],
                trial["donor_output"],
                flush=True,
            )
    print("DONE", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    run(opts.model_path, opts.out)
