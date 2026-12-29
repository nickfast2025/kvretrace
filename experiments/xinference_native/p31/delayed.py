"""Optional post-hoc follow-up of delayed reverse effects, kept separate from primary counts."""

import argparse
from pathlib import Path

from audit import audit
from cohort import c, emit, generate, load, read
from confirm import locked, patch
from panel import QUESTIONS
from search import fingerprint, replay_refs


def delayed_keys(summary):
    return [
        row["key"]
        for row in summary["rows"]
        if row.get("reverse_first") is not None and row["reverse_first"] > row["step"]
    ]


def first_change(a, b):
    n = min(len(a), len(b))
    return c.difference(a[:n], b[:n]) or (n + 1 if len(a) != len(b) else None)


def verify_delay(model, b, s, primary):
    refs = replay_refs(model, b, False)
    target, donor = refs[4], refs[1]
    key, step = b["key"], b["step"]
    hit = s["winner"]
    coord = tuple(hit["coord"])
    c.require([float(refs[w]["kv"][coord]) for w in (1, 4)] == hit["values"], "changed values")
    c.require(target["score_hash"] == s["donor_hash"], "changed reference scores")
    rev = next(t for t in primary["trials"] if t["action"] == "reverse")
    records = []
    for mode in ("undo", "reverse", "self", "reverse"):

        def edit(ts, action=mode):
            return patch(ts, target["kv"], donor["kv"], coord, action)

        r = generate(model, QUESTIONS[key], 4, step, change=edit)
        first = first_change(r["ids"], target["ids"])
        expected = rev if mode == "reverse" else target
        c.require(
            r["meta"]["peers"] == target["meta"]["peers"]
            and r["ids"][: step - 1] == target["ids"][: step - 1],
            "peer/prefix",
        )
        exact = r["meta"] == expected["meta"] and r["score_hash"] == expected["score_hash"]
        if mode != "reverse":
            c.require(exact and first is None, "failed reverse control")
        pair = None
        if first and first <= min(len(target["ids"]), len(r["ids"])):
            pair = [seq["ids"][first - 1] for seq in (target, r)]
        records.append(
            dict(
                action=mode,
                meta=r["meta"],
                score_hash=r["score_hash"],
                first=first,
                write=r["write"],
                pair=pair,
                exact=exact,
            )
        )
    return dict(key=key, step=step, coord=coord, trials=records)


def run(path, out):
    import torch

    keys = delayed_keys(audit(out))
    cases = {b["key"]: (b, s) for b, s in locked(out)}
    confirmed = {r["key"]: r for r in read(out / "confirm.jsonl")}
    print("POST_HOC", keys, flush=True)
    model = load(path) if keys else None
    with torch.inference_mode(), (out / "delayed.jsonl").open("x", encoding="utf8") as f:
        emit(f, dict(post_hoc=True, keys=keys, source=fingerprint(out / "confirm.jsonl")))
        for key in keys:
            result = verify_delay(model, *cases[key], confirmed[key])
            emit(f, result)
            print(
                key,
                result["step"],
                [(t["first"], t["exact"]) for t in result["trials"]],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    opts = p.parse_args()
    run(opts.model_path, opts.out)
