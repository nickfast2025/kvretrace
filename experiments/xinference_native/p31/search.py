"""At each first split, try measured four-row cache values on the one-row path."""

import argparse
import copy
import hashlib
from pathlib import Path

from cohort import c, compare, emit, generate, load, read
from panel import PLAN, QUESTIONS, SEEDS, plan_hash
from scan import selectors


def inputs(out):
    c.require(read(out / "plan.json") == [dict(plan=PLAN, digest=plan_hash())], "changed plan")
    rows = read(out / "baseline.jsonl")
    c.require(
        [x["key"] for x in rows] == list(QUESTIONS) and all(x["plan"] == plan_hash() for x in rows),
        "incomplete panel",
    )
    return [x for x in rows if x["status"] == "eligible"]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_refs(model, baseline, capture, generate_fn=generate):
    key, step = baseline["key"], baseline["step"]
    refs = {
        w: generate_fn(model, QUESTIONS[key], w, step, capture=capture and w == 1) for w in (4, 1)
    }
    # The 8B runner stores its protocol alongside all rows, unlike 0.6B.
    observed = dict(key=key, **compare(refs))
    if "plan" in baseline:
        observed["plan"] = plan_hash()
    c.require(observed == baseline, "baseline drift: " + key)
    return refs


def schedule(probe, layers=28):
    """Generate a deterministic trace; the same function can also validate saved trials."""
    hits = []
    for spec in selectors(layers):
        r = probe(spec)
        if r["flipped"]:
            hits.append(r)
    individual = [h for h in hits if len(h["spec"]["cols"]) == 1]
    for seed in sorted(individual, key=lambda item: item["n"])[:SEEDS]:
        lo, hi = 0, seed["n"]
        best = seed
        while hi - lo > 1:
            mid = (lo + hi) // 2
            for x, y in ((lo, mid), (mid, hi)):
                trial = probe(dict(cols=seed["spec"]["cols"], span=[x, y]))
                if trial["flipped"]:
                    lo, hi, best = x, y, trial
                    break
            else:
                break
        if hi - lo == 1:
            return best
    return None


def replace(tensors, a, b, spec):
    """Memory is a fresh replay copy. Rows of a,b are [2*layers,heads,history,features]."""
    import torch

    cols = spec["cols"]
    c.require(
        len(set(cols)) == len(cols) and all(0 <= j < len(tensors) for j in cols), "invalid column"
    )
    c.require("span" not in spec or len(cols) == 1, "span requires one column")
    total = 0
    coord = None
    for j in cols:
        t = tensors[j][0]
        c.require(torch.equal(t.view(torch.int16), a[j].view(torch.int16)), "stale replay")
        if "span" not in spec:
            t.copy_(b[j])
            n = c.delta(a[j], b[j])
            if n == 1 and len(cols) == 1:
                coord = [j, *torch.nonzero(a[j] != b[j])[0].tolist()]
        else:
            start, end = spec["span"]
            indices = torch.nonzero(a[j] != b[j])
            c.require(0 <= start < end <= len(indices), "span outside difference set")
            idx = indices[start:end].unbind(1)
            t[idx] = b[j][idx]
            n = end - start
            if n == 1:
                coord = [j, *indices[start].tolist()]
        total += n
    return total, coord


def search(model, baseline, *, layers=28, generate_fn=generate, decide=c.decision):
    import torch

    step = baseline["step"]
    refs = replay_refs(model, baseline, True, generate_fn)
    one, four = refs[1], refs[4]
    length = len(one["prompt"]) + step - 2
    a, b = (r["kv"][:, :, :length] for r in (one, four))
    c.require(one["ids"][: step - 1] == four["ids"][: step - 1], "donor prefix")
    c.require(torch.isfinite(a).all() and torch.isfinite(b).all(), "nonfinite cache")
    saved = one["args"]
    snapshot = torch.stack([t[0] for t in c.columns(saved["past_key_values"])])
    c.require(
        torch.equal(snapshot.view(torch.int16), a.view(torch.int16)), "pre-forward capture drift"
    )
    trials = []

    def probe(spec):
        kwargs = copy.deepcopy(saved)
        ts = c.columns(kwargs["past_key_values"])
        n, coord = replace(ts, a, b, spec)
        if coord is not None:
            words = torch.stack([t[0] for t in ts]).view(torch.int16)
            c.require(
                torch.nonzero(words != a.view(torch.int16)).tolist() == [coord], "not a singleton"
            )
        row = model._model(**kwargs).logits[0, -1].clone()
        choice = decide(
            dict(raw={step: row}, params=one["params"], prompt=one["prompt"], ids=one["ids"]), step
        )
        changed = choice["winner"] != one["ids"][step - 1]
        if n == 0:
            c.require(
                torch.equal(row, one["scores"][0]) and choice == one["decision"], "unpatched replay"
            )
        info = dict(spec=spec, n=n, choice=choice, flipped=changed, score_hash=c.tensor_hash(row))
        if coord is not None:
            info.update(coord=coord, values=[float(t[tuple(coord)]) for t in (a, b)])
        trials.append(info)
        return info

    probe(dict(cols=[]))
    winner = schedule(probe, layers)
    probe(dict(cols=[]))
    c.require(trials[0] == trials[-1], "replay control")
    if winner is not None:
        c.require(winner["n"] == 1 and winner["flipped"] and "coord" in winner, "bad singleton")
    names = {
        str(t): model._tokenizer.decode([t])
        for t in baseline["pair"] + ([winner["choice"]["winner"]] if winner else [])
    }
    return dict(
        key=baseline["key"],
        step=step,
        pair=baseline["pair"],
        labels=names,
        donor=four["decision"],
        donor_hash=four["score_hash"],
        winner=winner,
        trials=trials,
    )


def run(path, out):
    import torch

    rows = inputs(out)
    dest = out / "search.jsonl"
    model = load(path) if rows else None
    with torch.inference_mode(), dest.open("x", encoding="utf8") as f:
        for i, row in enumerate(rows, 1):
            result = search(model, row)
            emit(f, result)
            hit = result["winner"]
            print(
                i,
                len(rows),
                row["key"],
                "step",
                row["step"],
                "hits",
                sum(t["flipped"] for t in result["trials"][1:88]),
                "single",
                hit["coord"] if hit else None,
                flush=True,
            )
    with (out / "lock.json").open("x", encoding="utf8") as f:
        emit(
            f,
            dict(
                plan=plan_hash(),
                baseline=fingerprint(out / "baseline.jsonl"),
                search=fingerprint(dest),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    opts = p.parse_args()
    run(opts.model_path, opts.out)
