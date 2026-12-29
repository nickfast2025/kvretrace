"""Compare batch widths on a shared token path. Forward taps and cache writes are separate."""

import json
from importlib.resources import files

from .batch_probe import run_batch_probe


def _first(steps, key):
    for s in steps:
        point = s[key]
        if point is not None:
            prefix, _, module = point.partition(".")
            return {
                "step": s["index"],
                "layer": int(prefix[1:]) if module else None,
                "point": point,
                "elements": s["different_elements"][point],
            }
    return None


def _summarize(run, gold):
    steps = run["steps"]
    scored = [s for s in steps if s["reference"] is not None]
    last = scored[-1]
    changed = next((s["index"] for s in scored if s["reference"] != s["observed"]), None)
    return {
        "first_forward": _first(steps, "first"),
        "first_kv": _first(steps, "first_kv"),
        "first_score": next((s["index"] for s in scored if s["logit_elements"]), None),
        "first_choice": changed,
        "reference_correct": None if gold is None else last["reference"] == gold,
        "observed_correct": None if gold is None else last["observed"] == gold,
    }


def _report(data):
    for case in data["cases"]:
        for run in case["runs"]:
            run["summary"] = _summarize(run, case["gold"])
    return data


def _record(row, run, meta):
    # The recorded task scored only the final forced suffix token. Missing
    # earlier decisions must not be counted as matching predictions.
    for i, (token, step) in enumerate(zip(meta["tail"], run["steps"], strict=True), 1):
        step.update(
            index=i, input=token, reference=None, observed=None, scores=[], logit_elements=None
        )
    tokens = meta["tokens"]
    labels = sorted(tokens, key=tokens.get)
    scores = [
        {"id": tokens[label], "label": label, "ref": a, "test": b}
        for label, a, b in zip(labels, row["clean_scores"], run.pop("scores"), strict=True)
    ]
    run["steps"][-1].update(
        reference=tokens[row["clean"]],
        observed=tokens[run.pop("answer")],
        scores=scores,
        logit_elements=sum(s["ref"] != s["test"] for s in scores),
    )
    run["stop"] = "forced_suffix"
    return run


def recorded_batch(*, case=None, widths=None):
    """Load the selected Qwen3-8B diagnostic cases. No model or network required."""
    with files("kvretrace").joinpath("batch_8b.ndjson").open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        selected = meta["widths"] if widths is None else list(widths)
        if not selected or any(type(w) is not int or w not in meta["widths"] for w in selected):
            raise ValueError(f"Recorded test widths available: {sorted(meta['widths'])}")
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate test widths")
        cases = []
        for row in map(json.loads, stream):
            if case is not None and row["id"] != case:
                continue
            runs = {r["width"]: r for r in row["runs"]}
            cases.append(
                {
                    "id": row["id"],
                    "selection": row["selection"],
                    "prompt": row["prompt"],
                    "options": row["options"],
                    "gold": meta["tokens"][row["gold"]],
                    "runs": [_record(row, runs[w], meta) for w in selected],
                }
            )
    if not cases:
        raise ValueError("Unknown recorded case. Omit --case to see all case IDs.")
    return _report(
        {
            "schema": "kvretrace.batch.v1",
            "model": meta["environment"]["model"],
            "source": "recorded",
            "reference_width": meta["reference_width"],
            "protocol": meta["protocol"],
            "trace_sha256": meta["trace_sha256"],
            "gate_sha256": meta["gate_sha256"],
            "environment": meta["environment"],
            "cases": cases,
        }
    )


def probe_batch(
    model_path, prompt, *, reference_width=16, widths=(1, 2, 15), steps=8, device="auto"
):
    """Trace a local model. The returned dict contains prompt and decoded token text."""
    return _report(
        run_batch_probe(
            model_path,
            prompt,
            reference_width=reference_width,
            widths=widths,
            steps=steps,
            device=device,
        )
    )
