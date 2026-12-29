"""Offline reports for measured, single-value KV interventions."""

import json
from collections import Counter
from importlib.resources import files
from pathlib import Path


def summarize_causal(rows):
    """Recompute denominators for the displayed cases, never the original cohort."""
    screened = [r for r in rows if "one" in r and "four" in r]
    hits = [r for r in screened if r.get("replicated")]
    delayed = [r for r in screened if (r.get("reverse_first") or 0) > r["step"]]
    summary = dict(
        questions=len(rows),
        cache_change=sum(bool(r.get("changed_history")) for r in rows),
        eligible=sum(r["status"] == "eligible" for r in rows),
        locked=sum("replicated" in r for r in screened),
        confirmed=len(hits),
        donor_token=sum(r["both_donor_tokens"] for r in hits),
        donor_output=sum(r["both_donor_outputs"] for r in hits),
        delayed_reverse=len(delayed),
        statuses=dict(Counter(r["status"] for r in rows)),
    )
    observations = dict(
        screened=len(screened),
        same_candidates=sum(r["same_candidates"] for r in screened),
        tied={side: sum(r[side]["ties"] > 1 for r in screened) for side in ("one", "four")},
        exactly_one_tied=sum((r["one"]["ties"] > 1) != (r["four"]["ties"] > 1) for r in screened),
        full_changed=sum(r["full_flip"] for r in screened),
        single_without_full=[r["key"] for r in hits if not r["full_flip"]],
        broke_tie=sum(r["one"]["ties"] > 1 and r["after"]["ties"] == 1 for r in hits),
        prompt_hits=sum(r["position"] < r["prompt_len"] for r in hits),
        delayed_verified=sum(bool(r.get("delay")) for r in delayed),
    )
    return summary, observations


def _report(rows, env, *, source, cap, groups, case=None, include_text=False):
    if case is not None:
        rows = [r for r in rows if r["key"] == case]
        if not rows:
            raise ValueError("Unknown case. Run without --case to see available IDs.")
    if not rows:
        raise ValueError("Empty intervention report")
    if not include_text:
        rows = [
            {k: v for k, v in row.items() if k not in {"prompt", "labels", "position_token"}}
            for row in rows
        ]
    summary, observations = summarize_causal(rows)
    return dict(
        schema="kvretrace.causal.v1",
        source=source,
        model=env["model"],
        environment=env,
        cap=cap,
        groups=groups,
        widths=[1, 4],
        answer_graded=False,
        summary=summary,
        observations=observations,
        rows=rows,
    )


def recorded_causal(*, case=None):
    """Explore a recorded Qwen3-8B panel. No model, service or network required."""
    data = json.loads(files("kvretrace").joinpath("causal_8b.json").read_bytes())
    report = _report(
        data["rows"],
        data["environment"],
        source="recorded",
        case=case,
        cap=data["cap"],
        groups=data["groups"],
        include_text=True,
    )
    report["provenance"] = data["provenance"]
    return report


def archive_causal(archive, *, delay=None, case=None, include_text=False):
    """Validate a whole P3.2 data archive before selecting any one case."""
    from .causal_archive import load_archive

    rows, env = load_archive(Path(archive), Path(delay) if delay is not None else None)
    return _report(
        rows, env, source="archive", cap=112, groups=111, case=case, include_text=include_text
    )


def probe_causal(model_path, prompt, *, steps=64, device="auto", include_text=False):
    """Run a bounded search on one local model. No inference service is modified."""
    from .causal_probe import probe_case

    row, env = probe_case(model_path, prompt, steps=steps, device=device, include_text=include_text)
    return _report(
        [row], env, source="local", cap=steps, groups=env["groups"], include_text=include_text
    )
