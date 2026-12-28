"""Compare generated IDs and summarize the observable window after restoration."""

import json
import math
from importlib.resources import files
from itertools import zip_longest

_KEYS = (
    "n",
    "unstable",
    "eligible",
    "diverged",
    "missed",
    "lost",
    "gained",
    "scored",
    "back_tested",
    "back_restored",
    "ended",
    "early",
    "tied",
)


def first_difference(left, right):
    """Return the first one-based mismatch, including length differences, or None."""
    return next(
        (i for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=object()), 1) if a != b),
        None,
    )


def _label(value, name):
    if type(value) is not str or not value.strip() or not value.isprintable() or len(value) > 160:
        raise ValueError(f"{name} must be a printable string of 1 to 160 characters")
    return value


def _tokens(row, key):
    seq = row.get(key)
    if not isinstance(seq, list) or not seq or any(type(t) is not int or t < 0 for t in seq):
        raise ValueError(f"{key} must be a nonempty array of nonnegative token IDs")
    return seq


def _score(row):
    if "base_ok" not in row and "pulse_ok" not in row:
        return "unscored"
    if any(type(row.get(k)) is not bool for k in ("base_ok", "pulse_ok")):
        raise ValueError("Provide both base_ok and pulse_ok as booleans or neither")
    return (("miss", "gain"), ("loss", "kept"))[row["base_ok"]][row["pulse_ok"]]


def _nonnegative(x):
    return type(x) in (int, float) and 0 <= x <= 1e100 and math.isfinite(x)


def _measurements(row, first, step, length):
    """Keep numerical scalars only and never compare after the first changed token."""
    points = row.get("signal", [])
    if not isinstance(points, list):
        raise ValueError("signal must be a list")
    valid = []
    for p in points:
        if not isinstance(p, dict):
            raise ValueError("Expected an object in signal")
        s = p.get("step")
        if type(s) is not int or not 1 <= s <= length or (first and s > first):
            raise ValueError("signal outside the shared input prefix")
        if valid and valid[-1]["step"] + 1 != s:
            raise ValueError("signal steps must be consecutive")
        if p.get("flip") is not (s == first):
            raise ValueError("signal flip disagrees with token IDs")
        if not all(_nonnegative(p.get(k)) for k in ("linf", "margin")):
            raise ValueError("Invalid logit difference or margin")
        valid.append({k: p[k] for k in ("step", "linf", "margin", "flip")})
    old, new = row.get("old_kv_linf"), row.get("new_kv_linf")
    if not all(x is None or _nonnegative(x) for x in (old, new)):
        raise ValueError("Invalid KV measurement")
    if not valid and old is None and new is None:
        return {}
    result = {"signal": valid, "old_kv_linf": old, "new_kv_linf": new}
    after = [p for p in valid if p["step"] > step]
    if after and after[0]["step"] == step + 1:
        peak = max(after, key=lambda p: p["linf"])
        result.update(first_gap=after[0]["linf"], peak_gap=peak["linf"], peak_step=peak["step"])
    return result


def _case(row):
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    model = _label(row.get("model"), "model")
    ident = _label(row.get("id"), "id")
    step = row.get("restore_after")
    if type(step) is not int or step < 1:
        raise ValueError("restore_after must be a positive integer")
    base, copy, pulse = (_tokens(row, key) for key in ("base", "copy", "pulse"))
    tied = row.get("tied")
    if tied is not None and type(tied) is not bool:
        raise ValueError("tied must be a boolean or null")
    outcome = _score(row)
    stable = base == copy
    first = first_difference(base, pulse)
    if not stable:
        status = "unstable"
    elif min(len(base), len(pulse)) <= step:
        status = "ended"
    elif first is not None and first <= step:
        status = "early"
    else:
        status = "eligible"
    eligible = status == "eligible"
    delay = first - step if eligible and first is not None else None
    back = None
    if "back" in row:
        repaired = _tokens(row, "back")
        if eligible and repaired[:step] != base[:step]:
            raise ValueError("back must match base through restoration")
        if delay is not None:
            back = repaired == base
    sustained = None
    if "full" in row:
        full = _tokens(row, "full")
        if full[:step] != pulse[:step]:
            raise ValueError("full must match pulse through restoration")
        sustained = first_difference(base, full)
    if first is None and outcome in ("loss", "gain"):
        raise ValueError("Identical token traces have conflicting scores")
    measurements = _measurements(row, first, step, min(len(base), len(pulse)))
    signal = measurements.get("signal")
    # A zero clean margin proves a tie. A positive one leaves the other arm unknown.
    if delay is not None and signal and signal[-1]["flip"] and signal[-1]["margin"] == 0:
        if tied is False:
            raise ValueError("tied=false conflicts with zero clean margin at divergence")
        tied = True
    return {
        "model": model,
        "id": ident,
        "restore_after": step,
        "control_ok": stable,
        "status": status,
        "eligible": eligible,
        "delay": delay,
        "first": first,
        "full_first": sustained,
        "tied": tied if delay is not None else None,
        "outcome": outcome,
        "back": back,
        **measurements,
    }


def _summarize(cases, window, source):
    if type(window) is not int or window < 0:
        raise ValueError("window must be a nonnegative integer")
    if not cases:
        raise ValueError("No records to audit")
    models, seen = {}, set()
    for c in cases:
        key = (c["model"], c["id"])
        if key in seen:
            raise ValueError(f"Duplicate model/id: {key}")
        seen.add(key)
        counts = models.setdefault(c["model"], dict.fromkeys(_KEYS, 0))
        counts["n"] += 1
        counts[c["status"]] += 1
        if not c["eligible"]:
            continue
        if c["delay"] is not None:
            counts["diverged"] += 1
            counts["missed"] += c["delay"] > window
            counts["tied"] += c["tied"] is True
        counts["scored"] += c["outcome"] != "unscored"
        counts["lost"] += c["outcome"] == "loss"
        counts["gained"] += c["outcome"] == "gain"
        counts["back_tested"] += c["back"] is not None
        counts["back_restored"] += c["back"] is True
    total = {k: sum(m[k] for m in models.values()) for k in _KEYS}
    return {
        "version": 1,
        "window": window,
        "source": _label(source, "source"),
        "total": total,
        "models": models,
        "cases": cases,
    }


def audit(rows, *, window=8, source="Paired traces"):
    """Audit an iterable of input records. No token IDs are included in the report."""
    cases = []
    for i, row in enumerate(rows, 1):
        try:
            cases.append(_case(row))
        except ValueError as e:
            raise ValueError(f"Record {i}: {e}") from e
    return _summarize(cases, window, source)


def demo(*, window=8, study=False, case="basil"):
    """Explore the recorded Qwen trace or the separate DeepSeek study offline."""
    if not study:
        if case not in ("basil", "rainbow"):
            raise ValueError("Expected basil or rainbow")
        trace = json.loads(files("kvretrace").joinpath("signal.json").read_bytes())[case]
        bits = 4 if case == "basil" else 8
        return _summarize(
            [trace], window, f"Qwen3-0.6B · Recorded INT{bits} pulse · One selected example"
        )
    cases = json.loads(files("kvretrace").joinpath("demo.json").read_bytes())
    return _summarize(cases, window, "DeepSeek · Recorded pairs · 3 base models on shared prompts")
