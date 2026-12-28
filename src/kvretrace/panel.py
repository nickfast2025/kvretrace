"""Compare token stability under matched and fixed-reference output policies."""

import json
from collections import Counter
from importlib.resources import files
from itertools import combinations
from math import inf

from .core import _label, _nonnegative

_GRID = ("BB", "BF", "FB", "FF")
_WIDTHS = ("4", "8")
_ENDED = ("clean_eos_before_pulse", "clean_eos_during_pulse")


def _lengths(record, name, after):
    lengths = record.get(name + "_lengths")
    if (
        not isinstance(lengths, list)
        or len(lengths) != 2
        or not all(type(v) is int and v > after for v in lengths)
    ):
        raise ValueError(f"Expected two {name} path lengths beyond restoration")
    return lengths


def _split(record, key, lengths, after):
    if key not in record:
        raise ValueError(f"Missing {key} step")
    step = record[key]
    if step is None:
        if lengths[0] != lengths[1]:
            raise ValueError("Equal paths must have equal lengths")
    elif type(step) is not int or not after < step <= min(lengths):
        raise ValueError(f"Invalid first difference at {key}")
    return step


def _case(row, arm, bits, after):
    clean = _lengths(row, "clean", after)
    pulse = _lengths(arm, "pulse", after)
    clean_change = _split(row, "clean_change", clean, after)
    pulse_change = _split(arm, "pulse_change", pulse, after)
    if not _nonnegative(arm.get("old_kv_linf")) or arm["old_kv_linf"] != 0:
        raise ValueError("Expected exact old KV restoration")
    if not _nonnegative(arm.get("new_kv_linf")):
        raise ValueError("Invalid new KV measurement")

    first = arm.get("first")
    if not isinstance(first, dict) or set(first) != set(_GRID):
        raise ValueError("Expected all four clean/pulse head combinations")
    # Distances among clean B, clean F, pulse B and pulse F. For any three
    # sequences, the first split must affect at least two of the three pairs.
    distances = {(0, 1): clean_change, (2, 3): pulse_change}
    for i, left in enumerate("BF"):
        for j, right in enumerate("BF"):
            distances[i, j + 2] = _split(first, left + right, [clean[i], pulse[j]], after)
    for triple in combinations(range(4), 3):
        a, b, _ = sorted(distances[p] or inf for p in combinations(triple, 2))
        if a != b:
            raise ValueError("Inconsistent first differences across the four paths")

    case = {
        "id": row["prompt"],
        "bits": int(bits),
        "first": first.copy(),
        "clean_change": clean_change,
        "pulse_change": pulse_change,
        "new_kv_linf": arm["new_kv_linf"],
    }
    for i, key in enumerate(("BB", "FF")):
        gaps = arm.get(key + "_gaps")
        if not isinstance(gaps, list) or len(gaps) != (first[key] or clean[i]) - after:
            raise ValueError(f"{key} observations must cover the shared prefix through the split")
        if not all(isinstance(g, list) and len(g) == 3 and all(map(_nonnegative, g)) for g in gaps):
            raise ValueError(f"Invalid {key} margin or logit difference")
        if first[key] and gaps[-1][2] == 0:
            raise ValueError("Identical scores cannot yield different greedy tokens")
        case[key + "_gaps"] = gaps
    return case


def _counts(cases):
    counts = {k: sum(c["first"][k] is not None for c in cases) for k in _GRID}
    both = sum(c["first"]["BB"] is not None and c["first"]["FF"] is not None for c in cases)
    return dict(
        n=len(cases),
        **counts,
        both=both,
        native_only=counts["BB"] - both,
        fp_only=counts["FF"] - both,
        neither=len(cases) - counts["BB"] - counts["FF"] + both,
    )


def _observations(cases, key, window, margin):
    """Test the disturbed-side lead with and without one step of advance notice."""
    tied = Counter()
    missed = 0
    now = dict(steps=0, events=0, alerts=0, hits=0)
    ahead = now.copy()
    for c in cases:
        gaps = c[key + "_gaps"]
        split = c["first"][key] is not None
        if split:
            missed += len(gaps) > window
            clean, pulse, _ = gaps[-1]
            if clean == 0:
                tied["both" if pulse == 0 else "clean"] += 1
            else:
                tied["pulse" if pulse == 0 else "neither"] += 1
        for lead, stats in enumerate((now, ahead)):
            n = len(gaps) - lead
            stats["steps"] += n
            stats["alerts"] += sum(gaps[i][1] <= margin for i in range(n))
            if n and split:
                stats["events"] += 1
                stats["hits"] += gaps[n - 1][1] <= margin
    return {
        "missed": missed,
        "ties_at_split": dict(tied),
        "same_step": now,
        "one_step_ahead": ahead,
    }


def audit_panel(rows, *, window=8, margin=0.125, restore_after=14, source="Paired output heads"):
    """Audit four free-running paths per width. Keep both widths together per prompt.

    Each row describes one prompt. Read experiments/qwen3_8b for the JSONL schema.
    The first head in each key is clean and the second is disturbed.
    """
    if type(window) is not int or window < 0 or type(restore_after) is not int or restore_after < 1:
        raise ValueError("Expected a nonnegative window and positive restoration step")
    if not _nonnegative(margin):
        raise ValueError("Expected a finite nonnegative margin")
    seen = set()
    by_bits = {b: [] for b in _WIDTHS}
    statuses = {b: Counter() for b in _WIDTHS}
    clean_changed = checked = 0
    cases = []
    for pos, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected a prompt object at record {pos}")
        label = _label(row.get("prompt"), "prompt")
        if label in seen:
            raise ValueError(f"Duplicate prompt at record {pos}")
        seen.add(label)
        arms = row.get("arms")
        if (
            not isinstance(arms, dict)
            or set(arms) != set(_WIDTHS)
            or not all(isinstance(a, dict) for a in arms.values())
        ):
            raise ValueError(f"Expected arms 4 and 8 at record {pos}")
        status = [arms[b].get("status") for b in _WIDTHS]
        if status[0] in _ENDED and status[0] == status[1]:
            if "identity" in row or "clean_change" in row:
                raise ValueError(f"Unexpected clean results after early EOS at record {pos}")
            for b in _WIDTHS:
                statuses[b][status[0]] += 1
            continue
        if row.get("identity") is not True:
            raise ValueError(f"Clean identity control missing or failed at record {pos}")
        checked += 1
        clean_changed += (
            _split(row, "clean_change", _lengths(row, "clean", restore_after), restore_after)
            is not None
        )
        matched = []
        for b, state in zip(_WIDTHS, status, strict=True):
            arm = arms[b]
            if state == "eligible":
                try:
                    case = _case(row, arm, b, restore_after)
                except ValueError as e:
                    raise ValueError(f"Record {pos}, INT{b}: {e}") from e
                by_bits[b].append(case)
                matched.append(case)
            elif state == "early_flip":
                step = arm.get("step")
                if type(step) is not int or not 1 <= step <= restore_after:
                    raise ValueError(f"Invalid early step at record {pos}")
            else:
                raise ValueError(f"Invalid or inconsistent status at record {pos}")
            statuses[b][state] += 1
        if len(matched) == 2:
            cases.extend(matched)

    if not seen:
        raise ValueError("No panel records")
    return {
        "source": _label(source, "source"),
        "window": window,
        "margin": margin,
        "restore_after": restore_after,
        "n_prompts": len(seen),
        "identity_checked": checked,
        "clean_changed": clean_changed,
        "both_eligible_prompts": len(cases) // 2,
        "statuses": {b: dict(v) for b, v in statuses.items()},
        "by_bits": {b: _counts(v) for b, v in by_bits.items()},
        "matched": _counts(cases),
        "observations": {key: _observations(cases, key, window, margin) for key in ("BB", "FF")},
        "cases": cases,
    }


def recorded_panel(*, window=8, margin=0.125):
    """Recompute the bundled Qwen3-8B study offline."""
    with files("kvretrace").joinpath("qwen3_8b.ndjson").open(encoding="utf-8") as f:
        return audit_panel(
            map(json.loads, f), window=window, margin=margin, source="Qwen3-8B | recorded panel"
        )
