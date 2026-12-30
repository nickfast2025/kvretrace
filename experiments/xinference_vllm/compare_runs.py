"""Compare two local inspect --include-text reports. Run with CONTROL.json PROBE.json."""

import json
import sys
from collections import Counter
from pathlib import Path

SCOPE = (
    "Visible text, finish reason and input/output token counts only. "
    "This does not establish token-by-token, KV, scheduling or performance equivalence."
)


class InvalidReport(ValueError):
    """Only fixed, non-sensitive reason codes may be used here."""


def _require(ok, reason):
    if not ok:
        raise InvalidReport(reason)


def _positive(value):
    return type(value) is int and value > 0


def _validate_run(report, probe):
    _require(
        report["schema"] == "kvretrace.inspect.v1"
        and report["include_text"] is True
        and report["xinference_vllm"] is True
        and report["xinference_trace"] is False
        and report["requested_token_ids"] is False
        and report["vllm_trace"] is probe,
        "wrong_report_mode",
    )
    _require(
        isinstance(report["model"], str)
        and report["model"].strip()
        and report["api"] == "chat"
        and report.get("requested_logprobs", False) is False
        and type(report["temperature"]) in (float, int)
        and report["temperature"] == 0,
        "invalid_settings",
    )
    plan, cases = report["plan"], report["cases"]
    levels = plan["concurrency"]
    _require(
        isinstance(levels, list)
        and len(levels) >= 2
        and levels[0] == 1
        and all(_positive(n) and n <= 64 for n in levels)
        and len(set(levels)) == len(levels)
        and _positive(plan["max_tokens"])
        and isinstance(cases, list)
        and cases,
        "invalid_plan",
    )
    count = len(cases)
    comparisons = count * sum(levels[1:])
    requests = 2 * count + comparisons
    for obj, required in (
        (
            plan,
            dict(
                cases=count,
                serial_per_case=2,
                max_requests=requests,
                max_output_tokens=requests * plan["max_tokens"],
            ),
        ),
        (
            report["total"],
            dict(
                requests=requests,
                stable=count,
                comparisons=comparisons,
                unstable=0,
                errors=0,
                inconclusive=0,
            ),
        ),
    ):
        _require(
            all(type(obj[key]) is int and obj[key] == n for key, n in required.items()),
            "incomplete_run",
        )
    indexed = {}
    for case in cases:
        key = case["id"]
        fields = [key, case["prompt"]]
        if "expected" in case:
            fields.append(case["expected"])
        _require(
            all(isinstance(s, str) and s.strip() for s in fields)
            and key.isprintable()
            and len(key) <= 160
            and key not in indexed,
            "invalid_or_duplicate_case",
        )
        indexed[key] = case
    return indexed


def _reply(reply, probe, role, limit):
    text, finish = reply["text"], reply["finish_reason"]
    _require(
        "error" not in reply
        and isinstance(text, str)
        and text.strip()
        and reply["chars"] == len(text)
        and type(reply["chars"]) is int
        and finish in ("stop", "length"),
        "invalid_response",
    )
    engine = reply["xi_engine"]
    inputs, outputs = engine["input_tokens"], engine["output_tokens"]
    _require(
        type(engine["replica"]) is int
        and engine["replica"] == 0
        and engine["name"] == "vLLM"
        and _positive(inputs)
        and _positive(outputs)
        and outputs <= limit,
        "invalid_engine_evidence",
    )
    if probe:
        _require(_positive(reply["tokens"]) and reply["tokens"] == outputs, "token_count")
    else:
        _require(reply["tokens"] is None and "native" not in reply, "instrumented_control")
    if role == "reference":
        _require("status" not in reply and "native" not in reply, "invalid_reference")
    else:
        statuses = ("matched",) if role == "control" else ("matched", "changed")
        _require(
            reply["status"] in statuses
            and reply["scope"] == ("token_ids" if probe else "text")
            and reply["prompt_ids_checked"] is probe,
            "invalid_pair",
        )
        if probe:
            _require(isinstance(reply.get("native"), dict) and reply["native"], "missing_native")
    return text, finish, inputs, outputs


def _observations(row, probe, plan):
    limit = plan["max_tokens"]
    ref = _reply(row["reference"], probe, "reference", limit)
    repeat = _reply(row["control"], probe, "control", limit)
    _require(ref == repeat, "unstable_serial")
    waves = {}
    _require(isinstance(row["waves"], list), "invalid_waves")
    for wave in row["waves"]:
        n, replies = wave["concurrency"], wave["outputs"]
        _require(
            _positive(n)
            and n in plan["concurrency"][1:]
            and n not in waves
            and type(wave["client_peak"]) is int
            and wave["client_peak"] == n
            and isinstance(replies, list)
            and len(replies) == n,
            "invalid_or_duplicate_wave",
        )
        waves[n] = Counter(_reply(r, probe, "wave", limit) for r in replies)
    _require(len(waves) == len(plan["concurrency"]) - 1, "missing_wave")
    return ref, repeat, waves


def compare_runs(control, probe):
    """Pair by case ID and width. Retain multiplicity, never expose input values."""
    result = {"schema": "kvretrace.xiv.compare.v1", "scope": SCOPE, "passed": False}
    try:
        left, right = _validate_run(control, False), _validate_run(probe, True)
        _require(
            all(control[k] == probe[k] for k in ("model", "api", "plan", "temperature")),
            "settings_differ",
        )
        _require(left.keys() == right.keys(), "cases_differ")
        plan = control["plan"]
        rows = []
        for number, (key, a) in enumerate(left.items(), 1):
            b = right[key]
            _require(
                a["prompt"] == b["prompt"] and a.get("expected") == b.get("expected"),
                "cases_differ",
            )
            ref_a, repeat_a, waves_a = _observations(a, False, plan)
            ref_b, repeat_b, waves_b = _observations(b, True, plan)
            waves = [
                {"concurrency": n, "matched": waves_a[n] == waves_b[n]}
                for n in plan["concurrency"][1:]
            ]
            rows.append(
                {
                    "case": number,
                    "reference": ref_a == ref_b,
                    "control": repeat_a == repeat_b,
                    "waves": waves,
                }
            )
    except InvalidReport as exc:
        return {**result, "status": "invalid", "reason": str(exc)}
    except (KeyError, TypeError, AttributeError, RecursionError):
        return {**result, "status": "invalid", "reason": "missing_or_malformed_field"}
    passed = all(
        row["reference"] and row["control"] and all(w["matched"] for w in row["waves"])
        for row in rows
    )
    return {
        **result,
        "passed": passed,
        "status": "matched" if passed else "different",
        "requests_per_run": plan["max_requests"],
        "cases": rows,
    }


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate_field")
    return obj


def _reject_constant(_):
    raise InvalidReport("invalid_number")


def _load(path):
    return json.loads(
        Path(path).read_bytes(), object_pairs_hook=_unique, parse_constant=_reject_constant
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        control, probe = args
        result = compare_runs(_load(control), _load(probe))
    except (OSError, ValueError, RecursionError):
        # File names, decoder exceptions and payloads may contain private data.
        print(json.dumps({"passed": False, "status": "invalid", "reason": "input_error"}))
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
