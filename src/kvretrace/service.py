"""Paired HTTP checks, optionally backed by physical worker traces."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .core import first_difference
from .service_http import ServiceClient, ServiceError
from .xi_trace import compare_native


def inspection_plan(prompts, concurrency=(1, 2, 4), *, max_tokens=64):
    """Validate the complete workload before issuing any requests."""
    cases = list(prompts)
    levels = list(concurrency)
    if not cases:
        raise ValueError("Supply at least one prompt")
    seen = set()
    for i, case in enumerate(cases, 1):
        if not isinstance(case, dict) or set(case) - {"id", "prompt", "expected"}:
            raise ValueError(f"Record {i} must use id, prompt and optional expected")
        for key in ("id", "prompt", "expected"):
            if key == "expected" and key not in case:
                continue
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Record {i} needs a nonempty string for {key}")
        name = case["id"]
        if not name.isprintable() or len(name) > 160 or name in seen:
            raise ValueError(f"Record {i} needs a unique printable ID of at most 160 characters")
        seen.add(name)
    if not levels or any(type(n) is not int or not 1 <= n <= 64 for n in levels):
        raise ValueError("Client concurrency must be between 1 and 64")
    if len(set(levels)) != len(levels) or max(levels) == 1:
        raise ValueError("Use distinct levels including at least one concurrency above 1")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    waves = [n for n in levels if n > 1]
    requests = len(cases) * (2 + sum(waves))
    return cases, {
        "cases": len(cases),
        "concurrency": [1, *waves],
        "serial_per_case": 2,
        "max_requests": requests,
        "max_tokens": max_tokens,
        "max_output_tokens": requests * max_tokens,
    }


def _call(client, prompt, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=30)
    start = time.perf_counter_ns()
    try:
        result = client.generate(prompt)
    except ServiceError as exc:
        result = {"error": str(exc)}
    end = time.perf_counter_ns()
    return {**result, "start": start, "end": end, "elapsed_ms": round((end - start) / 1e6, 2)}


def _wave(pool, client, prompt, size):
    ready = threading.Barrier(size)
    futures = [pool.submit(_call, client, prompt, ready) for _ in range(size)]
    replies = [f.result() for f in futures]
    events = [pair for r in replies for pair in ((r["start"], 1), (r["end"], -1))]
    peak = active = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return peak, replies


def _grade(reply, expected):
    if (
        expected is None
        or reply.get("finish_reason") != "stop"
        or not reply.get("text", "").strip()
    ):
        return None
    return reply["text"].strip() == expected.strip()


def _info(reply, expected, include_text):
    if "error" in reply:
        return {"error": reply["error"], "elapsed_ms": reply["elapsed_ms"]}
    return {
        "elapsed_ms": reply["elapsed_ms"],
        "finish_reason": reply["finish_reason"],
        "cached_tokens": reply["cached_tokens"],
        "has_reasoning": reply.get("has_reasoning", False),
        "chars": len(reply["text"]),
        "tokens": len(reply["token_ids"]) if reply["token_ids"] is not None else None,
        "correct": _grade(reply, expected),
        **({"xi_engine": reply["xi_engine"]} if "xi_engine" in reply else {}),
        **({"text": reply["text"]} if include_text else {}),
    }


def _compare(ref, reply, *, allow_ids=True, include_text=False):
    """One-based positions, never inferring token boundaries from strings."""
    if "error" in reply:
        return {"status": "error"}
    a, b = ref["prompt_token_ids"], reply["prompt_token_ids"]
    if a is not None and b is not None and a != b:
        return {"status": "inconclusive", "reason": "prompt_ids_differ"}
    x, y = ref["token_ids"], reply["token_ids"]
    ids = allow_ids and x is not None and y is not None
    texts = (ref["text"], reply["text"])
    if not ids and not all(text.strip() for text in texts):
        return {"status": "inconclusive", "reason": "empty_visible_output"}
    if any(r["finish_reason"] not in (None, "stop", "length") for r in (ref, reply)):
        return {"status": "inconclusive", "reason": "unsupported_finish"}
    token = first_difference(x, y) if ids else None
    char = first_difference(*texts)
    result = {
        "scope": "token_ids" if ids else "text",
        "first_token": token,
        "first_char": char,
        "first_logprob": None,
        "logprob_steps": None,
        "max_logprob_delta": None,
        "prompt_ids_checked": a is not None and b is not None,
    }
    lp, rp = ref.get("logprobs"), reply.get("logprobs")
    if ids and lp is not None and rp is not None and len(lp) == len(x) and len(rp) == len(y):
        # Compare only scores of the same token under the same generated prefix.
        bound = (token - 1) if token else len(x)
        result["logprob_steps"] = bound
        if bound:
            result["first_logprob"] = first_difference(lp[:bound], rp[:bound])
            result["max_logprob_delta"] = max(abs(lp[i] - rp[i]) for i in range(bound))
    # An unfinished shorter prefix cannot establish what its next token would be.
    left, right = (x, y) if ids and token else texts
    pos = token or char
    if pos and pos > min(len(left), len(right)):
        shorter = ref if len(left) < len(right) else reply
        if shorter["finish_reason"] != "stop":
            return {
                **result,
                "status": "inconclusive",
                "reason": "cut_short",
                "first_token": None,
                "first_char": None,
            }
    if not pos and ref["finish_reason"] != reply["finish_reason"]:
        return {**result, "status": "inconclusive", "reason": "finish_mismatch"}
    worker = "vllm" if "vllm" in ref else "xi"
    if ids and worker in ref and worker in reply:
        a, b = ref[worker], reply[worker]
        if a["dtype"] != b["dtype"] or len(a["steps"][0]["kv"]) != len(b["steps"][0]["kv"]):
            return {"status": "inconclusive", "reason": "kv_layout_mismatch"}
        result["native"] = compare_native(a, b, token, include_text)
    return {**result, "status": "changed" if pos else "matched"}


def _trial(client, pool, case, levels, include_text):
    prompt, expected = case["prompt"], case.get("expected")
    ref = _call(client, prompt)
    row = {"id": case["id"], "reference": _info(ref, expected, include_text), "waves": []}
    if include_text:
        row["prompt"] = prompt
        if expected is not None:
            row["expected"] = expected
    if "error" in ref:
        row["control"] = {"status": "error", "error": ref["error"]}
        return row
    repeat = _call(client, prompt)
    control = {
        **_info(repeat, expected, include_text),
        **_compare(ref, repeat, include_text=include_text),
    }
    row["control"] = control
    if control["status"] != "matched":
        if control["status"] == "changed":
            control["status"] = "unstable"
        return row
    for n in levels:
        peak, replies = _wave(pool, client, prompt, n)
        outputs = []
        for reply in replies:
            pair = _compare(
                ref, reply, allow_ids=control["scope"] == "token_ids", include_text=include_text
            )
            outputs.append({**_info(reply, expected, include_text), **pair})
        row["waves"].append({"concurrency": n, "client_peak": peak, "outputs": outputs})
        if all(x["status"] == "error" for x in outputs):
            break
    return row


def _control_drift(control):
    """An output match does not guarantee stable serial observations."""
    native = control.get("native", {})
    state = native.get("schedule", {}).get("status")
    return control["status"] == "matched" and (
        native.get("first_kv") is not None or state in ("row_only", "batch_changed")
    )


def _schedule_totals(cases):
    """Count concurrent comparisons only. Keep unobserved and excluded pairs separate."""
    counts = dict(aligned=0, batch_changed=0, row_only=0, unknown=0)
    counts.update(
        split_aligned=0,
        split_unaligned=0,
        stop_boundaries=0,
        kv_without_output_change=0,
        control_drift=0,
    )
    for case in cases:
        counts["control_drift"] += int(_control_drift(case["control"]))
        for wave in case["waves"]:
            for reply in wave["outputs"]:
                if reply["status"] not in ("matched", "changed"):
                    continue
                native = reply.get("native", {})
                state = native.get("schedule", {}).get("status", "unknown")
                counts[state] += 1
                if "split" in native and state != "unknown":
                    counts["split_aligned" if state == "aligned" else "split_unaligned"] += 1
                elif native and reply.get("first_token") and "split" not in native:
                    counts["stop_boundaries"] += 1
                if reply["status"] == "matched" and native.get("first_kv") is not None:
                    counts["kv_without_output_change"] += 1
    return counts


def _logprob_totals(cases):
    """Only the shared generated prefix can carry comparable selected-token scores."""
    counts = dict(
        measured=0,
        changed=0,
        changed_with_matching_output=0,
        no_shared_tokens=0,
        unavailable=0,
        control_drift=0,
    )
    for case in cases:
        control = case["control"]
        if control["status"] == "matched" and control.get("first_logprob") is not None:
            counts["control_drift"] += 1
        for wave in case["waves"]:
            for reply in wave["outputs"]:
                if reply["status"] not in ("matched", "changed"):
                    continue
                steps = reply.get("logprob_steps")
                if steps is None:
                    counts["unavailable"] += 1
                elif steps == 0:
                    counts["no_shared_tokens"] += 1
                else:
                    counts["measured"] += 1
                    if reply["first_logprob"] is not None:
                        counts["changed"] += 1
                        counts["changed_with_matching_output"] += int(reply["status"] == "matched")
    return counts


def _totals(cases):
    totals = dict(
        requests=0,
        stable=0,
        unstable=0,
        errors=0,
        inconclusive=0,
        comparisons=0,
        changed=0,
        token_pairs=0,
        graded=0,
        lost=0,
        gained=0,
        changed_cases=0,
        compared_cases=0,
        capped_pairs=0,
        partial_overlap=0,
        schedule=_schedule_totals(cases),
        logprob=_logprob_totals(cases),
    )
    for row in cases:
        totals["requests"] += 1 + int("error" not in row["reference"])
        status = row["control"]["status"]
        if status != "matched":
            totals["errors" if status == "error" else status] += 1
            continue
        totals["stable"] += 1
        changed = False
        compared = False
        for wave in row["waves"]:
            totals["partial_overlap"] += int(wave["client_peak"] < wave["concurrency"])
            for reply in wave["outputs"]:
                totals["requests"] += 1
                status = reply["status"]
                if status in ("error", "inconclusive"):
                    totals["errors" if status == "error" else status] += 1
                    continue
                totals["comparisons"] += 1
                compared = True
                totals["capped_pairs"] += int(
                    "length" in (row["reference"]["finish_reason"], reply["finish_reason"])
                )
                totals["token_pairs"] += int(reply["scope"] == "token_ids")
                totals["changed"] += int(status == "changed")
                changed |= status == "changed"
                a, b = row["reference"]["correct"], reply["correct"]
                if a is not None and b is not None:
                    totals["graded"] += 1
                    totals["lost"] += int(a and not b)
                    totals["gained"] += int(b and not a)
        totals["changed_cases"] += int(changed)
        totals["compared_cases"] += int(compared)
    return totals


def inspect_service(
    endpoint,
    model,
    prompts,
    *,
    concurrency=(1, 2, 4),
    api="chat",
    max_tokens=64,
    timeout=60,
    api_key=None,
    token_ids=False,
    logprobs=False,
    xi_trace_dir=None,
    vllm_trace_dir=None,
    xi_vllm_log=None,
    xi_vllm_trace_dir=None,
    include_text=False,
    dry_run=False,
    progress=None,
):
    """Measure repeated and concurrent service outputs. The endpoint must be a test service."""
    cases, plan = inspection_plan(prompts, concurrency, max_tokens=max_tokens)
    client = ServiceClient(
        endpoint,
        model,
        api=api,
        api_key=api_key,
        max_tokens=max_tokens,
        timeout=timeout,
        token_ids=token_ids,
        logprobs=logprobs,
        xi_trace_dir=xi_trace_dir,
        vllm_trace_dir=vllm_trace_dir,
        xi_vllm_log=xi_vllm_log,
        xi_vllm_trace_dir=xi_vllm_trace_dir,
    )
    if dry_run:
        return plan
    rows = []
    levels = plan["concurrency"][1:]
    with ThreadPoolExecutor(max_workers=max(levels)) as pool:
        for i, case in enumerate(cases, 1):
            row = _trial(client, pool, case, levels, include_text)
            rows.append(row)
            if progress:
                progress(i, len(cases), row["control"]["status"])
            # Do not hammer a service on a failed reference or a whole failed wave.
            if row["control"]["status"] == "error" or (
                row["waves"] and all(x["status"] == "error" for x in row["waves"][-1]["outputs"])
            ):
                break
    return {
        "schema": "kvretrace.inspect.v1",
        "model": model,
        "api": api,
        "plan": plan,
        "temperature": 0,
        "requested_token_ids": token_ids,
        "xinference_trace": xi_trace_dir is not None,
        "vllm_trace": vllm_trace_dir is not None or xi_vllm_trace_dir is not None,
        "xinference_vllm": xi_vllm_log is not None,
        "requested_logprobs": logprobs,
        "include_text": include_text,
        "cases": rows,
        "total": _totals(rows),
    }
