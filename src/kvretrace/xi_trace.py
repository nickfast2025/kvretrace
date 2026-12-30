"""Join an opt-in local Xinference worker trace to its matching non-streaming response."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .service_http import ServiceError

_DIGEST = re.compile("[0-9a-f]{32}")
_MAX_TRACE = 32 * 1024 * 1024


def _require(ok):
    if not ok:
        raise ServiceError("Xinference trace did not match the response or was incomplete")


def _validate(trace, reply, payload, request_id, chat):
    _require(trace["schema"] == "kvretrace.xi.v1" and trace["request_id"] == request_id)
    _require(re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", trace["chunk_id"]))
    _require(payload["id"] == ("chat" if chat else "") + trace["chunk_id"])
    choice = payload["choices"][0]
    message = choice.get("message", choice)
    _require(not reply.get("has_reasoning") and not message.get("tool_calls"))
    _require(reply["finish_reason"] in {"stop", "length"})
    _require(sha256(reply["text"].encode()).hexdigest() == trace["text_sha256"])
    for field, dest, count in [
        ("ids", "token_ids", "completion_tokens"),
        ("prompt_ids", "prompt_token_ids", "prompt_tokens"),
    ]:
        values = trace[field]
        size = payload["usage"][count]
        _require(isinstance(values, list) and type(size) is int and len(values) == size > 0)
        _require(all(type(i) is int and i >= 0 for i in values))
        _require(reply.get(dest) is None or reply[dest] == values)
    n = len(trace["ids"])
    for field in ("pieces", "decoded"):
        _require(isinstance(trace[field], list) and len(trace[field]) == n)
        _require(all(isinstance(s, str) and len(s.encode()) <= 4096 for s in trace[field]))
    _require(trace["dtype"] in {"torch.float16", "torch.bfloat16", "torch.float32"})
    steps = trace["steps"]
    _require(isinstance(steps, list) and len(steps) == n)
    layers = len(steps[0]["kv"])
    _require(layers > 0)
    for step in steps:
        _require(type(step["batch"]) is int and type(step["row"]) is int)
        _require(0 <= step["row"] < step["batch"])
        _require(isinstance(step["kv"], list) and len(step["kv"]) == layers)
        for pair in step["kv"]:
            _require(isinstance(pair, list) and len(pair) == 2)
            _require(all(_DIGEST.fullmatch(s) for s in pair))


def attach_trace(reply, payload, folder, request_id, chat):
    """Reject mismatches instead of silently falling back to text or reconstructing IDs."""
    _require(re.fullmatch(r"kvr-[0-9a-f]{32}", request_id))
    try:
        with (Path(folder) / (request_id + ".json")).open("rb") as f:
            data = f.read(_MAX_TRACE + 1)
        _require(len(data) <= _MAX_TRACE)
        trace = json.loads(data)
        _validate(trace, reply, payload, request_id, chat)
    except OSError:
        raise ServiceError("Local Xinference worker trace unavailable") from None
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        raise ServiceError("Malformed local Xinference worker trace") from None
    reply.update(token_ids=trace["ids"], prompt_token_ids=trace["prompt_ids"], xi=trace)


def _schedule(rows, steps):
    """Compare physical trajectories independently of the first KV mismatch."""
    first_batch = first_row = None
    segments = []
    previous = None
    aligned_steps = steps
    for i in range(steps):
        x, y = rows[0][i], rows[1][i]
        state = x["batch"], y["batch"], x["row"], y["row"]
        if "requests" in x:
            state += x["requests"], y["requests"], x["request_row"], y["request_row"]
        if state == previous:
            continue
        previous = state
        event = {"step": i + 1, "batches": list(state[:2]), "rows": list(state[2:4])}
        if "requests" in x:
            event.update(requests=list(state[4:6]), request_rows=list(state[6:8]))
        segments.append(event)
        if x["batch"] != y["batch"] and first_batch is None:
            first_batch = event
        if x["row"] != y["row"] and first_row is None:
            first_row = event
        if (first_batch or first_row) and aligned_steps == steps:
            aligned_steps = i
    return {
        "status": "batch_changed" if first_batch else "row_only" if first_row else "aligned",
        "aligned_steps": aligned_steps,
        "first_batch": first_batch,
        "first_row": first_row,
        "segments": segments,
        "first_kv_aligned": None,
    }


def compare_native(a, b, token, include_text):
    """Compare the newest KV position up to and including the first different prediction."""
    steps = min(len(a["ids"]), len(b["ids"]), token or len(a["ids"]))
    rows = a["steps"], b["steps"]
    schedule = _schedule(rows, steps)
    result = {
        "shared_steps": steps,
        "schedule": schedule,
        "first_kv": None,
        "layers": len(rows[0][0]["kv"]),
        "dtype": a["dtype"],
        "batch_sizes": [sorted({x["batch"] for x in seq[:steps]}) for seq in rows],
    }
    if "requests" in rows[0][0]:
        result["packed"] = True
        result["request_counts"] = [sorted({x["requests"] for x in seq[:steps]}) for seq in rows]
    if token and token <= steps:
        split = result["split"] = {
            "batches": [seq[token - 1]["batch"] for seq in rows],
            "rows": [seq[token - 1]["row"] for seq in rows],
        }
        if include_text and "pieces" in a and "pieces" in b:
            for key in ("ids", "pieces", "decoded"):
                split[key] = [t[key][token - 1] for t in (a, b)]
            start = max(0, token - 3)
            split["windows"] = [
                [
                    {
                        "step": k + 1,
                        "id": trace["ids"][k],
                        "decoded": trace["decoded"][k],
                        "piece": trace["pieces"][k],
                    }
                    for k in range(start, min(token + 3, len(trace["ids"])))
                ]
                for trace in (a, b)
            ]
    for i in range(steps):
        x, y = rows[0][i], rows[1][i]
        for j, (left, right) in enumerate(zip(x["kv"], y["kv"], strict=True)):
            if left != right:
                schedule["first_kv_aligned"] = i + 1 <= schedule["aligned_steps"]
                result["first_kv"] = {
                    "step": i + 1,
                    "layer": j + 1,
                    "parts": [part for k, part in enumerate("KV") if left[k] != right[k]],
                    "batches": [x["batch"], y["batch"]],
                    "rows": [x["row"], y["row"]],
                }
                if result.get("packed"):
                    result["first_kv"].update(
                        requests=[x["requests"], y["requests"]],
                        request_rows=[x["request_row"], y["request_row"]],
                        position=x["position"],
                    )
                return result
    return result
