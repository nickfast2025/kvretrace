"""Join synchronous vLLM 0.16.0 worker samples to one local HTTP response."""

import json
import re
from pathlib import Path

from .service_http import ServiceError

_MAX_TRACE = 32 * 1024 * 1024
_DIGEST = re.compile("[0-9a-f]{32}")
_INT_FIELDS = {
    "step",
    "position",
    "input_id",
    "token",
    "batch",
    "row",
    "requests",
    "request_row",
    "query",
}
_FIELDS = _INT_FIELDS | {"schema", "engine_id", "dtype", "kv"}


def _require(ok):
    if not ok:
        raise ServiceError("vLLM trace did not match the response or was incomplete")


def _unique_fields(pairs):
    record = dict(pairs)
    _require(len(record) == len(pairs))
    return record


def _validate_schedule(record):
    # Each request occupies a nonempty contiguous span ending at its last input row.
    before = record["request_row"]
    after = record["requests"] - before - 1
    left = record["row"] + 1 - record["query"]
    right = record["batch"] - record["row"] - 1
    _require(0 <= before <= left and 0 <= after <= right)
    _require((before == 0) == (left == 0) and (after == 0) == (right == 0))


def _load_steps(path, engine_prefix, prompt, ids):
    _require(not path.is_symlink() and path.is_file())
    steps = []
    remaining = _MAX_TRACE
    with path.open("rb") as stream:
        for i, token in enumerate(ids, 1):
            line = stream.readline(remaining + 1)
            remaining -= len(line)
            _require(remaining >= 0 and line.endswith(b"\n"))
            record = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_fields)
            fields = _FIELDS | {"prompt_ids"} if i == 1 else _FIELDS
            _require(isinstance(record, dict) and record.keys() == fields)
            _require(
                record["schema"] == "kvretrace.vllm.v1" and record["dtype"] == "torch.bfloat16"
            )
            _require(all(type(record[field]) is int for field in _INT_FIELDS))
            if i == 1:
                _require(
                    re.fullmatch(re.escape(engine_prefix) + "-[0-9a-f]{8}", record["engine_id"])
                )
                _require(
                    record["prompt_ids"] == prompt
                    and all(type(t) is int for t in record["prompt_ids"])
                )
            else:
                _require(record["engine_id"] == steps[0]["engine_id"])
            _require(record["step"] == i and record["position"] == len(prompt) + i - 2)
            _require(record["query"] == (len(prompt) if i == 1 else 1))
            _require(record["input_id"] == (prompt[-1] if i == 1 else ids[i - 2]))
            _require(record["token"] == token)
            _validate_schedule(record)
            kv = record["kv"]
            _require(isinstance(kv, list) and kv)
            _require(not steps or len(kv) == len(steps[0]["kv"]))
            for pair in kv:
                _require(isinstance(pair, list) and len(pair) == 2)
                _require(all(_DIGEST.fullmatch(s) for s in pair))
            steps.append(record)
        _require(not stream.read(1))
    return steps


def attach_trace(reply, payload, folder, request_id, chat):
    """Require native IDs through the last sampled token, including any hidden EOS."""
    _require(isinstance(request_id, str) and re.fullmatch(r"kvr-[0-9a-f]{32}", request_id))
    response_id = ("chatcmpl-" if chat else "cmpl-") + request_id
    # The completions endpoint adds the prompt index. V1 appends a random suffix.
    engine_prefix = response_id if chat else response_id + "-0"
    try:
        _require(payload["id"] == response_id)
        _require(reply["finish_reason"] in ("length", "stop") and not reply["has_reasoning"])
        _require(reply["cached_tokens"] in (None, 0))
        choice = payload["choices"][0]
        if "index" in choice:
            _require(type(choice["index"]) is int and choice["index"] == 0)
        message = choice["message"] if chat else choice
        _require(not message.get("tool_calls") and not message.get("function_call"))
        prompt, ids = reply["prompt_token_ids"], reply["token_ids"]
        _require(prompt and ids)
        usage = payload["usage"]
        for name, count in (("prompt_tokens", len(prompt)), ("completion_tokens", len(ids))):
            _require(type(usage[name]) is int and usage[name] == count)
        if "total_tokens" in usage:
            total = usage["total_tokens"]
            _require(type(total) is int and total == len(prompt) + len(ids))
        steps = _load_steps(Path(folder) / (request_id + ".jsonl"), engine_prefix, prompt, ids)
    except OSError:
        raise ServiceError("Local vLLM worker trace unavailable") from None
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        raise ServiceError("Malformed local vLLM worker trace") from None
    reply["vllm"] = {"ids": ids, "steps": steps, "dtype": steps[0]["dtype"]}
