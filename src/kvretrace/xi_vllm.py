"""Local Xinference 5.1.0 chat diagnostics, optionally joined to vLLM 0.16.0."""

import hashlib
import json
import re
from pathlib import Path

from .service_http import ServiceError, _ids
from .vllm_trace import _load_steps, _unique_fields

_MAX_LOG = 32 * 1024 * 1024
_MAX_OUTPUT = 1 << 20


def _check(value):
    if not value:
        raise ServiceError("Missing, ambiguous or mismatched Xinference/vLLM evidence")


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _event(log, response_id):
    # Use only one local run's diagnostic stream. There is no separate "reply"
    # event when the server preserves the chat completion ID.
    key = _digest(response_id)[:32]
    key_bytes = key.encode("ascii")
    match = None
    with Path(log).open("rb") as stream:
        data = stream.read(_MAX_LOG + 1)
    _check(len(data) <= _MAX_LOG)
    for line in data.splitlines():
        _, marker, raw = line.partition(b"agent_inference ")
        if not marker or key_bytes not in raw:
            continue
        item = json.loads(raw, object_pairs_hook=_unique_fields)
        _check(item.get("response_id") != key)
        if item.get("inference_id") != key:
            continue
        _check(item.get("stage") not in ("reply", "pd_prefill") and "pd_role" not in item)
        if item.get("stage") == "engine":
            if match is not None:
                raise ServiceError("Duplicate Xinference engine events for this reply")
            match = item
    if match is None:
        raise ServiceError("No matching Xinference engine event in this log")
    _check(match["name"] == "vLLM")
    _check(type(match["replica"]) is int and match["replica"] >= 0)
    for field in ("input_tokens", "output_tokens"):
        _check(type(match[field]) is int and match[field] > 0)
    if "cached_tokens" in match:
        _check(type(match["cached_tokens"]) is int and match["cached_tokens"] == 0)
    return {k: match[k] for k in ("name", "replica", "input_tokens", "output_tokens")}


def _trace(folder, rid, reply, event):
    root = Path(folder)
    receipt = root / (rid + ".output.json")
    if not receipt.is_file() or receipt.is_symlink():
        raise ServiceError("Missing vLLM final output record for this Xinference request")
    with receipt.open("rb") as stream:
        raw = stream.read(_MAX_OUTPUT + 1)
    _check(len(raw) <= _MAX_OUTPUT)
    frame = json.loads(raw, object_pairs_hook=_unique_fields)
    _check(
        set(frame)
        == {
            "schema",
            "request_id",
            "engine_id",
            "prompt_ids",
            "ids",
            "text_sha256",
            "finish_reason",
            "stop_reason",
        }
    )
    _check(frame["schema"] == "kvretrace.xiv.v1" and frame["request_id"] == rid)
    _check(frame["text_sha256"] == _digest(reply["text"]))
    _check(frame["finish_reason"] == reply["finish_reason"])
    prompt = _ids(frame["prompt_ids"], event["input_tokens"])
    ids = _ids(frame["ids"], event["output_tokens"])
    _check(prompt and ids)
    stop = frame["stop_reason"]
    _check(
        stop is None or (type(stop) is int and stop == ids[-1] and reply["finish_reason"] == "stop")
    )
    _check(reply["prompt_token_ids"] in (None, prompt) and reply["token_ids"] in (None, ids))
    steps = _load_steps(root / (rid + ".jsonl"), rid, prompt, ids)
    _check(steps[0]["engine_id"] == frame["engine_id"])
    reply.update(
        prompt_token_ids=prompt,
        token_ids=ids,
        vllm={"ids": ids, "steps": steps, "dtype": steps[0]["dtype"]},
    )


def attach_engine(reply, payload, log, folder, rid, model):
    """Fail closed on any broken link. No tokens or raw request IDs in public metadata."""
    try:
        _check(isinstance(rid, str) and re.fullmatch("kvr-[0-9a-f]{32}", rid))
        _check(payload["id"] == "chat" + rid and payload["model"] == model)
        _check(reply["finish_reason"] in ("stop", "length") and not reply["has_reasoning"])
        _check(reply["cached_tokens"] in (None, 0))
        choice = payload["choices"][0]
        _check(type(choice["index"]) is int and choice["index"] == 0)
        message = choice["message"]
        _check(not message.get("tool_calls") and not message.get("function_call"))
        event = _event(log, payload["id"])
        n, m = event["input_tokens"], event["output_tokens"]
        usage = payload["usage"]
        for key, length in (
            ("prompt_tokens", n),
            ("completion_tokens", m),
            ("total_tokens", n + m),
        ):
            _check(type(usage[key]) is int and usage[key] == length)
        if folder is not None:
            _trace(folder, rid, reply, event)
        else:
            # Identical comparison scope across both uninstrumented runs, even if
            # a future HTTP serializer adds optional ID fields to some replies.
            reply.update(prompt_token_ids=None, token_ids=None, logprobs=None)
        reply["xi_engine"] = event
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        raise ServiceError("Unreadable or invalid local Xinference/vLLM evidence") from None
