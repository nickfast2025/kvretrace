"""Capture only tagged, successful cumulative vLLM outputs before chat formatting."""

import json
import os
import re
import stat
import sys
from functools import wraps
from hashlib import sha256
from pathlib import Path

_TAG = re.compile(r"kvr-[0-9a-f]{32}")


def _private(info):
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _ids(values):
    return isinstance(values, list) and values and all(type(t) is int and t >= 0 for t in values)


def _record(state, result):
    rid = state.external_req_id
    if (
        not isinstance(rid, str)
        or not _TAG.fullmatch(rid)
        or result.request_id != rid
        or not re.fullmatch(rid + r"-[0-9a-f]{8}", state.request_id)
        or state.output_kind.name != "CUMULATIVE"
        or type(state.n) is not int
        or state.n != 1
        or type(state.request_index) is not int
        or state.request_index != 0
        or len(result.outputs) != 1
    ):
        return None
    output = result.outputs[0]
    stop = output.stop_reason
    if (
        type(output.index) is not int
        or output.index != 0
        or output.finish_reason not in ("length", "stop")
        or not _ids(result.prompt_token_ids)
        or not _ids(output.token_ids)
        or not isinstance(output.text, str)
        or (
            stop is not None
            and (
                type(stop) is not int
                or output.finish_reason != "stop"
                or stop != output.token_ids[-1]
            )
        )
    ):
        return None
    return {
        "schema": "kvretrace.xiv.v1",
        "engine_id": state.request_id,
        "request_id": rid,
        "prompt_ids": result.prompt_token_ids,
        "ids": output.token_ids,
        "text_sha256": sha256(output.text.encode("utf-8")).hexdigest(),
        "finish_reason": output.finish_reason,
        "stop_reason": stop,
    }


def _publish(root, original_dir, record):
    # Recheck the directory on its open descriptor. Do not follow replacements
    # or overwrite an earlier receipt for the same external request.
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if not _private(info) or not os.path.samestat(info, original_dir):
            return
        name = record["request_id"] + ".output.json"
        data = json.dumps(record, separators=(",", ":")) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=directory)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data)
    finally:
        os.close(directory)


def install(module):
    if (
        os.environ.get("KVR_XI_VLLM") != "1"
        or getattr(sys.modules.get("vllm"), "__version__", None) != "0.16.0"
        or os.name != "posix"
    ):
        return
    configured = os.environ.get("KVR_VLLM_TRACE_DIR", "")
    root = Path(configured)
    if not root.is_absolute():
        return
    try:
        original_dir = root.lstat()
    except OSError:
        return
    if not _private(original_dir):
        return
    original = module.RequestState._new_request_output
    if getattr(original, "_kvr_xiv", False):
        return

    @wraps(original)
    def observe(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            if (
                result.finished is True
                and os.environ.get("KVR_XI_VLLM") == "1"
                and os.environ.get("KVR_VLLM_TRACE_DIR") == configured
            ):
                record = _record(self, result)
                if record is not None:
                    _publish(root, original_dir, record)
        except Exception:
            # The consumer rejects a missing or malformed receipt. Never turn
            # an observer failure into a failed engine request.
            pass
        return result

    observe._kvr_xiv = True
    module.RequestState._new_request_output = observe
