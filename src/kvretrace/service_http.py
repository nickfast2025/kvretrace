"""Minimal non-streaming client for OpenAI-compatible generation endpoints."""

import http.client
import json
import re
import uuid
from pathlib import Path
from threading import TIMEOUT_MAX
from urllib.parse import urlsplit

_MAX_RESPONSE = 4 * 1024 * 1024


class ServiceError(RuntimeError):
    """A report-safe failure without the URL, request, credentials or raw server response."""


def _address(endpoint):
    if (
        not isinstance(endpoint, str)
        or not endpoint.isascii()
        or not endpoint.isprintable()
        or any(c in endpoint for c in " ?#\\")
    ):
        raise ValueError("Use an HTTP(S) API base without credentials, query or fragment")
    try:
        url = urlsplit(endpoint)
        port = url.port
    except ValueError:
        raise ValueError("Invalid API endpoint") from None
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or port == 0
        or not re.fullmatch(r"(?:[A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?", url.netloc)
    ):
        raise ValueError("Use an HTTP(S) API base without credentials, query or fragment")
    return url


def _ids(values, count):
    # Optional fields may be missing, truncated or silently ignored by the API.
    if not isinstance(values, list) or not values:
        return None
    if count is not None and (type(count) is not int or count != len(values)):
        return None
    return values if all(type(v) is int and v >= 0 for v in values) else None


def _probabilities(raw, ids, chat):
    if not ids or not isinstance(raw, dict):
        return None
    if chat:
        items = raw.get("content")
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            return None
        scores = [i.get("logprob") for i in items]
    else:
        scores = raw.get("token_logprobs")
    if not isinstance(scores, list) or len(scores) != len(ids):
        return None
    # Never turn a partial list into a purportedly step-aligned signal.
    if any(type(s) not in (int, float) or not -9999 < s <= 0 for s in scores):
        return None
    return [float(s) for s in scores]


def _parse(payload, chat):
    if not isinstance(payload, dict) or payload.get("error"):
        raise ServiceError("Unexpected service response")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ServiceError("Expected a single completion choice")
    choice = choices[0]
    message = choice.get("message") if chat else choice
    if not isinstance(message, dict):
        raise ServiceError("Expected a chat message")
    text = message.get("content" if chat else "text")
    if not isinstance(text, str):
        raise ServiceError("Expected a text response")
    text.encode("utf-8")  # Reject unpaired surrogates before downstream JSON/HTML export.
    usage = payload.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    output_details = usage.get("completion_tokens_details")
    reasoning = bool(
        message.get("reasoning_content")
        or message.get("reasoning")
        or choice.get("reasoning_content")
        or choice.get("reasoning")
        or (isinstance(output_details, dict) and output_details.get("reasoning_tokens"))
    )
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    # Native generated IDs can also cover hidden reasoning or tool calls.
    ids = None
    if not reasoning and not message.get("tool_calls"):
        ids = _ids(choice.get("token_ids"), usage.get("completion_tokens"))
    prompt_ids = choice.get("prompt_token_ids", payload.get("prompt_token_ids"))
    reason = choice.get("finish_reason")
    # Reports may include this value even when text export is disabled.
    if reason not in (
        None,
        "stop",
        "length",
        "tool_calls",
        "function_call",
        "content_filter",
        "error",
        "abort",
    ):
        reason = "other"
    return {
        "text": text,
        "token_ids": ids,
        "prompt_token_ids": _ids(prompt_ids, usage.get("prompt_tokens")),
        "finish_reason": reason,
        "cached_tokens": cached if type(cached) is int and cached >= 0 else None,
        "logprobs": _probabilities(choice.get("logprobs"), ids, chat),
        "has_reasoning": reasoning,
    }


class ServiceClient:
    """One direct HTTP connection per request. No proxy, redirect or retry."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api="chat",
        api_key=None,
        max_tokens=64,
        timeout=60,
        token_ids=False,
        logprobs=False,
        xi_trace_dir=None,
        vllm_trace_dir=None,
        xi_vllm_log=None,
        xi_vllm_trace_dir=None,
    ):
        url = _address(endpoint)
        if api not in ("chat", "completions"):
            raise ValueError("Choose chat or completions")
        if not isinstance(model, str) or not model.strip() or not model.isprintable():
            raise ValueError("Expected a non-empty model name")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX:
            raise ValueError("timeout must be a positive finite number")
        if type(token_ids) is not bool or type(logprobs) is not bool:
            raise ValueError("token_ids and logprobs must be booleans")
        self._headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key is not None:
            if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]+", api_key):
                raise ValueError("Expected a printable API key without whitespace")
            self._headers["Authorization"] = "Bearer " + api_key
        self._chat = api == "chat"
        self._xi_vllm_log = self._xi_vllm_dir = None
        if xi_vllm_log is not None or xi_vllm_trace_dir is not None:
            if not self._chat or url.hostname not in ("127.0.0.1", "::1", "localhost"):
                raise ValueError("Xinference/vLLM requires local non-streaming chat")
            if token_ids or logprobs or xi_trace_dir is not None or vllm_trace_dir is not None:
                raise ValueError("Use Xinference/vLLM separately from direct worker extensions")
            if (
                xi_vllm_log is None
                or not Path(xi_vllm_log).is_file()
                or Path(xi_vllm_log).is_symlink()
            ):
                raise ValueError("Expected one local Xinference diagnostic log")
            self._xi_vllm_log = Path(xi_vllm_log)
            if xi_vllm_trace_dir is not None:
                self._xi_vllm_dir = Path(xi_vllm_trace_dir)
                if not self._xi_vllm_dir.is_dir() or self._xi_vllm_dir.is_symlink():
                    raise ValueError("Expected a local Xinference/vLLM worker directory")
        if xi_trace_dir is not None and vllm_trace_dir is not None:
            raise ValueError("Choose only one worker trace directory")
        self._xi_trace_dir = None
        if xi_trace_dir is not None:
            if url.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("Xinference worker traces require a loopback endpoint")
            self._xi_trace_dir = Path(xi_trace_dir)
            if not self._xi_trace_dir.is_dir():
                raise ValueError("Expected an existing local Xinference trace directory")
        self._vllm_trace_dir = None
        if vllm_trace_dir is not None:
            if url.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("vLLM worker traces require a loopback endpoint")
            if not token_ids:
                raise ValueError("vLLM worker traces require token_ids=True")
            self._vllm_trace_dir = Path(vllm_trace_dir)
            if not self._vllm_trace_dir.is_dir():
                raise ValueError("Expected an existing local vLLM trace directory")
        self._connection = (
            http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        )
        self._host, self._port, self._timeout = url.hostname, url.port, timeout
        self._path = url.path.rstrip("/") + ("/chat/completions" if self._chat else "/completions")
        self._params = dict(model=model, temperature=0, n=1, stream=False, max_tokens=max_tokens)
        if token_ids:
            self._params["return_token_ids"] = True
        if logprobs:
            self._params["logprobs"] = True if self._chat else 1

    def generate(self, prompt: str) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a non-empty prompt")
        params = self._params.copy()
        if self._xi_vllm_log is not None:
            params["enable_thinking"] = False
        if self._xi_trace_dir or self._vllm_trace_dir or self._xi_vllm_log:
            params["request_id"] = "kvr-" + uuid.uuid4().hex
        if self._chat:
            params["messages"] = [{"role": "user", "content": prompt}]
        else:
            params["prompt"] = prompt
        conn = self._connection(self._host, self._port, timeout=self._timeout)
        try:
            conn.request("POST", self._path, json.dumps(params).encode(), self._headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise ServiceError(f"Generation failed with HTTP {response.status}")
                body = response.read(_MAX_RESPONSE + 1)
                if len(body) > _MAX_RESPONSE:
                    raise ServiceError("Generation response exceeds the size limit")
                if response.length:
                    raise ServiceError("Incomplete generation response")
            payload = json.loads(body.decode("utf-8-sig"))
            result = _parse(payload, self._chat)
            if self._xi_vllm_log is not None:
                from .xi_vllm import attach_engine

                attach_engine(
                    result,
                    payload,
                    self._xi_vllm_log,
                    self._xi_vllm_dir,
                    params["request_id"],
                    params["model"],
                )
            elif self._xi_trace_dir is not None:
                from .xi_trace import attach_trace

                attach_trace(result, payload, self._xi_trace_dir, params["request_id"], self._chat)
            elif self._vllm_trace_dir is not None:
                from .vllm_trace import attach_trace

                attach_trace(
                    result, payload, self._vllm_trace_dir, params["request_id"], self._chat
                )
            return result
        except TimeoutError:
            raise ServiceError("Generation request timed out") from None
        except (OSError, http.client.HTTPException, OverflowError):
            raise ServiceError("Generation connection failed") from None
        except (ValueError, RecursionError):
            raise ServiceError("Invalid generation response") from None
        finally:
            conn.close()
