"""Read the just-written paged KV in a dedicated vLLM 0.16.0 test worker."""

import hashlib
import json
import logging
import os
import re
from contextlib import suppress
from pathlib import Path

import torch
import vllm
from vllm.v1.worker.gpu_worker import Worker

_ID = re.compile(r"(?:cmpl-(kvr-[0-9a-f]{32})-0|chatcmpl-(kvr-[0-9a-f]{32}))-[0-9a-f]{8}")
_XI_ID = re.compile(r"(kvr-[0-9a-f]{32})-[0-9a-f]{8}")
_LOG = logging.getLogger(__name__)


def require(ok):
    if not ok:
        raise RuntimeError("Unsupported vLLM trace layout or scheduler state")


def fingerprints(caches, slots):
    # FlashAttention exposes logical [K/V, block, offset, head, component].
    # Gather only the selected positions and transfer once. Do not cast BF16.
    shape = caches[0].shape
    require(len(shape) == 5 and shape[0] == 2)
    require(all(c.shape == shape and c.dtype == torch.bfloat16 for c in caches))
    require(len(slots) == len(set(slots)) and all(0 <= s < shape[1] * shape[2] for s in slots))
    slices = [c[:, s // shape[2], s % shape[2]] for s in slots for c in caches]
    raw = torch.stack(slices).contiguous().view(torch.uint8).cpu().numpy()

    def digest(x):
        return hashlib.blake2b(x, digest_size=16).hexdigest()

    return [
        [[digest(k), digest(v)] for k, v in layers]
        for layers in raw.reshape(len(slots), len(caches), 2, -1)
    ]


def record(runner, state, out):
    ids = list(runner.input_batch.req_ids)
    pattern = _XI_ID if os.environ.get("KVR_XI_VLLM") == "1" else _ID
    matches = [pattern.fullmatch(k) for k in ids]
    if not any(matches):
        return
    require(not runner.use_async_scheduling and state.spec_decode_metadata is None)
    require(len(runner.kv_cache_config.kv_cache_groups) == 1)
    require(isinstance(state.slot_mappings, dict) and bool(state.slot_mappings))
    mappings = list(state.slot_mappings.values())
    require(
        len(mappings) == len(runner.kv_caches) == runner.model_config.hf_config.num_hidden_layers
    )
    require(all(m is mappings[0] for m in mappings))
    batch = int(state.scheduler_output.total_num_scheduled_tokens)
    starts = runner.query_start_loc.np
    require(starts[0] == 0 and starts[len(ids)] == batch and len(mappings[0]) == batch)
    pending = []
    for i, (engine_id, match) in enumerate(zip(ids, matches, strict=True)):
        if not match:
            continue
        sampled = out.sampled_token_ids[out.req_id_to_index[engine_id]]
        if not sampled:
            continue
        require(len(sampled) == 1 and not runner.discard_request_mask.np[i])
        row = int(starts[i + 1]) - 1
        query = row + 1 - int(starts[i])
        pos = int(runner.positions.np[row])
        prompt = runner.requests[engine_id].prompt_token_ids
        step = pos + 2 - len(prompt)
        require(step >= 1 and query == (len(prompt) if step == 1 else 1))
        item = dict(
            schema="kvretrace.vllm.v1",
            engine_id=engine_id,
            step=step,
            position=pos,
            token=int(sampled[0]),
            dtype="torch.bfloat16",
            batch=batch,
            row=row,
            requests=len(ids),
            request_row=i,
            query=query,
        )
        if step == 1:
            item["prompt_ids"] = list(prompt)
        pending.append((match[match.lastindex], item))
    if not pending:
        return
    # Read the mappings and IDs used by this forward, not request order in the HTTP client.
    slots = mappings[0].tolist()
    inputs = runner.input_ids.gpu[:batch].tolist()
    selected = [slots[r["row"]] for _, r in pending]
    values = fingerprints(runner.kv_caches, selected)
    # Validate the entire batch before publishing any of its rows.
    for (_, r), kv in zip(pending, values, strict=True):
        r["kv"] = kv
        r["input_id"] = inputs[r["row"]]
        if r["step"] == 1:
            require(inputs[r["row"] + 1 - r["query"] : r["row"] + 1] == r["prompt_ids"])
    root = Path(os.environ["KVR_VLLM_TRACE_DIR"])
    for request, r in pending:
        path = root / (request + ".jsonl")
        flags = os.O_WRONLY | os.O_NOFOLLOW
        flags |= os.O_CREAT | os.O_EXCL if r["step"] == 1 else os.O_APPEND
        with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as f:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


class ProbeWorker(Worker):
    _kvr_recording_failed = False

    def load_model(self):
        config = self.vllm_config
        require(
            vllm.__version__ == "0.16.0" and config.model_config.hf_config.model_type == "qwen3"
        )
        require(config.model_config.enforce_eager and config.parallel_config.world_size == 1)
        require(
            not config.scheduler_config.async_scheduling
            and not config.cache_config.enable_prefix_caching
        )
        require(
            config.attention_config.backend.name == "FLASH_ATTN"
            and config.speculative_config is None
        )
        root = Path(os.environ["KVR_VLLM_TRACE_DIR"])
        require(
            root.is_dir() and root.stat().st_uid == os.getuid() and not root.stat().st_mode & 0o077
        )
        return super().load_model()

    @torch.inference_mode()
    def sample_tokens(self, grammar_output):
        if self._kvr_recording_failed:
            return super().sample_tokens(grammar_output)
        runner = self.model_runner
        state = runner.execute_model_state
        out = super().sample_tokens(grammar_output)
        if state is not None and out is not None:
            try:
                record(runner, state, out)
            except Exception:
                # Never resume an incomplete trace or append to a colliding file.
                # The reader rejects missing steps. Keep engine errors outside this guard.
                self._kvr_recording_failed = True
                with suppress(Exception):
                    _LOG.warning("KV Retrace recording failed. Tracing disabled for this worker.")
        return out
