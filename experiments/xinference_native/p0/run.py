"""Local, nonstreaming observer-effect experiment. No retries or server management."""

import argparse
import hashlib
import http.client
import json
import os
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

BIKE = "Describe five surprising uses for a bicycle."
MATH = "What is 39 + 40? Reply with just the integer."
CASES = {
    "solo": (1, 112, BIKE),
    "four": (4, 112, BIKE),
    "burst": (16, 64, BIKE),
    "math": (4, 32, MATH),
}
# Williams square. Each condition occupies every position once per four blocks.
ORDER = ("ABFL", "BLAF", "LFBA", "FALB")
PREFIX = {"A": "kvo-", "B": "kvo-", "L": "kvl-", "F": "kvr-", "stock": "kvo-"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def send(base, headers, body, barrier):
    connection = http.client.HTTPConnection(base.hostname, base.port, timeout=120)
    try:
        barrier.wait(timeout=15)
        start = time.monotonic_ns()
        connection.request("POST", "/v1/chat/completions", body, headers)
        with connection.getresponse() as response:
            raw = response.read()
            end = time.monotonic_ns()
            require(response.status == 200, f"HTTP {response.status}")
        return start, end, raw
    finally:
        connection.close()


def verify(raw, trace_dir, rid, tag):
    payload = json.loads(raw)
    require(len(payload["choices"]) == 1, "unexpected choice count")
    answer = payload["choices"][0]
    msg = answer["message"]
    text = msg["content"]
    count = payload["usage"]["completion_tokens"]
    require(
        text and not msg.get("reasoning_content") and not msg.get("tool_calls"), "hidden output"
    )
    require(answer["finish_reason"] in {"length", "stop"}, "unexpected finish")
    result = {
        "chars": len(text),
        "text": digest(text),
        "finish": answer["finish_reason"],
        "tokens": count,
        "prompt_tokens": payload["usage"]["prompt_tokens"],
    }
    path = trace_dir / (rid + ".json")
    if tag not in ("L", "F"):
        require(not path.exists(), "unexpected trace on control")
        return result
    trace = json.loads(path.read_bytes())
    require(trace["request_id"] == rid and "chat" + trace["chunk_id"] == payload["id"], "pairing")
    require(trace["text_sha256"] == result["text"], "text mismatch")
    require(len(trace["ids"]) == len(trace["steps"]) == count, "incomplete token trace")
    require(len(trace["prompt_ids"]) == result["prompt_tokens"], "prompt count")
    require(
        trace["schema"] == ("kvretrace.xi.v1" if tag == "F" else "kvretrace.xi.light.v1"), "mode"
    )
    changes = []
    for i, step in enumerate(trace["steps"], 1):
        size, slot = step["batch"], step["row"]
        require(0 <= slot < size, "invalid worker shape")
        require(("kv" in step) == (tag == "F"), "inconsistent worker mode")
        if tag == "F":
            require(len(step["kv"]) == 28 and all(len(kv) == 2 for kv in step["kv"]), "layers")
        if not changes or changes[-1][1:] != [size, slot]:
            changes.append([i, size, slot])
    result.update(
        shapes=changes,
        prompt_hash=digest(json.dumps(trace["prompt_ids"])),
        ids_hash=digest(json.dumps(trace["ids"])),
    )
    return result


def wave(pool, base, headers, model, folder, case, tag, block):
    width, cap, prompt = CASES[case]
    gate = threading.Barrier(width)
    ids = [PREFIX[tag] + uuid.uuid4().hex for _ in range(width)]
    futures = []
    for rid in ids:
        params = dict(
            model=model,
            temperature=0,
            max_tokens=cap,
            stream=False,
            n=1,
            messages=[dict(role="user", content=prompt)],
            request_id=rid,
        )
        futures.append(pool.submit(send, base, headers, json.dumps(params).encode(), gate))
    responses = [f.result() for f in futures]
    first = min(start for start, _, _ in responses)
    replies = []
    for rid, (start, end, raw) in zip(ids, responses, strict=True):
        item = verify(raw, folder, rid, tag)
        item["start_ms"] = (start - first) / 1e6
        item["end_ms"] = (end - first) / 1e6
        replies.append(item)
    ms = max(x["end_ms"] for x in replies)
    skew = max(x["start_ms"] for x in replies)
    require(skew < min(x["end_ms"] for x in replies), "client calls did not overlap")
    print(
        f"{block:02d} {case:6} {tag:5} {ms:.1f} ms, skew {skew:.2f} ms, "
        f"{len({x['text'] for x in replies})} distinct",
        flush=True,
    )
    return dict(
        block=block,
        case=case,
        tag=tag,
        ms=ms,
        skew_ms=skew,
        median_ms=statistics.median(x["end_ms"] - x["start_ms"] for x in replies),
        replies=replies,
    )


def plan(stock, blocks):
    for i in range(blocks):
        for j in range(len(CASES)):
            case = list(CASES)[(i + j) % len(CASES)]
            for tag in ["stock"] if stock else ORDER[(i + list(CASES).index(case)) % 4]:
                yield i + 1, case, tag


def run(url, model, key, folder, output, stock=False, blocks=8):
    base = urlsplit(url)
    require(
        base.hostname == "127.0.0.1"
        and base.scheme == "http"
        and base.port
        and base.path in ("", "/")
        and not base.username,
        "expected http://127.0.0.1:PORT",
    )
    require(blocks > 0 and (stock or blocks % 4 == 0), "use complete four-block cycles")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    with output.open("x", encoding="utf-8") as out, ThreadPoolExecutor(16) as pool:

        def measure(case, tag, block):
            record = wave(pool, base, headers, model, folder, case, tag, block)
            if block:
                out.write(json.dumps(record, separators=(",", ":")) + "\n")
                out.flush()
            time.sleep(0.15)

        for case in CASES:
            measure(case, "stock" if stock else "A", 0)
        for tag in ("stock", "stock") if stock else ("L", "F"):
            measure("math", tag, 0)
        for block, case, tag in plan(stock, blocks):
            measure(case, tag, block)
    print("FINISHED", output.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--blocks", type=int, default=8)
    a = ap.parse_args()
    run(
        a.base,
        a.model,
        os.environ["XI_KEY"],
        Path(os.environ["KVR_XI_TRACE_DIR"]),
        a.output,
        a.stock,
        a.blocks,
    )
