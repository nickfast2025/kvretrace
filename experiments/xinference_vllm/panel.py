"""Run an isolated local Xinference + vLLM comparison on public prompts."""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from kvretrace import inspect_service, render_service_html
from kvretrace.service_http import ServiceClient
from kvretrace.xi_vllm import _event, _trace

if __package__:
    from .compare_runs import compare_runs
else:
    from compare_runs import compare_runs

HERE = Path(__file__).resolve().parent
HOOK = HERE / "hook"
WORKER = HERE.parent / "vllm_native"
HOST = "127.0.0.1"
# Layer count, hidden width -> Xinference model size, GPU fraction, minimum device GiB.
PROFILES = {
    (28, 1024): ("0_6", 0.48, 7),
    (36, 4096): (8, 0.86, 22),
    (40, 5120): (14, 0.86, 36),
}
UID = "kvretrace-qwen3"
QUESTIONS = [
    {"id": "addition", "prompt": "What is 39 + 40? Reply with just the integer.", "expected": "79"},
    {"id": "bicycle", "prompt": "Describe five surprising uses for a bicycle."},
    {
        "id": "water",
        "prompt": "Explain how to measure exactly four liters using an empty three-liter jug and a five-liter jug. Give a table of every step and verify it.",
    },
    {"id": "zh-summary", "prompt": "用三句话解释为什么看见闪电以后，通常要等一会儿才听到雷声。"},
    {
        "id": "extract",
        "prompt": "Return only the invoice identifier in this line. Input: site 52, invoice PX-7048, total 82.55, paid. Output only its identifier.",
        "expected": "PX-7048",
    },
    {
        "id": "sequence",
        "prompt": "Write a short Python function that removes repeated items from a list of integers while preserving their original order.",
    },
]


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def profile(model):
    config = json.loads((model / "config.json").read_bytes())
    shape = config.get("num_hidden_layers"), config.get("hidden_size")
    check(
        config.get("model_type") == "qwen3"
        and config.get("architectures") == ["Qwen3ForCausalLM"]
        and not config.get("quantization_config")
        and not (model / "adapter_config.json").exists()
        and shape in PROFILES,
        "Expected a dense local Qwen3-0.6B, Qwen3-8B or Qwen3-14B checkpoint.",
    )
    index = model / "model.safetensors.index.json"
    files = (
        set(json.loads(index.read_bytes())["weight_map"].values())
        if index.is_file()
        else {"model.safetensors"}
    )
    check(
        files
        and files == {p.name for p in model.glob("*.safetensors") if p.is_file()}
        and (model / "tokenizer.json").is_file()
        and (model / "tokenizer_config.json").is_file(),
        "Missing tokenizer or unexpected safetensors shards.",
    )
    return shape


def preflight(model):
    check(sys.platform == "linux", "Run on a dedicated Linux or WSL test host.")
    shape = profile(model)
    check(
        all(
            p.is_file()
            for p in [
                HOOK / "sitecustomize.py",
                HOOK / "kvr_xiv_hook.py",
                WORKER / "kvr_worker.py",
                Path(sys.executable).parent / "xinference-local",
            ]
        ),
        "Missing observer sources or xinference-local next to the active interpreter.",
    )
    versions = {
        p: version(p)
        for p in (
            "xinference",
            "vllm",
            "torch",
            "transformers",
            "xoscar",
            "fastapi",
        )
    }
    for key, pin in {
        "xinference": "5.1.0",
        "vllm": "0.16.0",
        "torch": "2.9.1",
        "transformers": "4.57.3",
    }.items():
        check(versions[key].split("+")[0] == pin, f"Expected {key}=={pin}")
    # Release the temporary CUDA context before Xinference loads its own copy.
    code = """import json, torch
if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError('Expose exactly one GPU with native BF16 support')
print(json.dumps([torch.cuda.get_device_name(), *torch.cuda.mem_get_info()]))"""
    gpu, free, total = json.loads(
        subprocess.check_output([sys.executable, "-IB", "-c", code], timeout=90).splitlines()[-1]
    )
    size, fraction, minimum = PROFILES[shape]
    print(f"GPU {gpu} | {free / 2**30:.2f} GiB free | size {size}B | {shape[0]} layers")
    check(
        total >= minimum * 2**30 and free >= total * fraction + 0.35 * 2**30,
        "Insufficient VRAM for the chosen deployment. Use an idle GPU.",
    )
    return shape, gpu, versions


def post(port, path, method="GET", data=None, key=None, timeout=20):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    c = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        c.request(method, path, None if data is None else json.dumps(data).encode(), headers)
        with c.getresponse() as r:
            check(
                200 <= r.status < 300,
                f"Xinference {method} {path} returned {r.status}, inspect the private log locally.",
            )
            body = r.read(2**20)
            return json.loads(body) if body else None
    finally:
        c.close()


def login(proc, port, log):
    start = time.monotonic()
    last = 0
    while time.monotonic() - start < 350:
        check(proc.poll() is None, "Xinference startup failed. Inspect the private server log.")
        try:
            status = post(port, "/v1/admin/setup/status", timeout=4)
            check(status.get("needs_setup") is True, "Expected a fresh, isolated Xinference home.")
            tokens = re.findall(r"Setup token: (\S+)", log.read_text(errors="replace"))
            if tokens:
                break
        except (OSError, http.client.HTTPException):
            pass
        if time.monotonic() - start > last + 20:
            last = int(time.monotonic() - start)
            print("Starting Xinference", last, "s", flush=True)
        time.sleep(1)
    else:
        raise RuntimeError("Local server did not become ready.")
    cred = dict(username="kvretrace_test", password=secrets.token_urlsafe(30))
    post(port, "/v1/admin/setup", "POST", dict(**cred, setup_token=tokens[-1]))
    return post(port, "/token", "POST", cred)["access_token"]


def stop(proc):
    # Only the test service started in its own session.
    for sig, secs in [(signal.SIGINT, 25), (signal.SIGTERM, 10), (signal.SIGKILL, 5)]:
        if proc.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(secs)
            return
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError("Check the private test service shutdown.")


def model_args(model, shape, probe):
    size, fraction, _ = PROFILES[shape]
    cfg = dict(
        model_uid=UID,
        model_name="qwen3",
        model_type="LLM",
        model_engine="vLLM",
        model_size_in_billions=size,
        model_format="pytorch",
        quantization="none",
        model_path=str(model),
        n_gpu=1,
        replica=1,
        enable_virtual_env=False,
        trust_remote_code=False,
        enable_thinking=False,
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=False,
        attention_backend="FLASH_ATTN",
        enable_prefix_caching=False,
        max_model_len=512,
        max_num_seqs=8,
        max_num_batched_tokens=512,
        gpu_memory_utilization=fraction,
        generation_config="vllm",
    )
    if probe:
        cfg["worker_cls"] = "kvr_worker.ProbeWorker"
    return cfg


def save(p, data):
    if not isinstance(data, str):
        data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    check(
        not re.search(r"kvr-[0-9a-f]{32}|Bearer |setup_token|access_token", data),
        "Private identifier in an exported report.",
    )
    p.write_text(data, encoding="utf-8")


def serve(model, shape, base, mode, rounds, questions):
    folder = base / "reports"
    probe = mode == "probe"
    work = base / mode
    work.mkdir(mode=0o700)
    log = work / "server.log"
    tracing = None
    local = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("KVR_", "XINFERENCE_", "VLLM_"))
        and k not in ("PYTHONPATH", "VLLM_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    }
    local.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + local.get("PATH", os.defpath),
        PYTHONNOUSERSITE="1",
        XINFERENCE_HOME=str(work / "home"),
        XINFERENCE_ENABLE_VIRTUAL_ENV="0",
        XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL="1",
        XINFERENCE_AGENT_DIAGNOSTICS="1",
        VLLM_HOST_IP=HOST,
        VLLM_NO_USAGE_STATS="1",
        VLLM_BATCH_INVARIANT="0",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
    )
    if probe:
        tracing = work / "traces"
        tracing.mkdir(mode=0o700)
        local.update(
            KVR_XI_VLLM="1",
            KVR_VLLM_TRACE_DIR=str(tracing),
            PYTHONPATH=os.pathsep.join((str(HOOK), str(WORKER))),
        )
    with socket.socket() as s:
        s.bind((HOST, 0))
        port = s.getsockname()[1]
    print("START", mode, "| private log", log, flush=True)
    args = [Path(sys.executable).parent / "xinference-local", "--host", HOST, "--port", str(port)]
    with log.open("xb") as stream:
        p = subprocess.Popen(
            args,
            env=local,
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        key = None
        results = []
        try:
            key = login(p, port, log)
            print("LOAD", model.name, "1 GPU", mode, flush=True)
            post(
                port,
                "/v1/models?wait_ready=true",
                "POST",
                model_args(model, shape, probe),
                key,
                timeout=450,
            )
            endpoint = f"http://{HOST}:{port}/v1"
            # A single unscored and untagged warm-up, excluded from both reports.
            warm = ServiceClient(endpoint, UID, api_key=key, max_tokens=16, timeout=120)
            warm.generate(QUESTIONS[0]["prompt"])
            print("READY", mode, flush=True)
            for i in range(1, rounds + 1):
                cases = questions if i % 2 else list(reversed(questions))
                report = inspect_service(
                    endpoint,
                    UID,
                    cases,
                    api_key=key,
                    max_tokens=64,
                    timeout=120,
                    concurrency=[1, 2, 4] if i % 2 else [1, 4, 2],
                    xi_vllm_log=log,
                    xi_vllm_trace_dir=tracing,
                    include_text=True,
                    progress=lambda j, n, s, i=i, cases=cases: print(
                        mode, i, f"[{j}/{n}]", cases[j - 1]["id"], s, flush=True
                    ),
                )
                t = report["total"]
                print(
                    mode,
                    i,
                    "requests",
                    t["requests"],
                    "changed",
                    t["changed"],
                    "/",
                    t["comparisons"],
                    "errors",
                    t["errors"],
                    flush=True,
                )
                save(folder / f"{mode}-{i}.json", report)
                save(folder / f"{mode}-{i}.html", render_service_html(report))
                results.append(report)
                if t["errors"]:
                    raise RuntimeError(
                        "Request or trace validation failed. See the report and private log locally."
                    )
        finally:
            if key and p.poll() is None:
                with contextlib.suppress(Exception):
                    post(port, "/v1/models/" + UID, "DELETE", key=key, timeout=60)
            stop(p)
    return results


def verify_worker(work, results, model, layers):
    # Verify every reply again against the original tokenizer. The report only
    # receives aggregate counts. Engine request IDs and traces stay private.
    from tokenizers import Tokenizer

    expected, observed = Counter(), Counter()
    for report in results:
        for c in report["cases"]:
            for r in [c["reference"], c["control"], *(a for w in c["waves"] for a in w["outputs"])]:
                e = r["xi_engine"]
                check(e["replica"] == 0 and e["name"] == "vLLM", "Unexpected deployment")
                expected[
                    (
                        hashlib.sha256(r["text"].encode()).hexdigest(),
                        e["input_tokens"],
                        e["output_tokens"],
                        r["finish_reason"],
                    )
                ] += 1
    root = work / "traces"
    frames = sorted(root.glob("*.output.json"))
    check(
        len(frames) == sum(expected.values()) == len(list(root.glob("*.jsonl"))),
        "Incomplete worker files",
    )
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    steps = 0
    for path in frames:
        f = json.loads(path.read_bytes())
        rid = f["request_id"]
        check(
            path.name == rid + ".output.json" and re.fullmatch("kvr-[0-9a-f]{32}", rid),
            "Invalid tagged frame",
        )
        reply = dict(
            text=tokenizer.decode(f["ids"], skip_special_tokens=True),
            finish_reason=f["finish_reason"],
            token_ids=None,
            prompt_token_ids=None,
        )
        event = _event(work / "server.log", "chat" + rid)
        _trace(root, rid, reply, event)
        check(
            event["replica"] == 0 and len(reply["vllm"]["steps"][0]["kv"]) == layers,
            "Wrong replica or layer count",
        )
        observed[(f["text_sha256"], len(f["prompt_ids"]), len(f["ids"]), f["finish_reason"])] += 1
        steps += len(f["ids"])
    check(expected == observed, "Tokenizer and HTTP output groups differ")
    return dict(redecoded=len(frames), steps=steps, layers=layers, replica=0)


def run(model, out, pilot=False, check_only=False):
    shape, gpu, versions = preflight(model)
    if check_only:
        print("CHECK_OK | metadata and GPU only, no service started")
        return 0
    start = time.monotonic()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = Path(tempfile.mkdtemp(dir=out, prefix="xiv-"))
    check(base.stat().st_mode & 0o077 == 0, "Use a private Linux filesystem for --out.")
    folder = base / "reports"
    folder.mkdir(mode=0o700)
    rounds = 1 if pilot else 2
    questions = QUESTIONS[:2] if pilot else QUESTIONS
    print("WORK", base, "| no automatic shutdown", flush=True)
    off = serve(model, shape, base, "control", rounds, questions)
    on = serve(model, shape, base, "probe", rounds, questions)
    audit = verify_worker(base / "probe", on, model, shape[0])
    comparisons = []
    for i, (a, b) in enumerate(zip(off, on, strict=True), 1):
        result = compare_runs(a, b)
        save(folder / f"compare-{i}.json", result)
        comparisons.append(result["status"])
    cfg = model_args(model, shape, False)
    del cfg["model_path"]
    meta = dict(
        model="Qwen3-" + str(cfg["model_size_in_billions"]).replace("_", ".") + "B",
        gpu=gpu,
        versions=versions,
        profile="pilot" if pilot else "panel",
        rounds=rounds,
        observer=audit,
        model_args=cfg,
        elapsed_s=round(time.monotonic() - start, 1),
        warmups_excluded=2,
    )
    save(folder / "audit.json", meta)
    print("REPORTS", folder, "|", audit, "| observer comparisons", comparisons)
    return 0 if comparisons == ["matched"] * rounds else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Qwen3 checkpoint")
    parser.add_argument(
        "--out", type=Path, default=Path("reports"), help="Parent for the private run"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Two prompts, one round per mode")
    mode.add_argument("--check-only", action="store_true", help="Check the model and runtime")
    args = parser.parse_args()

    def interrupt(*args):
        raise KeyboardInterrupt

    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupt)
    return run(args.model.resolve(), args.out.resolve(), args.pilot, args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())
