"""Qwen3-8B multi-prompt replication, offline on a single card."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

from audit import check_base, check_confirm, check_screen
from backend import PARAMS, decision, generate, load
from cohort import c, compare
from confirm import verify
from panel import CAP, QUESTIONS, SEEDS
from preflight import check
from search import search

LAYERS = 36
PILOT = [k for k in QUESTIONS if k.endswith("-01")]
ALL = PILOT + [k for k in QUESTIONS if k not in PILOT]
KIT = Path(sys.argv[0]).resolve()


def identity(env, kit, layers=LAYERS):
    return dict(
        schema="p32-hf-v1",
        environment=env,
        kit=kit,
        backend="Transformers SDPA, BF16, no server, no extra KV quantization",
        layers=layers,
        groups=3 * layers + 3,
        cap=CAP,
        params=PARAMS,
        widths=[1, 4],
        target=0,
        seeds=SEEDS,
        order=ALL,
        questions=QUESTIONS,
        plan="First split, four to one. Scan all layers, bisect up to six hit columns. Lock per question before independent confirmation.",
        stopping="Fixed physical width through cap. Stop tokens truncate visible IDs. Short baseline pairs are recorded but not screened.",
    )


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def save(path, obj):
    # Atomically publish a complete question record; never replace existing work.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(f.name, path)
    finally:
        Path(f.name).unlink()


def read(path):
    return json.loads(path.read_bytes())


def baseline_and_screen(model, key, index):
    refs = {w: generate(model, QUESTIONS[key], w) for w in ((1, 4) if index % 2 == 0 else (4, 1))}
    b = dict(key=key, **compare(refs))
    del refs
    check_base(b)
    screen = None
    if b["status"] == "eligible":
        screen = search(model, b, layers=model.layers, generate_fn=generate, decide=decision)
        check_screen(b, screen, model.layers)
    return dict(baseline=b, screen=screen)


def validate(key, trial, layers):
    b, s = trial["baseline"], trial["screen"]
    check_base(b)
    c.require(b["key"] == key and b["arms"]["1"]["params"] == PARAMS, "baseline identity")
    c.require((b["status"] == "eligible") == bool(s), "incomplete search")
    if s:
        c.require(
            s["key"] == key and s["step"] == b["step"] and s["pair"] == b["pair"], "wrong question"
        )
        check_screen(b, s, layers)
    return bool(s and s["winner"])


def results(records, confirmations, keys, layers):
    statuses = Counter()
    metrics = Counter(
        dict(
            questions=len(keys),
            cache_change=0,
            eligible=0,
            locked=0,
            confirmed=0,
            donor_token=0,
            donor_output=0,
            delayed_reverse=0,
        )
    )
    c.require(set(records) == set(keys), "panel mismatch")
    expected = set()
    for k in keys:
        trial = records[k]
        b, s = trial["baseline"], trial["screen"]
        statuses[b["status"]] += 1
        metrics["cache_change"] += int(bool(b.get("changed_history")))
        metrics["eligible"] += int(s is not None)
        if not validate(k, trial, layers):
            continue
        expected.add(k)
        record = confirmations[k]
        c.require(
            record["source"] == digest(trial) and record["result"]["key"] == k,
            "unlocked confirmation",
        )
        outcome = check_confirm(b, s, record["result"])
        metrics["locked"] += 1
        metrics["confirmed"] += int(outcome["replicated"])
        metrics["donor_token"] += int(outcome["both_donor_tokens"])
        metrics["donor_output"] += int(outcome["both_donor_outputs"])
        metrics["delayed_reverse"] += int((outcome["reverse_first"] or 0) > b["step"])
    c.require(set(confirmations) == expected, "unexpected confirmation")
    return dict(**metrics, statuses=dict(statuses))


def record_path(folder, k, stage):
    return folder / f"{stage}-{k}.json"


def stage(home, folder, keys, mode, layers):
    import torch

    model = None
    start = time.monotonic()
    done = 0
    for i, k in enumerate(keys):
        path = record_path(folder, k, mode)
        if mode == "confirm":
            trial = read(record_path(folder, k, "search"))
            if not validate(k, trial, layers):
                continue
        if path.is_file():
            old = read(path)
            if mode == "search":
                validate(k, old, layers)
            else:
                c.require(old["source"] == digest(trial), "saved data mismatch")
                check_confirm(trial["baseline"], trial["screen"], old["result"])
            print("RESUME", mode, k, flush=True)
            continue
        if model is None:
            print("LOAD", mode, "offline, no installation or download", flush=True)
            model = load(home / "Qwen3-8B", layers)
        with torch.inference_mode():
            if mode == "search":
                data = baseline_and_screen(model, k, i)
                hit = validate(k, data, layers)
                text = (
                    f"{data['baseline']['status']} split={data['baseline']['step']} candidate={hit}"
                )
            else:
                b, s = trial["baseline"], trial["screen"]
                outcome = verify(model, b, s, generate_fn=generate)
                outcome["coord"] = list(outcome["coord"])
                check_confirm(b, s, outcome)
                data = dict(source=digest(trial), result=outcome)
                text = f"replicated={outcome['replicated']}"
        save(path, data)
        done += 1
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"[{i + 1}/{len(keys)}] {mode} {k} {text} peak_GiB={peak:.2f} elapsed={time.monotonic() - start:.1f}s",
            flush=True,
        )
    print("STAGE_DONE", mode, done, flush=True)


def pack(folder, keys, plan):
    trials = {k: read(record_path(folder, k, "search")) for k in keys}
    valid = {
        k: read(record_path(folder, k, "confirm"))
        for k in keys
        if record_path(folder, k, "confirm").is_file()
    }
    stats = results(trials, valid, keys, plan["layers"])
    bundle = dict(protocol=plan, keys=keys, search=trials, confirm=valid, summary=stats)
    archive = folder.with_name(f"{folder.name}-{len(keys):03d}.zip")
    if not archive.is_file():
        with tempfile.NamedTemporaryFile(dir=folder.parent, suffix=".tmp", delete=False) as f:
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for name, obj in bundle.items():
                    z.writestr(name + ".json", encode(obj))
        try:
            os.link(f.name, archive)
        finally:
            Path(f.name).unlink()
    with zipfile.ZipFile(archive) as z:
        c.require(
            z.testzip() is None
            and all(z.read(k + ".json") == encode(v) for k, v in bundle.items()),
            "archive mismatch",
        )
    print("P32_RESULT", json.dumps(stats), flush=True)
    print("ARCHIVE", archive, flush=True)
    print("P32_DONE | No automatic shutdown.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("check", "pilot", "run"))
    ap.add_argument("--stage", choices=("search", "confirm"), help=argparse.SUPPRESS)
    ap.add_argument("--id", help=argparse.SUPPRESS)
    opts = ap.parse_args()
    home = Path.cwd()
    with zipfile.ZipFile(KIT) as z:
        manifest = json.loads(z.read("model-manifest.json"))
    env = check(home, manifest, verify=opts.command != "check" and not opts.stage)
    if opts.command == "check":
        print("CHECK_OK | sizes only; pilot and run verify all files before loading")
        return
    plan = identity(env, hashlib.sha256(KIT.read_bytes()).hexdigest())
    ident = digest(plan)[:14]
    keys = PILOT if opts.command == "pilot" else ALL
    folder = home / ("p32-" + ident)
    config = folder / "protocol.json"
    if opts.stage:
        c.require(opts.id == ident and read(config) == plan, "different environment")
        stage(home, folder, keys, opts.stage, LAYERS)
        return
    folder.mkdir(exist_ok=True)
    print("WORK", folder, len(keys), "questions | No automatic shutdown", flush=True)
    if not config.exists():
        save(config, plan)
    c.require(read(config) == plan, "different protocol")
    for mode in ("search", "confirm"):
        subprocess.run(
            [sys.executable, "-Bu", str(KIT), opts.command, "--stage", mode, "--id", ident],
            check=True,
        )
    pack(folder, keys, plan)


if __name__ == "__main__":
    main()
