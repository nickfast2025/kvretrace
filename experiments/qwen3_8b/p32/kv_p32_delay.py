"""Post-hoc replication of delayed reverse changes from the frozen Qwen3-8B panel."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
KIT = BASE / "kv_p32.zip"
SHA = "73187353f73d9ea75a0f53e2d71f353494857b4f9eddfc716adb0ab589348658"
if not KIT.is_file() or hashlib.sha256(KIT.read_bytes()).hexdigest() != SHA:
    raise RuntimeError("Put the original kv_p32.zip beside kv_p32_delay.py")
sys.path.insert(0, str(KIT))

import runner  # noqa: E402
from backend import generate, load  # noqa: E402
from cohort import c  # noqa: E402
from confirm import patch  # noqa: E402
from panel import QUESTIONS  # noqa: E402
from search import replay_refs  # noqa: E402


def read_panel(path):
    with ZipFile(path) as z:
        plan, keys, records, confirms, stats = [
            json.loads(z.read(name + ".json"))
            for name in ("protocol", "keys", "search", "confirm", "summary")
        ]
    c.require(
        keys == runner.ALL and plan == runner.identity(plan["environment"], SHA), "wrong protocol"
    )
    c.require(runner.results(records, confirms, keys, runner.LAYERS) == stats, "panel audit failed")
    print("AUDIT_OK", stats, flush=True)
    cases = []
    for k in keys:
        if k not in confirms:
            continue
        result = confirms[k]["result"]
        rev = next(t for t in result["trials"] if t["action"] == "reverse")
        step, first = result["step"], rev["first"]
        if first is not None and first > step:
            print(f"DELAY_FOUND {k} step={step} first={first} lag={first - step}", flush=True)
            cases.append((records[k]["baseline"], records[k]["screen"], result))
    c.require(len(cases) == stats["delayed_reverse"], "reverse selection mismatch")
    return plan, cases


def first_change(a, b):
    n = min(len(a), len(b))
    return c.difference(a[:n], b[:n]) or (n + 1 if len(a) != len(b) else None)


def verify_delay(model, b, s, primary):
    refs = replay_refs(model, b, False, generate)
    target, donor = refs[4], refs[1]
    key, step = b["key"], b["step"]
    hit = s["winner"]
    coord = tuple(hit["coord"])
    c.require([float(refs[w]["kv"][coord]) for w in (1, 4)] == hit["values"], "changed values")
    c.require(
        target["score_hash"] == s["donor_hash"]
        and donor["score_hash"] == s["trials"][0]["score_hash"],
        "changed reference scores",
    )
    rev = next(t for t in primary["trials"] if t["action"] == "reverse")
    records = []
    for mode in ("undo", "reverse", "self", "reverse"):

        def edit(ts, action=mode):
            return patch(ts, target["kv"], donor["kv"], coord, action)

        r = generate(model, QUESTIONS[key], 4, step, change=edit)
        first = first_change(r["ids"], target["ids"])
        expected = rev if mode == "reverse" else target
        c.require(
            r["meta"]["peers"] == target["meta"]["peers"]
            and r["prompt"] == target["prompt"]
            and r["params"] == target["params"]
            and r["ids"][: step - 1] == target["ids"][: step - 1],
            "peer/prefix",
        )
        exact = r["meta"] == expected["meta"] and r["score_hash"] == expected["score_hash"]
        if mode != "reverse":
            c.require(exact and first is None, "failed reverse control")
        pair = None
        if first and first <= min(len(target["ids"]), len(r["ids"])):
            pair = [seq["ids"][first - 1] for seq in (target, r)]
        records.append(
            dict(
                action=mode,
                meta=r["meta"],
                score_hash=r["score_hash"],
                choice=r["decision"],
                first=first,
                write=r["write"],
                pair=pair,
                exact=exact,
            )
        )
    return dict(key=key, step=step, coord=coord, trials=records)


def summarize(result, primary):
    ref = next(t for t in primary["trials"] if t["action"] == "reverse")
    first = ref["first"]
    c.require(first is not None and first > primary["step"], "not a delayed change")
    trials = result["trials"]
    c.require(
        [t["action"] for t in trials] == ["undo", "reverse", "self", "reverse"], "trial order"
    )
    ok = all(t["exact"] and t["first"] is None for t in trials[::2])
    repeats = sum(
        t["exact"]
        and t["first"] == first
        and t["choice"] == ref["choice"]
        and t["write"] == ref["write"]
        for t in trials[1::2]
    )
    return dict(
        first=first,
        lag=first - primary["step"],
        controls_ok=ok,
        replicated=repeats,
        passed=ok and repeats == 2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inspect", action="store_true", help="Audit the result archive without a GPU"
    )
    parser.add_argument("--archive", type=Path, default=BASE / "p32-e4a1e370db7af7-032.zip")
    args = parser.parse_args()
    src = args.archive
    if not src.is_file():
        parser.error(
            f"Put the original 32-question archive beside this file or use --archive PATH. Missing {src}"
        )
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    plan, cases = read_panel(src)
    if args.inspect or not cases:
        return
    with ZipFile(KIT) as z:
        manifest = json.loads(z.read("model-manifest.json"))
    env = runner.check(BASE, manifest, verify=True)
    c.require(plan == runner.identity(env, SHA), "environment differs from original panel")
    import torch

    model = load(BASE / "Qwen3-8B", runner.LAYERS)
    results = []
    with torch.inference_mode():
        for b, s, primary in cases:
            print("REPLAY", b["key"], "two references + undo/reverse/self/reverse", flush=True)
            result = verify_delay(model, b, s, primary)
            result.update(summarize(result, primary))
            results.append(result)
            print(
                "DELAY_RESULT",
                b["key"],
                "step",
                result["step"],
                "first",
                result["first"],
                "lag",
                result["lag"],
                "controls_ok",
                result["controls_ok"],
                "replicated",
                str(result["replicated"]) + "/2",
                flush=True,
            )
    out = BASE / f"p32-delay-{time.time_ns()}.json"
    passed = all(r["passed"] for r in results)
    runner.save(
        out,
        dict(
            schema="p32-delay-v1",
            post_hoc=True,
            source_sha256=sha,
            protocol=plan,
            results=results,
            passed=passed,
        ),
    )
    print("REPORT", out, flush=True)
    print("DELAY_DONE | passed =", passed, "| No automatic shutdown.", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
