"""Audit a complete P3.2 archive and its post-hoc reverse trial using local code only."""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from zipfile import ZipFile

KIT = "73187353f73d9ea75a0f53e2d71f353494857b4f9eddfc716adb0ab589348658"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Support either the frozen runner or its local source tree. The result ZIP is data only.
base = Path(__file__).resolve().parent
kit = base / "kv_p32.zip"
if kit.is_file():
    if sha(kit) != KIT:
        raise ValueError("different runner")
    sys.path.insert(0, str(kit))
else:
    sys.path.insert(0, str(base.parents[1] / "xinference_native" / "p31"))
import runner  # noqa: E402
from audit import check_confirm, need  # noqa: E402


def top_two(choice, step):
    a, b = choice["top_scores"]
    need(choice["step"] == step and choice["winner"] != choice["runner_up"], "top two")
    need(math.isfinite(a) and math.isfinite(b) and a >= b, "score order")
    need(choice["ties"] >= 1 and (choice["ties"] > 1) == (a == b), "tie count")
    return {choice["winner"], choice["runner_up"]}


def word(value):
    bits = int.from_bytes(struct.pack(">f", value), "big")
    need(math.isfinite(value) and bits & 65535 == 0, "expected BF16")
    return f"{bits >> 16:04x}"


def follow_up(b, screen, primary, post):
    rev = next(t for t in primary["trials"] if t["action"] == "reverse")
    step, first = b["step"], rev["first"]
    need(first > step and post["first"] == first and post["lag"] == first - step, "delay")
    need(all(post[k] == primary[k] for k in ("key", "coord", "step")), "different patch")
    ref = b["arms"]["4"]
    ts = post["trials"]
    need([t["action"] for t in ts] == ["undo", "reverse", "self", "reverse"], "trial order")
    for t in ts:
        changed = t["action"] == "reverse"
        expect = (
            rev
            if changed
            else dict(meta=ref, choice=screen["donor"], score_hash=screen["donor_hash"], first=None)
        )
        need(
            t["write"]
            == dict(
                net=int(changed),
                transient=int(t["action"] != "self"),
                positions=ref["prompt_len"] + step - 2,
            ),
            "write footprint",
        )
        need(
            all(t[k] == expect[k] for k in ("choice", "meta", "score_hash", "first"))
            and t["exact"] is True,
            "replay mismatch",
        )
        pair = t["pair"]
        if changed and first <= min(ref["tokens"], t["meta"]["tokens"]):
            need(
                isinstance(pair, list)
                and len(pair) == 2
                and pair[0] != pair[1]
                and all(type(v) is int and v >= 0 for v in pair),
                "token pair",
            )
        else:
            need(pair is None, "unexpected token pair")
    need(ts[1]["pair"] == ts[3]["pair"], "repeats disagree")
    need(
        post["controls_ok"] is True and post["replicated"] == 2 and post["passed"] is True,
        "post-hoc summary",
    )
    return dict(
        first=first,
        lag=first - step,
        pair=ts[1]["pair"],
        repeats=2,
        controls=2,
        same_step_logits=rev["score_hash"] == screen["donor_hash"],
    )


def describe(b, sc, primary, post, groups):
    row = {k: v for k, v in b.items() if k != "arms"}
    row.update(prompt=runner.QUESTIONS[b["key"]], prompt_len=b["arms"]["1"]["prompt_len"])
    if not sc:
        return row
    trials = sc["trials"]
    one, four = trials[0]["choice"], sc["donor"]
    left = top_two(one, b["step"])
    right = top_two(four, b["step"])
    need([one["winner"], four["winner"]] == b["pair"], "baseline tokens")
    need(trials[groups]["spec"]["cols"] == list(range(2 * runner.LAYERS)), "full history index")
    row.update(
        one=one,
        four=four,
        same_candidates=left == right,
        labels=sc["labels"],
        full=trials[groups]["choice"],
        full_flip=trials[groups]["flipped"],
        group_hits=sum(t["flipped"] for t in trials[1 : groups + 1]),
        probes=len(trials) - 2,
    )
    if primary:
        verified = check_confirm(b, sc, primary)
        col, head, pos, dim = primary["coord"]
        values = primary["values"]
        after = sc["winner"]["choice"]
        top_two(after, b["step"])
        row.update(
            **verified,
            layer=col // 2 + 1,
            part="KV"[col % 2],
            head=head,
            position=pos,
            feature=dim,
            values=values,
            words=[word(x) for x in values],
            after=after,
        )
        if post is not None:
            row["delay"] = follow_up(b, sc, primary, post)
    return row


def review(archive, supplemental):
    with ZipFile(archive) as z:
        files = ["protocol", "keys", "search", "confirm", "summary"]
        need(sorted(z.namelist()) == sorted(k + ".json" for k in files), "archive members")
        need(all(i.file_size <= 16 * 1024 * 1024 for i in z.infolist()), "oversized member")
        plan, keys, records, confirms, stats = [json.loads(z.read(k + ".json")) for k in files]
    need(keys == runner.ALL and plan == runner.identity(plan["environment"], KIT), "wrong protocol")
    need(runner.results(records, confirms, keys, runner.LAYERS) == stats, "wrong summary")
    digest = sha(archive)
    post = json.loads(supplemental.read_bytes())
    need(
        post["schema"] == "p32-delay-v1"
        and post["post_hoc"] is True
        and post["source_sha256"] == digest
        and post["protocol"] == plan,
        "wrong supplemental source",
    )
    expected = []
    for key in keys:
        if key in confirms:
            p = confirms[key]["result"]
            rev = next(t for t in p["trials"] if t["action"] == "reverse")
            if (rev["first"] or 0) > p["step"]:
                expected.append(key)
    need(
        [r["key"] for r in post["results"]] == expected
        and len(expected) == stats["delayed_reverse"],
        "wrong delayed subset",
    )
    follow = {r["key"]: r for r in post["results"]}
    rows = [
        describe(
            records[k]["baseline"],
            records[k]["screen"],
            confirms.get(k, {}).get("result"),
            follow.get(k),
            plan["groups"],
        )
        for k in keys
    ]
    need(post["passed"] is True, "post-hoc status")
    screened = [r for r in rows if "one" in r]
    hits = [r for r in rows if r.get("replicated")]
    ties = {name: sum(r[name]["ties"] > 1 for r in screened) for name in ("one", "four")}
    observations = dict(
        screened=len(screened),
        same_candidates=sum(r["same_candidates"] for r in screened),
        tied=ties,
        exactly_one_tied=sum((r["one"]["ties"] > 1) != (r["four"]["ties"] > 1) for r in screened),
        full_changed=sum(r["full_flip"] for r in screened),
        single_without_full=[r["key"] for r in hits if not r["full_flip"]],
        broke_tie=sum(r["one"]["ties"] > 1 and r["after"]["ties"] == 1 for r in hits),
        prompt_hits=sum(r["position"] < r["prompt_len"] for r in hits),
        delayed_verified=len(follow),
    )
    return dict(
        source_sha256=digest,
        delay_sha256=sha(supplemental),
        environment=plan["environment"],
        summary=stats,
        observations=observations,
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("supplemental", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    data = review(args.archive, args.supplemental)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print("AUDIT_OK", json.dumps(data["summary"]))
    print("EXPLORATORY", json.dumps(data["observations"]))
    for row in data["rows"]:
        if "delay" in row:
            print("POST_HOC", row["key"], row["step"], json.dumps(row["delay"]))
