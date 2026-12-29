"""Recheck the entire P3.1 panel from local logs with the Python standard library."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cohort import c, read
from confirm import ORDER, locked
from panel import CAP, plan_hash
from search import fingerprint, schedule

need = c.require


def check_base(b):
    a, d = b["arms"]["1"], b["arms"]["4"]
    need(all(a[t] == d[t] for t in ("prompt_hash", "prompt_len", "params")), "baseline input")
    need(
        not a["peers"] and d["peers"] == [[d["ids_hash"], d["kv_hash"]]] * 3,
        "baseline peer mismatch",
    )
    step = b["step"]
    if any(item["tokens"] != CAP or item["finish"] != "length" for item in (a, d)):
        need(b["status"] == "short" and step is None, "early end")
        return
    need((step is None) == (a["ids_hash"] == d["ids_hash"]), "split vs ID digest")
    need((b["changed_history"] > 0) == ("earliest" in b), "initial position")
    if step is None:
        need(b["status"] == "same", "identical panel")
    else:
        need(1 <= step <= CAP and len(set(b["pair"])) == 2, "split choices")
        status = "prefill" if step == 1 else "eligible" if b["changed_history"] else "no_history"
        need(b["status"] == status, "selection mismatch")


def check_screen(b, s, layers=28):
    step = b["step"]
    trials = s["trials"]
    need(
        trials[0] == trials[-1] and trials[0]["spec"] == dict(cols=[]) and trials[0]["n"] == 0,
        "replay control",
    )
    need(s["donor"]["winner"] == b["pair"][1] and s["donor"]["step"] == step, "donor decision")
    for t in trials:
        need(
            t["choice"]["step"] == step and t["flipped"] == (t["choice"]["winner"] != b["pair"][0]),
            "flip mismatch",
        )
        need(0 <= t["n"] <= b["changed_history"], "invalid edit count")
        if t["n"] == 0:
            need(
                not t["flipped"] and t["score_hash"] == trials[0]["score_hash"],
                "empty edit mismatch",
            )
    it = iter(trials[1:-1])

    def consume(spec):
        t = next(it, None)
        need(t is not None and t["spec"] == spec, "missing or reordered search")
        if "span" in spec:
            need(t["n"] == spec["span"][1] - spec["span"][0], "wrong span size")
        return t

    hit = schedule(consume, layers)
    need(next(it, None) is None and hit == s["winner"], "unrecorded probe or different winner")
    limit = 3 * layers + 1
    columns = [r["n"] for r in trials[1:limit] if len(r["spec"]["cols"]) == 1]
    need(
        len(columns) == layers * 2
        and sum(columns) == b["changed_history"] == trials[limit + 2]["n"],
        "full count",
    )
    need(
        [sum(columns[::2]), sum(columns[1::2])] == [t["n"] for t in trials[limit : limit + 2]],
        "part count",
    )
    for i in range(layers):
        need(trials[3 * i + 1]["n"] == sum(columns[2 * i : 2 * i + 2]), "layer count")
    if hit:
        j, h, pos, k = hit["coord"]
        need(
            hit["spec"]["cols"] == [j]
            and hit["n"] == 1
            and hit["flipped"]
            and 0 <= h < 8
            and 0 <= pos < b["arms"]["1"]["prompt_len"] + step - 2
            and 0 <= k < 128
            and len(set(hit["values"])) == 2,
            "invalid scalar",
        )
    return sum(t["flipped"] for t in trials[1 : limit + 3])


def check_confirm(b, s, result):
    hit = s["winner"]
    step = b["step"]
    need(
        result["step"] == step and all(result[k] == hit[k] for k in ("coord", "values")),
        "unlocked hit",
    )
    trials = result["trials"]
    need([(t["width"], t["action"]) for t in trials] == list(ORDER), "confirmation arms")
    for t in trials:
        w, mode = t["width"], t["action"]
        a, d = b["arms"][str(w)], b["arms"][str(5 - w)]
        meta = t["meta"]
        need(
            all(meta[k] == a[k] for k in ("prompt_hash", "params", "prompt_len", "peers")),
            "peer/input change",
        )
        need(
            t["write"]
            == dict(
                transient=int(mode != "self"),
                net=int(mode in ("swap", "reverse")),
                positions=a["prompt_len"] + step - 2,
            ),
            "net BF16 edits",
        )
        first = t["first"]
        original, other = b["pair"] if w == 1 else reversed(b["pair"])
        need(first is None or step <= first <= CAP, "change before patch")
        need((first is None) == (meta["ids_hash"] == a["ids_hash"]), "target output")
        need(
            t["choice"]["step"] == step and (first == step) == (t["choice"]["winner"] != original),
            "first choice",
        )
        need(
            t["donor_token"] == (t["choice"]["winner"] == other)
            and t["donor_output"] == (meta["ids_hash"] == d["ids_hash"]),
            "donor mismatch",
        )
        if mode in ("self", "undo"):
            need(
                meta == a
                and t["score_hash"] == s["trials"][0]["score_hash"]
                and t["choice"] == s["trials"][0]["choice"],
                "negative control",
            )
    swaps = [t for t in trials if t["action"] == "swap"]
    reverse = next(t for t in trials if t["action"] == "reverse")
    passed = all(
        t["first"] == step and t["score_hash"] == hit["score_hash"] and t["choice"] == hit["choice"]
        for t in swaps
    )
    need(passed == result["replicated"], "replication mismatch")
    return dict(
        replicated=passed,
        both_donor_tokens=passed and all(t["donor_token"] for t in swaps),
        both_donor_outputs=passed and all(t["donor_output"] for t in swaps),
        repeat_same=swaps[0]["meta"]["ids_hash"] == swaps[1]["meta"]["ids_hash"],
        reverse_first=reverse["first"],
        reverse_donor_token=reverse["donor_token"],
    )


def follow_up(out, rows, pairs, confirmed):
    selected = [
        r for r in rows if r.get("reverse_first") is not None and r["reverse_first"] > r["step"]
    ]
    if not (out / "delayed.jsonl").exists():
        return dict(observed=len(selected), retested=0, matched=0)
    header, *logs = read(out / "delayed.jsonl")
    keys = [r["key"] for r in selected]
    need(
        header == dict(post_hoc=True, keys=keys, source=fingerprint(out / "confirm.jsonl"))
        and [x["key"] for x in logs] == keys,
        "wrong supplemental set",
    )
    source = {b["key"]: (b, s) for b, s in pairs}
    for r, item in zip(selected, logs, strict=True):
        b, s = source[r["key"]]
        rev = next(t for t in confirmed[r["key"]]["trials"] if t["action"] == "reverse")
        trials = item["trials"]
        need(
            item["step"] == b["step"] and item["coord"] == s["winner"]["coord"],
            "wrong delayed intervention",
        )
        need(
            [t["action"] for t in trials] == ["undo", "reverse", "self", "reverse"],
            "follow-up controls",
        )
        for t in trials:
            swap = t["action"] == "reverse"
            ref = b["arms"]["4"]
            need(
                t["write"]
                == dict(
                    transient=int(t["action"] != "self"),
                    net=int(swap),
                    positions=ref["prompt_len"] + r["step"] - 2,
                ),
                "reverse footprint",
            )
            need(t["meta"]["peers"] == ref["peers"], "reverse peer change")
            exact = t["meta"] == (rev["meta"] if swap else ref) and t["score_hash"] == (
                rev["score_hash"] if swap else s["donor_hash"]
            )
            need(exact == t["exact"] and (swap or exact), "delayed control drift")
            if exact:
                need(t["first"] == (rev["first"] if swap else None), "delayed step mismatch")
        r["delay_verified"] = all(t["exact"] for t in trials)
        if r["delay_verified"]:
            need(trials[1]["pair"] == trials[-1]["pair"], "delayed ID pair mismatch")
            r["delay_pair"] = trials[1]["pair"]
    return dict(
        observed=len(selected),
        retested=len(logs),
        matched=sum(r["delay_verified"] for r in selected),
    )


def audit(out):
    pairs = locked(out)
    raw = read(out / "baseline.jsonl")
    confirm = read(out / "confirm.jsonl")
    need(
        [r["key"] for r in confirm] == [b["key"] for b, s in pairs if s["winner"]],
        "missing locked confirmations",
    )
    by_key = {r["key"]: r for r in confirm}
    screens = {b["key"]: s for b, s in pairs}
    rows = []
    for b in raw:
        check_base(b)
        key = b["key"]
        row = {k: v for k, v in b.items() if k not in {"arms", "plan"}}
        row["prompt_len"] = b["arms"]["1"]["prompt_len"]
        rows.append(row)
        if b["status"] != "eligible":
            continue
        s = screens[key]
        hits = check_screen(b, s)
        row.update(
            screen_hits=hits,
            probes=len(s["trials"]),
            full_history_flip=s["trials"][87]["flipped"],
            full_history_token=s["trials"][87]["choice"]["winner"],
            before=s["trials"][0]["choice"],
            donor=s["donor"],
            labels=s["labels"],
        )
        if s["winner"]:
            hit = s["winner"]
            col, head, pos, feat = hit["coord"]
            row.update(check_confirm(b, s, by_key[key]))
            row.update(
                layer=col // 2 + 1,
                part="KV"[col % 2],
                head=head,
                position=pos,
                feature=feat,
                values=hit["values"],
                after=hit["choice"],
            )

    def total(k):
        return sum(bool(r.get(k)) for r in rows)

    return dict(
        plan=plan_hash(),
        delayed_reverse=follow_up(out, rows, pairs, by_key),
        n=len(rows),
        observed_cache_changes=total("changed_history"),
        split_steps=[r["step"] for r in rows if r["step"] is not None],
        original_top_ties=sum(r.get("before", {}).get("ties", 0) > 1 for r in rows),
        confirmed_top_ties=sum(r["before"]["ties"] > 1 for r in rows if r.get("replicated")),
        tie_only_after=sum(
            r["before"]["ties"] == 1 and r["after"]["ties"] > 1 for r in rows if r.get("replicated")
        ),
        single_not_full=sum(not r["full_history_flip"] for r in rows if r.get("replicated")),
        statuses=dict(Counter(x["status"] for x in rows)),
        screened=len(screens),
        any_screen_hit=total("screen_hits"),
        full_history_flip=total("full_history_flip"),
        full_history_donor=sum(
            r["full_history_token"] == r["pair"][1] for r in rows if "full_history_token" in r
        ),
        probes=sum(r.get("probes", 0) for r in rows),
        locked=len(confirm),
        confirmed=total("replicated"),
        donor_token=total("both_donor_tokens"),
        donor_output=total("both_donor_outputs"),
        reverse_donor_token=total("reverse_donor_token"),
        controls=len(confirm) * 2,
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    print(json.dumps(audit(ap.parse_args().out), indent=2, ensure_ascii=False))
