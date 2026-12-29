"""Offline audit of the two crossed runs, screening log and fixed-coordinate replication."""

import argparse
import json
from collections import Counter
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name):
    return [
        json.loads(row)
        for row in (folder / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
    ]


def compare_rounds(first, second):
    names = (
        "base",
        "repeat",
        "self_early",
        "self_history",
        "early_pair",
        "early_key",
        "early_value",
        "early_all",
        "prompt",
        "generated",
        "history",
    )
    need(first[0] == second[0] and first[0]["first_split"] == 99, "baseline mismatch")
    expected = {(i, name) for i in (1, 4) for name in names}
    indexed = []
    for rows in (first, second):
        table = {(r["width"], r["name"]): r for r in rows[1:]}
        need(len(rows) == 1 + len(expected) and set(table) == expected, "incomplete arms")
        indexed.append(table)
    a, b = indexed
    need([r["name"] for r in first[3:]] == [r["name"] for r in reversed(second[3:])], "arm order")
    for key in expected:
        left, right = a[key], b[key]
        fields = (
            "first_change",
            "shared_prefix98",
            "matches_donor112",
            "token99",
            "candidate_scores",
            "changed_scores",
            "peers_verified",
            "write",
        )
        for field in ("ids_hash", "kv_hash", "prompt_hash", *fields):
            need(left[field] == right[field], "repetition mismatch")
        need(left["peers_verified"] == key[0] - 1, "peer check")
        if "choice" in left:
            need(left["choice"] == right["choice"], "sampler replay mismatch")
        if key[1] in ("repeat", "self_early", "self_history", "prompt"):
            base = b[key[0], "base"]
            need(
                all(right[k] == base[k] for k in ("ids_hash", "kv_hash", "choice")),
                "control failure",
            )
        if right["shared_prefix98"]:
            need(right["choice"]["winner"] == right["token99"], "different sampler answer")
        need(right["choice"]["step"] == min(99, right["first_change"] or 99), "unpaired decision")
    return b


def check_reference(fixed, arms):
    """Link both controls to the previous, uninstrumented run."""
    for w, case in ((1, "solo"), (4, "four")):
        (record,) = [
            r for r in fixed if r["block"] == 1 and r["tag"] == "stock" and r["case"] == case
        ]
        need(record["width"] == len(record["replies"]) == w, "reference batch")
        for reply in record["replies"]:
            need(
                reply["tokens"] == 112
                and all(
                    reply[k] == arms[w, "base"][k] for k in ("prompt_hash", "ids_hash", "kv_hash")
                ),
                "reference mismatch",
            )


def check_scan(scan, baselines):
    overview = {}
    for width in (1, 4):
        rows = [x for x in scan if x.get("width") == width]
        base, repeat = ([x for x in rows if x["phase"] == p] for p in ("baseline", "repeat"))
        need(len(base) == len(repeat) == 1, "missing step control")
        need(base[0]["score_hash"] == repeat[0]["score_hash"], "score replay drift")
        for x in base + repeat:
            need(
                not x["flipped"] and x["choice"] == baselines[width, "base"]["choice"],
                "selection drift",
            )
        screen = [x for x in rows if x["phase"] == "screen"]
        expected = {(j,) for j in range(56)} | {(j, j + 1) for j in range(0, 56, 2)}
        expected.update({tuple(range(56)), tuple(range(0, 56, 2)), tuple(range(1, 56, 2))})
        need(
            len(screen) == len(expected) and {tuple(x["spec"]["cols"]) for x in screen} == expected,
            "incomplete step screen",
        )
        tests = [x for x in rows if x["phase"] in ("screen", "narrow")]
        hits = [x for x in tests if x["flipped"]]
        for x in tests:
            need(x["flipped"] == (x["choice"]["winner"] != base[0]["choice"]["winner"]), "bad flip")
        confirmation = [x for x in rows if x["phase"] == "confirmed"]
        need(len(confirmation) == int(bool(hits)), "missing validation")
        if hits:
            best = min(hits, key=lambda x: x["changed_values"])
            trial = confirmation[0]
            need(
                trial["first_change"] == 99
                and trial["spec"] == best["spec"]
                and trial["choice"] == best["choice"]
                and trial["changed_values"] == best["changed_values"],
                "confirmation mismatch",
            )
        overview[str(width)] = dict(
            screen=len(screen),
            hits=sum(x["flipped"] for x in screen),
            narrowed=len(tests) - len(screen),
            replay_steps=len(tests) + 2,
            confirmed_values=confirmation[0]["changed_values"] if hits else None,
        )
    return overview


def check(folder):
    a, b = read(folder, "round1"), read(folder, "round2")
    scan = read(folder, "scan")
    spot = read(folder, "spot")
    arms = compare_rounds(a, b)
    if a[0]["p0_verified"]:
        check_reference(read(folder, "fixed"), arms)
    screen = check_scan(scan, arms)
    meta = spot[0]
    need(
        meta["coordinate"] == [3, 0, 23, 21] and meta["values"] == {"1": 0.279296875, "4": 0.28125},
        "wrong coordinate or values",
    )
    need(
        all(
            all(x[k] == a[0][k] for k in ("prompt_len", "first_split", "tokens", "changed_history"))
            for x in (scan[0], meta)
        ),
        "different baseline",
    )
    (hit,) = [x for x in scan if x["phase"] == "confirmed" and x["width"] == 1]
    need(
        hit["changed_values"] == 1
        and hit["scalar"]
        == dict(
            layer=2,
            part="V",
            head=0,
            position=23,
            feature=21,
            original=meta["values"]["1"],
            donor=meta["values"]["4"],
        ),
        "coordinate",
    )
    (winner,) = [
        x for x in scan if x["phase"] == "narrow" and x["width"] == 1 and x["spec"] == hit["spec"]
    ]
    tests = spot[1:]
    need(
        Counter((x["width"], x["name"]) for x in tests)
        == {
            (1, "self"): 2,
            (1, "late"): 2,
            (1, "undo"): 2,
            (4, "late"): 1,
            (1, "early"): 1,
            (4, "early"): 1,
        },
        "missing fixed-coordinate trials",
    )
    for x in tests:
        w, action = x["width"], x["name"]
        need(
            x["peers_verified"] == w - 1 and x["prompt_hash"] == arms[w, "base"]["prompt_hash"],
            "peer or prompt",
        )
        at = 6 if action == "early" else 99
        first = x["first_change"]
        need(
            (first is None or at <= first <= 112)
            and x["matches_target112"] == (first is None)
            and x["matches_target112"] == (x["ids_hash"] == arms[w, "base"]["ids_hash"])
            and x["matches_donor112"] == (x["ids_hash"] == arms[5 - w, "base"]["ids_hash"])
            and x["choice"]["step"] == x["original"]["step"] == min(99, first or 99)
            and x["shared_prefix98"] == (first is None or first >= 99),
            "inconsistent step or sequence",
        )
        if x["shared_prefix98"]:
            need(
                x["choice"]["winner"] == x["token99"]
                and x["original"] == arms[w, "base"]["choice"],
                "invalid paired choice",
            )
        if first is not None and first <= 99:
            need(x["choice"]["winner"] != x["original"]["winner"], "unchanged decision")
        need(
            x["before_step"] == at
            and x["word_check"]
            == dict(
                transient_words=int(action != "self"),
                net_words=int(action in ("late", "early")),
                positions=meta["prompt_len"] + at - 2,
            ),
            "wrong footprint",
        )
        if action in ("self", "undo"):
            need(
                x["first_change"] is None
                and x["changed_scores"] == 0
                and x["ids_hash"] == arms[w, "base"]["ids_hash"]
                and x["kv_hash"] == arms[w, "base"]["kv_hash"],
                "control changed",
            )
        if action == "late" and w == 1:
            need(
                x["first_change"] == 99
                and x["choice"] == winner["choice"]
                and x["scores_hash"] == winner["score_hash"]
                and x["ids_hash"] == arms[4, "base"]["ids_hash"],
                "single-value result did not replicate",
            )
    return dict(
        p0_verified=a[0]["p0_verified"],
        scalar=hit["scalar"],
        processed_before=hit["original"],
        processed_after=hit["choice"],
        rollouts_per_round=len(arms),
        matched_rounds=2,
        step_screen=screen,
        single_value_repeats=sum(x["width"] == 1 and x["name"] == "late" for x in tests),
        locked_trials=len(tests),
        controls_unchanged=sum(x["name"] in ("self", "undo") for x in tests),
        fixed_coordinate=[
            {k: x[k] for k in ("width", "before_step", "first_change", "matches_donor112")}
            for x in tests
            if x["name"] in ("late", "early")
        ],
        scope="One selected bicycle prompt on Qwen3-0.6B; no accuracy estimate.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.folder), indent=2))
