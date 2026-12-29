"""Summarize matched waves from the local observer experiment without reading raw traces."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

if __package__:
    from .run import CASES, plan, require
else:
    from run import CASES, plan, require

PAIRS = ("AB", "AL", "BL", "AF", "BF", "LF")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def valid_hash(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def validate_wave(x):
    width, cap, _ = CASES[x["case"]]
    rs = x["replies"]
    require(len(rs) == width, "incomplete wave")
    require(all(0 <= r["start_ms"] < r["end_ms"] < math.inf for r in rs), "timing")
    require(
        min(r["start_ms"] for r in rs) == 0
        and max(r["end_ms"] for r in rs) == x["ms"]
        and max(r["start_ms"] for r in rs) == x["skew_ms"] < min(r["end_ms"] for r in rs),
        "overlap or duration",
    )
    traced = x["tag"] in ("L", "F")
    for r in rs:
        require(
            valid_hash(r["text"])
            and 0 < r["tokens"] <= cap
            and r["finish"] in ("stop", "length")
            and r["prompt_tokens"] > 0,
            "bad output",
        )
        fields = {"prompt_hash", "ids_hash", "shapes"}
        require(set(r) & fields == (fields if traced else set()), "unexpected evidence")
        if not traced:
            continue
        require(valid_hash(r["prompt_hash"]) and valid_hash(r["ids_hash"]), "missing ID hash")
        shape = r["shapes"]
        require(shape and shape[0][0] == 1, "missing first step")
        last = 0
        for step, n, slot in shape:
            require(last < step <= r["tokens"] and 0 <= slot < n <= width, "shape")
            last = step


def schedule(r):
    return tuple(map(tuple, r["shapes"]))


def outputs(wave):
    # All rows in a wave have the same prompt. Compare bags, never client order.
    return Counter((r["text"], r["tokens"], r["finish"]) for r in wave["replies"])


def compare(left, right):
    a, b = outputs(left), outputs(right)
    return sum((a - b).values())


def trace_comparison(light, full):
    def signatures(wave):
        return Counter(schedule(r) for r in wave["replies"])

    def decisions(wave):
        return Counter((schedule(r), r["ids_hash"], r["finish"]) for r in wave["replies"])

    if signatures(light) != signatures(full):
        return None
    return decisions(light) == decisions(full)


def interval(values):
    return dict(median=median(values), low=min(values), high=max(values))


def summarize_case(case, groups, anchors):
    width = CASES[case][0]
    n = len(groups)
    durations = {t: [g[t]["ms"] for g in groups] for t in "ABLF"}
    delta = defaultdict(list)
    changes = {key: [] for key in PAIRS}
    matched = []
    for g in groups:
        a, b, light, full = [g[t]["ms"] for t in "ABLF"]
        base = (a + b) / 2
        delta["aa_abs"].append(100 * abs(a - b) / base)
        delta["light"].append(100 * (light / base - 1))
        delta["full"].append(100 * (full / base - 1))
        delta["full_vs_light"].append(100 * (full / light - 1))
        for pair in PAIRS:
            changes[pair].append(compare(g[pair[0]], g[pair[1]]))
        matched.append(trace_comparison(g["L"], g["F"]))
    stock_ms = {key: [w["ms"] for w in ws] for key, ws in anchors.items()}
    return dict(
        blocks=n,
        width=width,
        ms={k: median(v) for k, v in {**durations, **stock_ms}.items()},
        off_ms=median([(a + b) / 2 for a, b in zip(durations["A"], durations["B"], strict=True)]),
        paired_pct={k: interval(v) for k, v in delta.items()},
        slower_waves={k: sum(x > 0 for x in v) for k, v in delta.items() if k != "aa_abs"},
        changed_waves={p: sum(c > 0 for c in v) for p, v in changes.items()},
        unmatched_outputs={p: sum(v) for p, v in changes.items()},
        mixed_waves={t: sum(len(outputs(g[t])) > 1 for g in groups) for t in "ABLF"},
        off_distinct=len({o for g in groups for tag in "AB" for o in outputs(g[tag])}),
        stock_distinct=len({o for ws in anchors.values() for w in ws for o in outputs(w)}),
        off_stock_overlap=len(
            {o for g in groups for tag in "AB" for o in outputs(g[tag])}
            & {o for ws in anchors.values() for w in ws for o in outputs(w)}
        ),
        nonuniform={
            t: sum(
                any(any(step[1] != width for step in r["shapes"]) for r in g[t]["replies"])
                for g in groups
            )
            for t in "LF"
        },
        shape_matches=matched.count(True) + matched.count(False),
        id_mismatch_if_same_shape=matched.count(False),
        max_client_skew_ms=max(g[t]["skew_ms"] for g in groups for t in "ABLF"),
    )


def analyze(main, pre, post):
    require(main and pre and post, "all three stages required")
    n, m = len(main) // (4 * len(CASES)), len(pre) // len(CASES)
    require(n > 0 and n % 4 == 0 and m > 0, "incomplete cycle")
    prompts = defaultdict(set)
    counts = defaultdict(set)
    for waves, stock in ((main, False), (pre, True), (post, True)):
        expected = list(plan(stock, m if stock else n))
        require([(x["block"], x["case"], x["tag"]) for x in waves] == expected, "wrong wave order")
        for w in waves:
            validate_wave(w)
            prompt = CASES[w["case"]][2]
            for r in w["replies"]:
                counts[prompt].add(r["prompt_tokens"])
                if "prompt_hash" in r:
                    prompts[prompt].add(r["prompt_hash"])
    require(all(len(v) == 1 for v in [*prompts.values(), *counts.values()]), "prompt drift")
    cases = {}
    for case in CASES:
        groups = [dict() for _ in range(n)]
        for w in main:
            if w["case"] == case:
                groups[w["block"] - 1][w["tag"]] = w
        anchors = {
            name: [w for w in ws if w["case"] == case]
            for name, ws in (("pre", pre), ("post", post))
        }
        cases[case] = summarize_case(case, groups, anchors)
    return dict(
        main_waves=len(main),
        stock_waves=len(pre) + len(post),
        main_requests=sum(len(w["replies"]) for w in main),
        stock_requests=sum(len(w["replies"]) for w in pre + post),
        observed_requests=sum(len(w["replies"]) for w in main if w["tag"] in ("L", "F")),
        cases=cases,
    )


def analyze_fixed(rows, main):
    order = ("stock", "A", "L", "F")
    cases = ("solo", "four", "burst")
    rounds = len(rows) // (len(cases) * len(order))
    require(rounds >= 2 and rounds % 2 == 0, "use complete pairs of fixed rounds")
    expected = [
        (i + 1, case, t)
        for i in range(rounds)
        for case in (cases if i % 2 == 0 else reversed(cases))
        for t in (order if i % 2 == 0 else reversed(order))
    ]
    require([(r["block"], r["case"], r["tag"]) for r in rows] == expected, "wrong fixed order")
    prompt = {
        r["prompt_hash"]
        for w in main
        if w["case"] in cases
        for r in w["replies"]
        if "prompt_hash" in r
    }
    baseline = {}
    result = {}
    for w in rows:
        case, tag, rs = w["case"], w["tag"], w["replies"]
        width, cap, _ = CASES[case]
        require(len(rs) == width == w["width"], "wrong fixed width")
        for row, r in enumerate(rs):
            require(
                {r["prompt_hash"]} == prompt and r["finish"] == "length" and r["tokens"] == cap,
                "unexpected fixed workload",
            )
            require(all(valid_hash(r[k]) for k in ("ids_hash", "text", "kv_hash")), "fixed hash")
            if tag in ("L", "F"):
                require(r["shapes"] == [[1, width, row]], "wrong fixed shape")
        reference = baseline.setdefault(case, rs)
        keys = ("ids_hash", "text", "tokens", "kv_hash")
        flags = {k: [a[k] == b[k] for a, b in zip(reference, rs, strict=True)] for k in keys}
        require(
            {k: all(v) for k, v in flags.items()} == w["matches_first_stock"],
            "fixed summary mismatch",
        )
        if w["block"] == 1 and tag == "stock":
            continue
        info = result.setdefault(case, dict(comparisons=0, rows=0, mismatches={k: 0 for k in keys}))
        info["comparisons"] += 1
        info["rows"] += width
        for key in keys:
            info["mismatches"][key] += flags[key].count(False)
    for case, ref in baseline.items():
        exact = [
            w
            for w in main
            if w["case"] == case
            and w["tag"] in ("L", "F")
            and sorted(r["shapes"] for r in w["replies"])
            == [[[1, len(ref), i]] for i in range(len(ref))]
        ]
        result[case].update(
            aligned_http_waves=len(exact),
            aligned_http_id_mismatches=sum(
                any(r["ids_hash"] != ref[r["shapes"][0][2]]["ids_hash"] for r in w["replies"])
                for w in exact
            ),
        )
    return result


def report(folder):
    main = read(folder / "main.jsonl")
    data = analyze(main, read(folder / "stock-pre.jsonl"), read(folder / "stock-post.jsonl"))
    data["fixed"] = analyze_fixed(read(folder / "fixed.jsonl"), main)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    print(json.dumps(report(args.folder), indent=2, allow_nan=False))
