"""Read a frozen P3.2 panel as data. Check its records without running the model."""

import hashlib
import io
import json
import math
import re
import struct
import zipfile
import zlib
from pathlib import Path

from .causal import summarize_causal

# SHA-256 of runner.identity excluding "environment". This pins the original
# 32 prompts, ordering, runner, search limits and settings, never the results.
_PROTOCOL = "01bedaf1774c72672511f0e429f3f3281a6bc9a7e6258ed0507893ce66ae4088"
_FILES = ("protocol", "keys", "search", "confirm", "summary")
_LIMIT = 8 * 1024**2
_CAP = 112
_COLUMNS = range(72)
# Each layer, then its K and V separately. The last probe is the whole history.
_GROUPS = [cols for i in _COLUMNS[::2] for cols in ([i, i + 1], [i], [i + 1])]
_GROUPS.extend([list(_COLUMNS[::2]), list(_COLUMNS[1::2]), list(_COLUMNS)])
_ORDER = [(1, "self"), (1, "swap"), (1, "undo"), (4, "reverse"), (1, "swap")]


def _check(ok, reason):
    if not ok:
        raise ValueError(f"Invalid P3.2 archive: {reason}")


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _unique(items):
    result = dict(items)
    _check(len(items) == len(result), "duplicate JSON key")
    return result


def _read(path):
    with Path(path).open("rb") as f:
        data = f.read(_LIMIT + 1)
    _check(len(data) <= _LIMIT, "file exceeds 8 MiB")
    return data


def _json(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    # Reject nonfinite values and unpaired surrogates even in optional fields.
    json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
    return data


def _unpack(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members = z.infolist()
        _check(
            sorted(i.orig_filename for i in members) == sorted(f + ".json" for f in _FILES),
            "expected only the five panel JSON files",
        )
        _check(sum(i.file_size for i in members) <= _LIMIT, "unpacked size exceeds 8 MiB")
        _check(
            all(i.compress_type in (0, 8) and not i.flag_bits & 1 for i in members),
            "unsupported ZIP compression or encryption",
        )
        return [_json(z.read(n + ".json")) for n in _FILES]


def _num(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def _ids(pair):
    return len(pair) == 2 and pair[0] != pair[1] and all(_num(i, 0, 151935) for i in pair)


def _word(value):
    raw = struct.pack(">f", value)
    _check(
        type(value) in (int, float)
        and raw[-2:] == b"\0\0"
        and struct.unpack(">f", raw)[0] == value,
        "invalid BF16 value",
    )
    return raw[:2].hex()


def _choice(t, step):
    top = t["choice"]
    a, b = top["top_scores"]
    _check(
        set(top) == {"winner", "runner_up", "top_scores", "ties", "step"}
        and re.fullmatch("[0-9a-f]{64}", t["score_hash"])
        and type(top["step"]) is int
        and top["step"] == step
        and _ids([top["winner"], top["runner_up"]])
        and all(type(v) in (int, float) and math.isfinite(v) for v in (a, b))
        and a >= b
        and _num(top["ties"], 1, 151936)
        and (a == b) == (top["ties"] > 1),
        "top-two decision",
    )
    return top["winner"]


def _meta(arm):
    _check(
        _num(arm["tokens"], 1, _CAP)
        and (arm["finish"] == "stop" or (arm["finish"] == "length" and arm["tokens"] == _CAP)),
        "output length",
    )
    _check(
        all(re.fullmatch("[0-9a-f]{64}", arm[k]) for k in ("prompt_hash", "ids_hash", "kv_hash")),
        "input or output fingerprint",
    )


def _baseline(key, b, plan):
    a, d = b["arms"]["1"], b["arms"]["4"]
    _meta(a)
    _meta(d)
    p, step = a["prompt_len"], b["step"]
    _check(
        b["key"] == key
        and _num(p, 1, 4096)
        and p == d["prompt_len"]
        and a["prompt_hash"] == d["prompt_hash"]
        and a["params"] == d["params"] == plan["params"]
        and a["peers"] == []
        and d["peers"] == [[d["ids_hash"], d["kv_hash"]]] * 3,
        "baseline inputs or peers",
    )
    status = b["status"]
    row = dict(key=key, step=step, status=status, prompt=plan["questions"][key], prompt_len=p)
    if "stop" in (a["finish"], d["finish"]):
        _check(
            status == "short"
            and step is None
            and not {"changed_history", "earliest", "pair"}.intersection(b),
            "short baseline",
        )
        return row
    n = b["changed_history"]
    positions = 0 if step == 1 else p + (step or _CAP + 1) - 2
    _check(_num(n, 0, 72 * 8 * positions * 128) and bool(n) == ("earliest" in b), "history count")
    row["changed_history"] = n
    if n:
        e = b["earliest"]
        _check(
            set(e) == {"position", "layer", "part", "step"}
            and _num(e["position"], 0, positions - 1)
            and e["step"] == max(1, e["position"] - p + 2)
            and _num(e["layer"], 1, 36)
            and e["part"] in ("K", "V"),
            "first KV difference",
        )
        row["earliest"] = e
    _check((step is None) == (a["ids_hash"] == d["ids_hash"]), "baseline output")
    if step is None:
        _check(status == "same" and "pair" not in b, "matching paths")
    else:
        _check(_num(step, 1, _CAP) and _ids(b["pair"]), "first split")
        expected = "prefill" if step == 1 else "eligible" if n else "no_history"
        _check(status == expected, "search eligibility")
        row["pair"] = b["pair"]
    return row


def _schedule(trials, n):
    """Walk logged group sizes and split bounds in the frozen search order."""
    groups = trials[1 : 1 + len(_GROUPS)]
    counts = [t["n"] for i, t in enumerate(groups[:108]) if i % 3]
    _check(len(counts) == 72 and sum(counts) == n, "column counts")
    seeds = []
    for t, cols in zip(groups, _GROUPS, strict=True):
        _check(
            t["spec"] == {"cols": cols} and t["n"] == sum(counts[i] for i in cols),
            "group order or size",
        )
        if t["flipped"] and len(cols) == 1:
            seeds.append(t)
    probes = iter(trials[1 + len(groups) : -1])
    for best in sorted(seeds, key=lambda t: t["n"])[:6]:
        lo, hi = 0, best["n"]
        cols = best["spec"]["cols"]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            for start, end in ((lo, mid), (mid, hi)):
                t = next(probes)
                _check(
                    t["spec"] == dict(cols=cols, span=[start, end]) and t["n"] == end - start,
                    "split bounds",
                )
                if t["flipped"]:
                    lo, hi, best = start, end, t
                    break
            else:
                break
        if hi - lo == 1:
            _check(next(probes, None) is None, "extra split after hit")
            return best
    _check(next(probes, None) is None, "extra search records")
    return None


def _screen(row, sc):
    step, pair = row["step"], row["pair"]
    _check(all(row[k] == sc[k] for k in ("key", "step", "pair")), "search input")
    ts = sc["trials"]
    clean, full = ts[0], ts[len(_GROUPS)]
    one, four = clean["choice"], sc["donor"]
    _check(
        ts[-1] == clean
        and clean["spec"] == dict(cols=[])
        and clean["n"] == 0
        and one["winner"] == pair[0]
        and _choice(dict(choice=four, score_hash=sc["donor_hash"]), step) == pair[1],
        "baseline controls or donor",
    )
    for t in ts:
        changed = _choice(t, step) != pair[0]
        _check(
            t["flipped"] is changed and _num(t["n"], 0, row["changed_history"]), "probe decision"
        )
        if t["n"] == 0:
            _check(t["choice"] == one and clean["score_hash"] == t["score_hash"], "empty probe")
    hit = _schedule(ts, row["changed_history"])
    _check(hit == sc["winner"], "selected scalar")
    labels = sc["labels"]
    ids = pair + ([hit["choice"]["winner"]] if hit else [])
    _check(
        set(labels) == set(map(str, ids))
        and all(isinstance(v, str) and len(v) <= 512 for v in labels.values()),
        "token labels",
    )
    row.update(
        one=one,
        four=four,
        labels=labels,
        full=full["choice"],
        full_flip=full["flipped"],
        same_candidates=one["runner_up"] == pair[1] and four["runner_up"] == pair[0],
        group_hits=sum(t["flipped"] for t in ts[1 : len(_GROUPS) + 1]),
        probes=len(ts) - 2,
    )
    if hit is not None:
        j, h, pos, dim = hit["coord"]
        a, b = hit["values"]
        _check(
            _num(j, 0, 71)
            and hit["spec"]["cols"] == [j]
            and _num(h, 0, 7)
            and _num(pos, 0, row["prompt_len"] + step - 3)
            and _num(dim, 0, 127)
            and a != b,
            "scalar position or values",
        )
        row.update(
            layer=j // 2 + 1,
            part="KV"[j % 2],
            head=h,
            position=pos,
            feature=dim,
            values=[a, b],
            words=[_word(a), _word(b)],
            after=hit["choice"],
        )
    return hit


def _write(t, row):
    mode = t["action"]
    _check(
        t["write"]
        == dict(
            net=int(mode in ("swap", "reverse")),
            transient=int(mode != "self"),
            positions=row["prompt_len"] + row["step"] - 2,
        ),
        "cache write footprint",
    )


def _confirm(row, record, lock):
    b, sc = record["baseline"], record["screen"]
    hit = sc["winner"]
    step = row["step"]
    result = lock["result"]
    _check(
        lock["source"] == _digest(record)
        and result["key"] == row["key"]
        and result["step"] == step
        and all(result[k] == hit[k] for k in ("coord", "values")),
        "confirmation lock",
    )
    ts = result["trials"]
    _check([(t["width"], t["action"]) for t in ts] == _ORDER, "confirmation order")
    for t in ts:
        _write(t, row)
        width = t["width"]
        meta, first = t["meta"], t["first"]
        _meta(meta)
        base, donor = b["arms"][str(width)], b["arms"][str(5 - width)]
        _check(
            all(base[k] == meta[k] for k in ("prompt_hash", "prompt_len", "params", "peers")),
            "changed inputs or peers",
        )
        winner = _choice(t, step)
        expected, other = row["pair"] if width == 1 else reversed(row["pair"])
        _check(
            meta["tokens"] >= step
            and (first is None or _num(first, step, min(_CAP, meta["tokens"] + 1)))
            and (first is None) == (meta["ids_hash"] == base["ids_hash"])
            and (first == step) == (winner != expected),
            "first changed token",
        )
        _check(
            t["donor_token"] is (winner == other)
            and t["donor_output"] is (meta["ids_hash"] == donor["ids_hash"])
            and (not t["donor_output"] or t["donor_token"]),
            "donor match",
        )
        if t["donor_output"] or first is None:
            _check(meta["tokens"] == _CAP and meta["finish"] == "length", "matching output length")
        if t["action"] in ("self", "undo"):
            _check(
                meta == base
                and t["choice"] == row["one"]
                and t["score_hash"] == sc["trials"][0]["score_hash"],
                "negative control",
            )
    swaps = [ts[1], ts[4]]
    rev = ts[3]
    passed = all(
        t["first"] == step and t["choice"] == row["after"] and t["score_hash"] == hit["score_hash"]
        for t in swaps
    )
    _check(result["replicated"] is passed, "replication count")
    row.update(
        replicated=passed,
        both_donor_tokens=passed and all(t["donor_token"] for t in swaps),
        both_donor_outputs=passed and all(t["donor_output"] for t in swaps),
        repeat_same=swaps[0]["meta"]["ids_hash"] == swaps[1]["meta"]["ids_hash"],
        reverse_first=rev["first"],
        reverse_donor_token=rev["donor_token"],
    )


def _follow(row, record, primary, post):
    sc = record["screen"]
    reverse = primary["trials"][3]
    step, first = row["step"], row["reverse_first"]
    _check(
        post["step"] == step
        and post["coord"] == primary["coord"]
        and post["first"] == first
        and post["lag"] == first - step,
        "supplemental patch or lag",
    )
    ref = record["baseline"]["arms"]["4"]
    control = dict(meta=ref, choice=row["four"], score_hash=sc["donor_hash"], first=None)
    ts = post["trials"]
    _check([t["action"] for t in ts] == ["undo", "reverse", "self", "reverse"], "repeat order")
    for t in ts:
        _write(t, row)
        expected = reverse if t["action"] == "reverse" else control
        _check(
            t["exact"] is True
            and all(t[k] == expected[k] for k in ("meta", "choice", "score_hash", "first")),
            "repeat or control mismatch",
        )
        if t["action"] == "reverse" and first <= t["meta"]["tokens"]:
            _check(_ids(t["pair"]), "delayed token pair")
        else:
            _check(t["pair"] is None, "unexpected token pair")
    _check(
        ts[1]["pair"] == ts[3]["pair"]
        and post["controls_ok"] is True
        and post["replicated"] == 2
        and post["passed"] is True,
        "supplemental replication",
    )
    row["delay"] = dict(
        first=first,
        lag=first - step,
        pair=ts[1]["pair"],
        repeats=2,
        controls=2,
        same_step_logits=reverse["score_hash"] == sc["donor_hash"],
    )


def _load(raw, delay):
    plan, keys, records, confirmed, stats = _unpack(raw)
    env = plan["environment"]
    _check(
        plan["schema"] == "p32-hf-v1"
        and _digest({k: v for k, v in plan.items() if k != "environment"}) == _PROTOCOL,
        "unsupported protocol",
    )
    _check(
        env["model"] == "Qwen3-8B"
        and env["transformers"] == "4.57.3"
        and env["tf32"] is False
        and env["weights"] == "863b796013d5ea72ecce59eb0e95c4589ea7e04c469a48daccf0824b105a3f1d"
        and env["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
        and all(
            isinstance(env[k], str) and 0 < len(env[k]) < 256
            for k in ("python", "cuda", "gpu", "torch")
        )
        and len(env) == 9,
        "model environment",
    )
    _check(
        keys == plan["order"] and set(records) == set(keys) and set(confirmed) <= set(keys),
        "question list",
    )
    rows = []
    for key in keys:
        record = records[key]
        row = _baseline(key, record["baseline"], plan)
        sc = record["screen"]
        _check((sc is not None) == (row["status"] == "eligible"), "missing or unexpected screen")
        hit = _screen(row, sc) if sc is not None else None
        _check((hit is not None) == (key in confirmed), "confirmation set")
        if hit is not None:
            _confirm(row, record, confirmed[key])
        rows.append(row)

    if delay is not None:
        post = _json(_read(delay))
        _check(
            post["schema"] == "p32-delay-v1"
            and post["post_hoc"] is True
            and post["source_sha256"] == hashlib.sha256(raw).hexdigest()
            and post["protocol"] == plan
            and post["passed"] is True,
            "supplemental source or status",
        )
        delayed = [r for r in rows if r.get("reverse_first") and r["reverse_first"] > r["step"]]
        _check([r["key"] for r in post["results"]] == [r["key"] for r in delayed], "delayed subset")
        for row, item in zip(delayed, post["results"], strict=True):
            key = row["key"]
            _follow(row, records[key], confirmed[key]["result"], item)
    expected, _ = summarize_causal(rows)
    _check(_digest(stats) == _digest(expected), "summary counts")
    return rows, env


def load_archive(archive: Path, delay: Path | None = None):
    """Read P3.2 records only. A delayed observation is unverified without its sidecar."""
    try:
        return _load(_read(archive), delay)
    except (
        zipfile.BadZipFile,
        zlib.error,
        OSError,
        RuntimeError,
        EOFError,
        struct.error,
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
        StopIteration,
    ) as e:
        raise ValueError("Malformed P3.2 archive or missing evidence") from e
