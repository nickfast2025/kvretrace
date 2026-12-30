"""Standalone HTTP inspection report. No scripts or third-party resources."""

import json
import math
from html import escape

from .html import _STYLE
from .service import _control_drift, _schedule_totals, _totals

_EXTRA = """
body{width:min(1120px,92%);margin:auto}
main{width:100%}
#lang{position:absolute;opacity:0}
label[for=lang]{float:right;margin-top:20px;padding:5px 14px;border:1px solid var(--line);
 border-radius:6px;color:var(--sea);background:white;cursor:pointer}
#lang:focus-visible+label{outline:2px solid var(--sea)}
#lang:not(:checked)~* .en,#lang:checked~* .zh{display:none}
#lang:checked+label .zh,#lang:not(:checked)+label .en{display:inline}
#lang:checked+label .en,#lang:not(:checked)+label .zh{display:none}
header{margin-right:95px}
h1{font-size:clamp(26px,4vw,42px)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);padding:20px;border-radius:12px}
.stats .num{font:600 24px var(--mono)}
.stats p{color:#a6e7db;font-size:14px}
details{border:1px solid var(--line);padding:14px;background:white;border-radius:10px;margin-top:12px}
summary{cursor:pointer;color:var(--sea);font-weight:650}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.55 var(--mono);background:var(--mist);padding:12px;border-radius:8px}
mark{background:#ffd5ad;color:var(--ink)}
td,th{padding:10px}
small{display:block;margin-top:6px}
.pieces{display:flex;flex-wrap:wrap;gap:5px;margin:10px 0}
.pieces code{background:#eaf3f1;white-space:pre-wrap;overflow-wrap:anywhere;padding:6px 9px;border-radius:5px}
.pieces .hit{background:#ffd5ad}
.pieces small{font-size:11px;color:#344f52}
.path{padding:0;border:0;background:none;margin:5px 0 0}
.path summary{font-size:13px}
.path code{display:block;font-size:12px;line-height:1.8}
.schedule{margin:14px 0;padding:16px;background:var(--mist);border-left:3px solid var(--sea)}
.schedule p{margin-top:6px;font-size:14px}
.schedule b{color:var(--ink)}
.examples{display:grid;gap:8px;margin-top:12px}
.example{display:grid;grid-template-columns:1fr 1.05fr 1.15fr 1.15fr;gap:12px;background:white;
 border:1px solid var(--line);border-radius:9px;padding:14px 16px;font-size:15px}
.example>div{min-width:0;padding-left:15px;border-left:1px solid var(--line)}
.example>div:first-child{border:0;padding-left:0}
.example small{margin:0 0 3px}
.example code{font:13px var(--mono);color:var(--slate);white-space:pre-wrap}
.examples .hot{font-weight:650}
.steps summary{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.steps summary:before{content:"+";font:600 16px var(--mono)}
.steps[open] summary:before{content:"−"}
.steps summary small{margin:0 0 0 auto}
.step-row{border-top:1px solid var(--line);padding:14px 0 4px;margin-top:12px}
.step-label,.step-key{display:flex;align-items:center;gap:6px 14px;flex-wrap:wrap;font-size:14px}
.step-label small{margin:0}.step-key{margin:12px 0;color:var(--slate)}
.step-tag{padding:3px 7px;border-radius:5px;font-weight:600}
.step-key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px}
.step-match{background:#c9eed9;color:#0a4933}
.step-change{background:#ffd5d1;color:#812323}
.step-grid{display:grid;grid-template-columns:repeat(32,minmax(0,1fr));gap:3px;margin-top:9px}
.step-grid span{font:12px/25px var(--mono);border-radius:4px;text-align:center}
.step-grid .first-kv,.step-key .first-kv{text-decoration:underline 2px;text-underline-offset:3px}
.step-grid .first-split{box-shadow:inset 0 0 0 2px #b43033;font-weight:700}
.step-row .step-target{margin-left:auto}
@media(max-width:1040px){.step-grid{grid-template-columns:repeat(16,minmax(0,1fr))}}
@media(max-width:570px){.step-grid{grid-template-columns:repeat(8,minmax(0,1fr))}
.step-row .step-target,.steps summary small{margin-left:0}}
@media print{.step-row{break-inside:avoid}.step-grid,.step-tag{print-color-adjust:exact}}
.grid{grid-template-columns:1fr 1fr}
.grid>*{min-width:0}
@media(max-width:800px){.stats{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}
header{gap:4px;flex-direction:column;align-items:start}.brand{font-size:18px}.intro{margin:18px 0}
.example{grid-template-columns:1fr 1fr;gap:12px 5px;padding:12px;font-size:14px}
.example>div:nth-child(odd){border:0;padding-left:0}}
"""


def _t(en, zh):
    return f'<span class="en" lang="en">{en}</span><span class="zh" lang="zh-CN">{zh}</span>'


def _table(head, rows):
    titles = "".join(f"<th>{v}</th>" for v in head)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{titles}</tr></thead><tbody>{body}</tbody></table></div>'


def _status(r):
    state = r["status"]
    names = {
        "changed": _t("Changed", "输出改变"),
        "matched": _t("Matched", "观测一致"),
        "error": _t("Error", "请求失败"),
        "inconclusive": _t("Inconclusive", "无法判定"),
        "unstable": _t("Unstable", "基线不稳定"),
    }
    detail = r.get("reason") or r.get("error")
    if state == "matched" and r.get("finish_reason") == "length":
        names[state] = _t("Matched in window", "窗口内一致")
    elif state == "matched" and r.get("native"):
        names[state] = _t("Returned output matched", "返回输出一致")
    css = "gain" if state == "matched" else "loss"
    return f'<span class="tag {css}">{names[state]}</span>' + (
        f"<small>{escape(detail)}</small>" if detail else ""
    )


def _cut(text, position):
    if not position:
        return escape(text)
    k = position - 1
    return (
        escape(text[:k])
        + "<mark>"
        + escape(text[k : k + 1] or "∅")
        + "</mark>"
        + escape(text[k + 1 :])
    )


def _exact(reply):
    return {
        True: _t("Match", "匹配"),
        False: _t("Mismatch", "不匹配"),
        None: "—",
    }[reply.get("correct")]


def _token_windows(reply):
    split = reply.get("native", {}).get("split", {})
    if not split.get("windows"):
        return ""
    blocks = []
    for title, window in zip(
        (_t("Reference IDs", "基线词元"), _t("Test IDs", "测试词元")), split["windows"], strict=True
    ):
        tiles = []
        for item in window:
            value = item["decoded"]
            if not value or "\ufffd" in value:
                value = item["piece"]
            label = escape(repr(value)[1:-1].replace(" ", "␣"))
            css = "hit" if item["step"] == reply["first_token"] else ""
            tiles.append(
                f'<code class="{css}">{label}<small>#{item["step"]} · {int(item["id"])}</small></code>'
            )
        blocks.append(
            f'<div><small>{title}</small><div class="pieces">{"".join(tiles)}</div></div>'
        )
    return f'<div class="grid">{"".join(blocks)}</div>'


def _logprob_cell(reply):
    first = reply.get("first_logprob")
    steps = reply.get("logprob_steps")
    if steps is None:
        # Older reports can have a positive observation but no coverage field.
        return first or _t("Unmeasured", "未测得")
    if not steps:
        return _t("No shared token", "无共同词元")
    verdict = _t(f"Step {first}", f"第 {first} 步") if first else _t("Same", "一致")
    span = _t(f"{steps} checked", f"共比对 {steps} 步")
    delta = reply.get("max_logprob_delta")
    if delta:
        span += f" · max |Δ| {delta:.3g}"
    return f"{verdict}<small>{span}</small>"


def _logprob_summary(report):
    counts = report["total"].get("logprob")
    if not report.get("requested_logprobs") or not counts:
        return ""
    seen, changed = counts["measured"], counts["changed"]
    same = counts["changed_with_matching_output"]
    result = (
        _t(
            f"Of {seen} measured pairs, {changed} had different logprobs. "
            f"In {same} of these the returned output still matched.",
            f"能比较分数的 {seen} 组中，{changed} 组对数概率有变化，其中 {same} 组返回输出仍然一致。",
        )
        if seen
        else _t(
            "No comparable scores. Check token IDs, logprobs and the shared prefix.",
            "没有可比较的分数。请核对词元 ID、对数概率和共同前缀。",
        )
    )
    warning = ""
    if drift := counts["control_drift"]:
        warning = f'<p class="note">{_t(f"Serial scores varied despite matching outputs on {drift} prompts.", f"有 {drift} 道题在串行复测时已出现同词不同分。")}</p>'
    example = ""
    # Pair both observations from one reply. Group minima can come from different slots.
    if changed:
        candidates = (
            (case["id"], wave["concurrency"], slot, reply)
            for case in report["cases"]
            for wave in case["waves"]
            for slot, reply in enumerate(wave["outputs"], 1)
            if reply["status"] in ("matched", "changed") and reply.get("first_logprob")
        )
        name, width, slot, hit = max(candidates, key=lambda item: bool(item[3].get("first_token")))
        score, token = hit["first_logprob"], hit["first_token"]
        outcome = (
            _t(f"First different ID at step {token}", f"第 {token} 步词元 ID 首次不同")
            if token
            else _t("Same returned IDs", "返回的词元 ID 一致")
        )
        label = _t(f"Score changed at step {score}", f"第 {score} 步分数首次不同")
        example = f"<p><b>{escape(name)} · {width} × {slot}</b>　{label} → {outcome}</p>"
    return f"""<div class="schedule"><b>{_t("Did scores change on the same tokens?", "选中同一词元时，分数变了吗？")}</b>
<p>{result}</p>{example}
<p>{_t("No shared token", "无共同词元")} {counts["no_shared_tokens"]} · {_t("Unmeasured", "未测得")} {counts["unavailable"]}</p>
<p>{_t("Only compares the selected token's reported log probability on identical generated prefixes. Tiny differences count. This cannot locate a layer or establish a cause.", "仅比较共同前缀中同一词元的返回对数概率。微小差异也计入，无法据此定位层号或判断原因。")}</p>{warning}</div>"""


def _step_row(ref, reply, label):
    """Color cumulative token prefixes. A different stop boundary has no paired token."""
    if reply.get("scope") != "token_ids" or reply["status"] not in ("matched", "changed"):
        return ""
    a, b = ref["tokens"], reply["tokens"]
    first = reply["first_token"]
    limit = min(a, b)
    if not limit or (reply["status"] == "changed" and not first):
        # A visible-text change alone gives no position on the token axis.
        return ""
    boundary = first and first > limit
    native = reply.get("native", {})
    kv = native.get("first_kv")
    mark = None
    if kv:
        mark, layer = kv["step"], kv["layer"]
        parts = escape("+".join(kv["parts"]))
        evidence = _t(f"Step {mark}, layer {layer}", f"第 {mark} 步 · 第 {layer} 层")
        evidence += f" {parts}"
        if native.get("packed"):
            before, after = kv["batches"]
            evidence += " · " + _t("Packed rows", "计算行数") + f" {before} → {after}"
    elif native:
        evidence = _t("No KV change observed", "未见 KV 差异")
    else:
        evidence = _t("KV unmeasured", "未采集 KV")
    capped = "length" in (ref.get("finish_reason"), reply.get("finish_reason"))
    if boundary:
        outcome = _t(f"Stop boundary {first}", f"第 {first} 步停止边界不同")
    elif first:
        outcome = _t(f"Split at token {first}", f"第 {first} 个词元改选")
    elif capped:
        outcome = _t("Match in window", "窗口内一致")
    else:
        outcome = _t("Returned IDs match", "返回词元一致")
    badge = "step-change" if first else "step-match"
    if first and capped:
        outcome += " · " + _t("Capped", "达到上限")
    grade = _t("Ungraded", "未评分")
    if ref.get("correct") is not None and reply.get("correct") is not None:
        grade_css = "step-match" if reply["correct"] else "step-change"
        grade = _t("Exact", "精确匹配") + (
            f' · {_exact(ref)} → <span class="step-tag {grade_css}">{_exact(reply)}</span>'
        )
    # Bound each report row even for long completions. Show both events by number,
    # keeping the first split in view. No inference on tokens beyond a stop.
    n = limit if boundary else b
    start = max(1, min(n - 63, (first or mark or 1) - 31))
    end = min(n, start + 63)
    cells = []
    for step in range(start, end + 1):
        css = "step-change" if first and step >= first else "step-match"
        if step == mark:
            css += " first-kv"
        if step == first:
            css += " first-split"
        cells.append(f'<span class="{css}">{step}</span>')
    span = (
        _t(f"Showing {start}–{end} of {n}", f"显示 {start}–{end} 步，共 {n} 步") if n > 64 else ""
    )
    return f"""<div class="step-row"><div class="step-label">
<b>{label}</b><span>{evidence}</span><span class="step-tag {badge}">{outcome}</span>
<small class="step-target">{grade}</small></div>
<div class="step-grid" aria-hidden="true">{"".join(cells)}</div>
<small>{_t("Tokens · serial → concurrent", "词元数 · 串行 → 并发")} {a} → {b}　{span}</small></div>"""


def _steps(report):
    groups = []
    for case in report["cases"]:
        if case["control"]["status"] != "matched":
            continue
        rows = []
        changes = 0
        for wave in case["waves"]:
            for slot, reply in enumerate(wave["outputs"], 1):
                line = _step_row(case["reference"], reply, f"{wave['concurrency']} × {slot}")
                if line:
                    rows.append(line)
                    changes += reply["status"] == "changed"
        if rows:
            groups.append((case, changes, rows))
    if not groups:
        return ""
    focus = next((i for i, (_, count, _) in enumerate(groups) if count), 0)
    details = []
    for i, (case, changes, rows) in enumerate(groups):
        warning = ""
        if _control_drift(case["control"]):
            warning = _t("Serial worker drift", "串行复测已有内部差异")
        details.append(f"""<details class="steps"{" open" if i == focus else ""}>
<summary>{escape(case["id"])} {warning}<small>{changes} / {len(rows)} {_t("changed", "组变化")}</small></summary>
{"".join(rows)}</details>""")
    return f"""<section><h2>{_t("When did the output first change?", "从哪一步开始不同？")}</h2>
<p class="desc">{
        _t(
            "Each row compares one concurrent reply with the serial reference. Labels show clients × slot. "
            "Red means the generated prefix differs, even if later tokens agree. Exact checks use the target string.",
            "每行是一条并发回复与串行基线的对照，标为并发数 × 序号。红格表示累计输出已经分叉，后续单个词元仍可能相同。精确匹配单独核对目标字符串。",
        )
    }</p>
<div class="step-key"><span><i class="step-match"></i>{_t("Prefix matches", "累计一致")}</span>
<span><i class="step-change"></i>{_t("Prefix differs", "累计不同")}</span>
<span class="first-kv">{_t("First KV difference", "首次 KV 差异")}</span>
<span>{_t("Box · first different ID", "描边 · 首次改选")}</span></div>
{"".join(details)}</section>"""


def _case(row):
    ref = row["reference"]
    ctrl = row["control"]
    heading = f"<summary>{escape(row['id'])} · {_t('Serial repeat', '单请求复测')} {_status(ctrl)}</summary>"
    if _control_drift(ctrl):
        heading += f'<p class="note">{_t("Worker observations differed on serial repeat.", "单请求复测时，批量、行号或 KV 已有变化。")}</p>'
    if "prompt" in row:
        heading += f"<pre>{escape(row['prompt'])}</pre>"
    if "expected" in row:
        heading += (
            f"<small>{_t('Target text', '预期文本')}</small><pre>{escape(row['expected'])}</pre>"
        )
    if "error" not in ref:
        heading += f"<small>{_t('Serial finish', '基线结束状态')} · {escape(ref.get('finish_reason') or '—')}"
        if ref.get("correct") is not None:
            heading += f" · {_t('Exact match', '精确匹配')} · {_exact(ref)}"
        if ref.get("has_reasoning"):
            heading += f" · {_t('Separate reasoning reported', '服务另有推理内容')}"
        heading += "</small>"
    comparisons = [(_t("Repeat", "复测"), ctrl)]
    for wave in row["waves"]:
        comparisons.extend(
            (f"{wave['concurrency']} × {i}", r) for i, r in enumerate(wave["outputs"], 1)
        )
    items = []
    changes = {}
    for label, r in comparisons:
        if r["status"] in ("changed", "unstable") and "text" in r:
            ids = r.get("native", {}).get("split", {}).get("ids", [])
            changes.setdefault((r["text"], r["first_token"], tuple(ids)), (label, r))
        scope = {"token_ids": _t("IDs + text", "词元和文本"), "text": _t("Text", "仅文本")}.get(
            r.get("scope"), "—"
        )
        items.append(
            [
                label,
                _status(r),
                scope,
                r.get("first_token") or "—",
                r.get("first_char") or "—",
                _logprob_cell(r),
                _exact(r),
                escape(r.get("finish_reason") or "—"),
                r.get("cached_tokens") if r.get("cached_tokens") is not None else "—",
                r.get("elapsed_ms", "—"),
            ]
        )
    detail = ""
    for label, reply in changes.values():
        at = reply.get("first_char")
        detail += _token_windows(reply)
        detail += f"""<div class="grid"><div><small>{_t("Serial reference", "单请求基线")}</small><pre>{_cut(ref["text"], at)}</pre></div>
<div><small>{_t("Example change", "差异样例")} · {label}</small><pre>{_cut(reply["text"], at)}</pre></div></div>"""
    if not changes and "text" in ref:
        detail = (
            f"<small>{_t('Serial reference', '单请求基线')}</small><pre>{escape(ref['text'])}</pre>"
        )
    head = [
        _t("Clients × slot", "并发 × 序号"),
        _t("Verdict", "结果"),
        _t("Compared", "依据"),
        _t("Token", "词元"),
        _t("Char", "字符"),
        _t("Logprob", "对数概率"),
        _t("Exact", "精确匹配"),
        _t("Finish", "结束"),
        _t("Cached", "缓存数"),
        "ms",
    ]
    return f"<details>{heading}{detail}{_table(head, items)}</details>"


def _packed_rows(event):
    """Keep the packed token index separate from the worker's request index."""

    def pair(widths, rows):
        return " → ".join(
            f"{int(n)}[{int(i)}]" for n, i in zip(event[widths], event[rows], strict=True)
        )

    tokens = _t("Input tokens", "输入词元数")
    result = f"{tokens} {pair('batches', 'rows')}"
    if "requests" in event:
        result += f"<br>{_t('Requests', '请求数')} {pair('requests', 'request_rows')}"
    return result


def _path_cell(schedule):
    if not schedule:
        return _t("Unmeasured", "未记录")
    packed = any("requests" in event for event in schedule["segments"])
    labels = {
        "aligned": _t("Aligned", "逐步对齐"),
        "batch_changed": _t("Batch differs", "批量不同"),
        "row_only": _t("Row only", "仅行号不同"),
    }
    state = schedule["status"]
    css = "gain" if state == "aligned" else "loss"
    cell = f'<span class="tag {css}">{labels[state]}</span>'
    for key, label, field in (
        (
            "first_batch",
            _t("Input tokens", "输入词元数") if packed else _t("Batch", "批量"),
            "batches",
        ),
        ("first_row", _t("Token row", "词元行号") if packed else _t("Row", "行号"), "rows"),
    ):
        event = schedule[key]
        if event:
            a, b = event[field]
            step = event["step"]
            cell += f"<small>{label} · {_t(f'step {step}', f'第 {step} 步')} · {a} → {b}</small>"
    segments = []
    for event in schedule["segments"]:
        if packed:
            segments.append(f"<code>{event['step']} · {_packed_rows(event)}</code>")
            continue
        a, b = event["batches"]
        x, y = event["rows"]
        segments.append(f"<code>{event['step']} · {a}[{x}] → {b}[{y}]</code>")
    label = _t("Step · batch[row]", "起始步 · 批量[行号]")
    if packed:
        label = _t("Step · counts[rows]", "起始步 · 数量[行号]")
    return cell + f'<details class="path"><summary>{label}</summary>{"".join(segments)}</details>'


def _schedule_summary(report):
    counts = report["total"].get("schedule") or _schedule_totals(report["cases"])
    diff = counts["batch_changed"] + counts["row_only"]
    labels = [
        (_t("Aligned", "逐步对齐"), counts["aligned"]),
        (_t("Different batch", "批量不同"), counts["batch_changed"]),
        (_t("Row only", "仅行号不同"), counts["row_only"]),
        (_t("Unmeasured", "未记录"), counts["unknown"]),
    ]
    headline = "　·　".join(f"{label} <b>{value}</b>" for label, value in labels)
    notes = []
    if counts["aligned"]:
        notes.append(
            f"{_t('Token splits on aligned paths', '对齐组内选出不同词元')} "
            f"{counts['split_aligned']} / {counts['aligned']}"
        )
    if diff:
        notes.append(
            f"{_t('Token splits on different paths', '批量或行号不同时选出不同词元')} "
            f"{counts['split_unaligned']} / {diff}"
        )
    if counts["stop_boundaries"]:
        notes.append(
            f"{_t('Unpaired stop boundaries', '停止边界未配对')} {counts['stop_boundaries']}"
        )
    if counts["kv_without_output_change"]:
        notes.append(
            f"{_t('KV changed with matching output', 'KV 变化但输出相同')} "
            f"{counts['kv_without_output_change']}"
        )
    detail = "<p>" + "　·　".join(notes) + "</p>" if notes else ""
    if diff:
        detail += (
            "<p>"
            + _t(
                "For a fixed-schedule check, repeat with matching batch widths and row positions.",
                "这些回复可用于观察差异。要排除批量和行号的影响，请在两者逐步对齐的条件下复测。",
            )
            + "</p>"
        )
    if counts["control_drift"]:
        detail += (
            '<p class="note">'
            + _t(
                "Serial output matched but batch, row or KV differed. Check the control first.",
                "有单请求复测输出相同，但批量、行号或 KV 已经变化。请先检查基线。",
            )
            + f" × {counts['control_drift']}</p>"
        )
    return f'<div class="schedule">{headline}{detail}</div>'


def _example(case_id, wave):
    """Keep the batch, KV and output observations from the same reply."""
    candidates = [
        (i, r) for i, r in enumerate(wave["outputs"], 1) if r.get("native", {}).get("schedule")
    ]
    if not candidates:
        return ""
    index, reply = min(
        candidates,
        key=lambda pair: ("split" not in pair[1]["native"], pair[1]["native"]["first_kv"] is None),
    )
    native = reply["native"]
    schedule = native["schedule"]
    events = [e for e in (schedule["first_batch"], schedule["first_row"]) if e]
    path = _t("Aligned", "逐步对齐")
    if events:
        first = min(events, key=lambda e: e["step"])
        number = first["step"]
        path = _t(f"Step {number}", f"第 {number} 步")
        if native.get("packed"):
            path += f"<br>{_packed_rows(first)}"
        else:
            width = first["batches"][0] != first["batches"][1]
            path += " · " + (_t("batch", "批量") if width else _t("row", "行号"))
            path += " " + " → ".join(map(str, first["batches" if width else "rows"]))
    kv = native["first_kv"]
    found = _t("None observed", "未见差异")
    if kv:
        step, layer = kv["step"], kv["layer"]
        found = _t(f"Step {step}, layer {layer}", f"第 {step} 步 · 第 {layer} 层")
        found += " · " + escape("".join(kv["parts"]))
    token = reply["first_token"]
    count = native["shared_steps"]
    outcome = _t(f"Same first {count} IDs", f"前 {count} 个词元相同")
    if "split" in native:
        outcome = '<span class="hot">' + _t(f"Token {token}", f"第 {token} 个词元") + "</span>"
        split = native["split"]
        if "decoded" in split:
            words = [
                escape((s if s and "\ufffd" not in s else piece).replace(" ", "␣"))
                for s, piece in zip(split["decoded"], split["pieces"], strict=True)
            ]
            outcome += "<br><code>" + " → ".join(words) + "</code>"
    elif token:
        outcome = _t(f"Stop boundary {token}", f"停止边界 {token}")
    label = f"{wave['concurrency']} × {index}"
    return f"""<div class="example">
<div><small>{_t("Example · clients × slot", "样例 · 并发 × 序号")}</small><b>{escape(case_id)}</b> · {label}</div>
<div><small>{_t("First path difference", "批量或行号首次不同")}</small>{path}</div>
<div><small>{_t("First observed KV change", "首次可见 KV 差异")}</small>{found}</div>
<div><small>{_t("Output IDs", "输出词元")}</small>{outcome}</div></div>"""


def _engine_section(report):
    if not report.get("xinference_vllm"):
        return ""
    rows = []
    for case in report["cases"]:
        slots = [(_t("Reference", "基线"), case["reference"])]
        if "error" not in case["reference"]:
            slots.append((_t("Repeat", "复测"), case["control"]))
        for wave in case["waves"]:
            slots.extend(
                (f"{int(wave['concurrency'])} × {i}", reply)
                for i, reply in enumerate(wave["outputs"], 1)
            )
        for label, reply in slots:
            engine = reply.get("xi_engine")
            if engine:
                rows.append(
                    [
                        escape(case["id"]),
                        label,
                        int(engine["replica"]),
                        int(engine["input_tokens"]),
                        int(engine["output_tokens"]),
                    ]
                )
    mode = _t(
        "Engine log only. No worker rows or native token IDs were requested.",
        "本轮仅核对引擎日志，未采集实际计算行和原生词元 ID。",
    )
    if report.get("vllm_trace"):
        mode = _t(
            "Each verified request also matched the vLLM final output and every sampled worker step.",
            "每条通过核对的请求还匹配了 vLLM 最终输出与工作进程的逐步采样记录。",
        )
    matrix = _table(
        [
            _t("Prompt", "题目"),
            _t("Clients × slot", "并发 × 序号"),
            _t("Replica index", "副本序号"),
            _t("Input tokens", "输入词元"),
            _t("Output tokens", "输出词元"),
        ],
        rows,
    )
    return f"""<section><h2>Xinference → vLLM · {len(rows)} / {int(report["total"]["requests"])} {_t("verified requests", "条请求核对通过")}</h2>
<p class="desc">{mode} {_t("Replica indices are local to this deployment. Only the newest KV position per sampled step is checked in worker mode.", "副本序号只在本次部署内有意义。开启探针时，每步仅检查最新写入位置的各层 KV。")}</p>
<details><summary>{_t("Replica and usage by request", "查看每条请求的副本和词元计数")}</summary>{matrix}</details></section>"""


def _native_section(report):
    """Show the actual path of each reply without conflating client and worker rows."""
    packed = report.get("vllm_trace")
    if not (report.get("xinference_trace") or packed):
        return ""
    rows = []
    for case in report["cases"]:
        controls = [(_t("Repeat", "复测"), [case["control"]])]
        for clients, replies in controls + [
            (w["concurrency"], w["outputs"]) for w in case["waves"]
        ]:
            for i, r in enumerate(replies, 1):
                probe = r.get("native")
                if not probe:
                    continue
                schedule = probe.get("schedule")
                kv = probe["first_kv"]
                found = _t("No difference seen", "未见差异")
                if kv:
                    found = f"{kv['step']} / {kv['layer']} · {escape(' + '.join(kv['parts']))}"
                    if packed:
                        found += f"<small>{_t('Input position', '输入位置')} {int(kv['position'])}<br>{_packed_rows(kv)}</small>"
                    else:
                        found += f"<small>{_t('Rows', '批量')} {' → '.join(map(str, kv['batches']))}</small>"
                    if schedule:
                        context = (
                            _t("Aligned through this step", "至此步仍对齐")
                            if schedule["first_kv_aligned"]
                            else _t("Path differed by this step", "至此步已有错位")
                        )
                        found += f"<small>{context}</small>"
                split = probe.get("split")
                selected = (
                    _t("Stop boundary", "停止边界")
                    if r["first_token"]
                    else _t("Same IDs", "词元一致")
                )
                if split:
                    # The first different prediction ends the paired trace. The final
                    # segment also carries request counts, which split itself omits.
                    selected = (
                        _packed_rows(schedule["segments"][-1] if schedule else split)
                        if packed
                        else _t("Rows", "批量") + " " + " → ".join(map(str, split["batches"]))
                    )
                    if "ids" in split:
                        words = []
                        for token, text, piece in zip(
                            split["ids"], split["decoded"], split["pieces"], strict=True
                        ):
                            # One token may be a partial UTF-8 sequence.
                            label = text if text and "\ufffd" not in text else piece
                            words.append(f"<code>{escape(repr(label))}</code> · {token}")
                        selected = " → ".join(words) + f"<small>{selected}</small>"
                rows.append(
                    [
                        escape(case["id"]),
                        f"{clients} × {i}" if isinstance(clients, int) else clients,
                        _path_cell(schedule),
                        found,
                        r.get("first_token") or "—",
                        selected,
                        r.get("first_char") or "—",
                        probe["shared_steps"],
                    ]
                )
    if not rows:
        return (
            f"<p class='note'>{_t('No matched worker traces.', '未获得可对齐的工作进程记录。')}</p>"
        )
    examples = "".join(
        _example(case["id"], wave) for case in report["cases"] for wave in case["waves"]
    )
    title = _t("Did the worker use the same batches and rows?", "实际批量和行号一致吗？")
    guide = ""
    if packed:
        title = _t(
            "vLLM · Did the packed token rows change?", "vLLM · 输入词元的批量和行号变了吗？"
        )
        guide = (
            '<p class="desc">'
            + _t(
                "The worker packs input tokens from multiple requests into one forward pass. "
                "Brackets show the latest input token's row or the request's row in its own list. "
                "Alignment compares only the packed token count and token row. "
                "Both rows and input positions start at zero.",
                "vLLM 把同一次前向计算的输入词元排成一列。输入词元数后的方括号标出最新输入词元在这列中的行号，"
                "请求数后的方括号标出该请求在工作进程中的序号。对齐只比较扁平化后的输入词元数和词元行号。"
                "两种行号和输入位置都从 0 开始。",
            )
            + "</p>"
        )
    matrix = _table(
        [
            _t("Prompt", "题目"),
            _t("Clients × slot", "并发 × 序号"),
            _t("Physical path", "实际批量与行号"),
            _t("First KV · step / layer", "首次 KV 变化 · 步 / 层"),
            _t("Token", "首个不同词元"),
            _t("Reference → test", "基线 → 测试"),
            _t("Char", "字符"),
            _t("Steps checked", "对照步数"),
        ],
        rows,
    )
    return f"""<section><h2>{title}</h2>{guide}
<div class="examples">{examples}</div>
{_schedule_summary(report)}
<p class="desc">{
        _t(
            "Counts cover valid concurrent replies. Examples favor token splits, then KV changes. "
            "Expand each path to compare reference → test at each segment start. "
            "Steps and layers start at one. Checks include the first differing prediction "
            "or end at the last paired step.",
            "统计只含有效并发回复。每组优先展示有词元分歧、其次有 KV 差异的样例。"
            "展开轨迹查看各段起始步的基线 → 测试。步和层从 1 开始。检查截至首个不同词元的预测步或最后一个成对步骤。",
        )
        if packed
        else _t(
            "Counts cover valid concurrent replies. Examples favor a token split, then KV drift. Expand a path for step, batch width and zero-based row, from reference to test. Steps and layers start at one. Widths include padding. Checks end at the first changed token or the last paired step.",
            "统计只含有效并发回复。每组优先展示有词元分歧、其次有 KV 差异的样例。展开轨迹看各段起始步、批量和物理行号，左侧为基线。步和层从 1 开始，行号从 0 开始。批量可能含补算行。检查截至首个不同词元的预测步或最后一个成对步骤。",
        )
    }</p><details><summary>{_t("Show all worker paths", "查看全部逐步轨迹")}</summary>{
        matrix
    }</details><p class="desc">{
        _t(
            "Only the newest input KV is sampled at each layer. Step 1 checks the last prompt token. "
            "Later steps check the previous output token. These observations cannot establish "
            "that a batch or KV change caused an output change.",
            "每层只采集最新输入位置的 KV 指纹。第 1 步检查提示词的最后一个词元，后续各步检查上一步生成的词元。"
            "这些观测不能证明批量或 KV 变化导致了输出变化。",
        )
        if packed
        else _t(
            "KV checks cover the latest input position at each layer. Alignment does not verify other requests, kernels or causality. A normal stop boundary has no paired prediction. Partial bytes use tokenizer pieces.",
            "只核对每层最新输入位置的 KV 指纹。对齐无法确认同批其他请求、内核或因果关系。停止边界没有成对预测。下方词元片段用 ␣ 表示空格，遇到不完整字节时显示原始分词片段。",
        )
    }</p></section>"""


def _check_fields(value, field="", *, include_text):
    """Keep arbitrary text out of fields rendered as counts or coordinates."""
    if isinstance(value, dict):
        if field not in {
            "",
            "plan",
            "cases[]",
            "reference",
            "control",
            "waves[]",
            "outputs[]",
            "xi_engine",
            "native",
            "schedule",
            "first_row",
            "first_batch",
            "segments[]",
            "first_kv",
            "split",
            "windows[][]",
        }:
            raise ValueError("Unexpected nested object")
        for key, child in value.items():
            if "<" in key or (
                not include_text
                and key
                in {"text", "prompt", "expected", "windows", "decoded", "piece", "pieces", "ids"}
            ):
                raise ValueError("Unexpected field in saved inspection")
            _check_fields(child, key, include_text=include_text)
    elif isinstance(value, list):
        if field not in {
            "cases",
            "waves",
            "outputs",
            "concurrency",
            "segments",
            "batches",
            "rows",
            "requests",
            "request_rows",
            "batch_sizes",
            "batch_sizes[]",
            "request_counts",
            "request_counts[]",
            "parts",
            "ids",
            "windows",
            "windows[]",
            "pieces",
            "decoded",
        }:
            raise ValueError("Unexpected list")
        for child in value:
            _check_fields(child, field + "[]", include_text=include_text)
    elif isinstance(value, str):
        if field not in {
            "id",
            "model",
            "prompt",
            "expected",
            "text",
            "decoded",
            "piece",
            "pieces[]",
            "decoded[]",
            "status",
            "scope",
            "api",
            "schema",
            "finish_reason",
            "error",
            "reason",
            "dtype",
            "name",
            "parts[]",
        }:
            raise ValueError("Unexpected string in numeric metadata")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite metric")


def _check_steps(case):
    """Reject contradictory positions before assigning colors to a saved comparison."""
    ref = case["reference"]
    for wave in case["waves"]:
        if wave["concurrency"] != len(wave["outputs"]) or case["control"]["status"] != "matched":
            raise ValueError("Invalid concurrent group")
        for reply in wave["outputs"]:
            if reply["status"] not in ("matched", "changed"):
                continue
            first = reply["first_token"]
            if reply["scope"] == "text":
                if first is not None:
                    raise ValueError("Token position without IDs")
                continue
            a, b = ref["tokens"], reply["tokens"]
            if reply["scope"] != "token_ids" or any(type(n) is not int or n < 0 for n in (a, b)):
                raise ValueError("Invalid token counts")
            if first is None:
                if a != b:
                    raise ValueError("Different lengths without a split")
            elif (
                type(first) is not int
                or first < 1
                or first > min(a, b) + int(a != b)
                or reply["status"] != "changed"
            ):
                raise ValueError("Invalid first difference")
            elif first > min(a, b) and (ref if a < b else reply)["finish_reason"] != "stop":
                raise ValueError("Unobserved stop boundary")
            native = reply.get("native")
            if native:
                n = min(a, b, first or a)
                kv = native["first_kv"]
                if native["shared_steps"] != n or (
                    kv
                    and not (
                        1 <= kv["step"] <= n
                        and 1 <= kv["layer"] <= native["layers"]
                        and kv["parts"] in (["K"], ["V"], ["K", "V"])
                    )
                ):
                    raise ValueError("Invalid KV observation")


def render_saved_inspection(path):
    """Render an inspect export without contacting the server or replaying private traces."""
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if (
            report["schema"] != "kvretrace.inspect.v1"
            or type(report["include_text"]) is not bool
            or report["temperature"] != 0
            or not report["cases"]
            or type(report["plan"]["cases"]) is not int
        ):
            raise ValueError("Expected an inspect JSON export")
        report.pop("total", None)
        _check_fields(report, include_text=report["include_text"])
        for case in report["cases"]:
            _check_steps(case)
        report["total"] = _totals(report["cases"])
        return render_service_html(report)
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        raise ValueError(
            "Invalid service inspection. Use a kvretrace inspect JSON export."
        ) from None


def render_service_html(report):
    """Generate a bilingual comparison, with plaintext excerpts only when opted in."""
    t = report["total"]
    if "compared_cases" not in t or "capped_pairs" not in t:
        t = _totals(report["cases"])
    n = t["comparisons"]
    cards = [
        (
            _t("Serial outputs matched", "基线输出一致的题目"),
            f"{t['stable']} / {report['plan']['cases']}",
        ),
        (
            _t("Changed / compared prompts", "变化题目 / 可比较题目"),
            f"{t['changed_cases']} / {t['compared_cases']}",
        ),
        (_t("Changed replies", "输出不同的回复"), f"{t['changed']} / {n}"),
        (_t("Pairs with token IDs", "可对齐词元的回复"), f"{t['token_pairs']} / {n}"),
    ]
    metrics = "".join(f'<div><p>{label}</p><div class="num">{v}</div></div>' for label, v in cards)
    show_scores = report.get("requested_logprobs") and "logprob" in t
    rows = []
    for row in report["cases"]:
        for wave in row["waves"]:
            replies = wave["outputs"]
            valid = [r for r in replies if r["status"] in ("changed", "matched")]
            changed = sum(r["status"] == "changed" for r in valid)
            pos = [
                min((r[k] for r in valid if r[k]), default="—")
                for k in ("first_token", "first_char")
            ]
            if show_scores:
                measured = [r for r in valid if r.get("logprob_steps")]
                first = min(
                    (r["first_logprob"] for r in measured if r["first_logprob"]),
                    default=_t("Same", "一致") if measured else _t("Unmeasured", "未测得"),
                )
                pos.insert(
                    0,
                    f"{first}<small>{len(measured)} / {len(valid)} {_t('measured', '已测')}</small>",
                )
            rows.append(
                [
                    escape(row["id"]),
                    wave["concurrency"],
                    wave["client_peak"],
                    f'<b class="{"hot" if changed else ""}">{changed} / {len(valid)}</b>',
                    *pos,
                    len(replies) - len(valid),
                ]
            )
    matrix = (
        _table(
            [
                _t("Prompt", "题目"),
                _t("Clients", "并发数"),
                _t("Peak", "客户端峰值"),
                _t("Changed / valid", "变化 / 有效"),
                *([_t("First logprob Δ", "首次分数变化")] if show_scores else []),
                _t("First token Δ", "首个不同词元"),
                _t("First char Δ", "首个不同字符"),
                _t("Unavailable", "无效"),
            ],
            rows,
        )
        if rows
        else ""
    )
    grade = _t("No completed pairs with a target string.", "没有可与预期文本精确比对的完整回复对。")
    if t["graded"]:
        grade = f"{_t('Exact string checks', '与预期文本精确比对')} {t['graded']} · {_t('Lost match', '从匹配变为不匹配')} {t['lost']} · {_t('Gained match', '从不匹配变为匹配')} {t['gained']}"
        grade += _t(
            ". Formatting counts. Meaning is ungraded.", "。格式会影响匹配，未判断语义对错。"
        )
    if t["capped_pairs"]:
        grade += f"<br>{t['capped_pairs']} / {n} " + _t(
            "pairs hit the length limit on at least one side. Only the returned portion was compared.",
            "组对照至少一侧达到长度上限，仅比较已返回的部分。",
        )
    warnings = []
    for key, en, zh in [
        ("unstable", "Unstable controls", "基线不稳定"),
        ("errors", "Failed requests", "失败请求"),
        ("inconclusive", "Inconclusive comparisons", "无法判定"),
        ("partial_overlap", "Partial client overlap", "客户端未完全重叠的组数"),
    ]:
        if t[key]:
            warnings.append(f"{_t(en, zh)} {t[key]}")
    warning = '<p class="note">' + " · ".join(warnings) + "</p>" if warnings else ""
    if report["include_text"]:
        warning += f'<p class="note">{_t("Includes input text and visible replies. Review before sharing.", "此文件包含输入文本和可见回复，分享前请检查。")}</p>'
    model = escape(report["model"])
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · {model} · Service inspection</title><style>{_STYLE}{_EXTRA}</style></head>
<body><input type="checkbox" id="lang"><label for="lang">{_t("English", "中文")}</label><main>
<header><div class="brand">KV Retrace</div><div class="kicker">{model} · {
        escape(report["api"])
    }</div></header>
<div class="intro"><p class="kicker">{t["requests"]} {
        _t("requests", "次请求")
    } · Temperature 0 · Max tokens {report["plan"]["max_tokens"]}</p>
<h1>{_t("Did the same request give a different answer?", "并发时，同一请求的输出变了吗？")}</h1>
<p>{
        _t(
            "Two serial requests establish a control. Each reply under load is compared with the first.",
            "先用两次单请求检查稳定性，再把每条并发回复与第一次单请求对照。",
        )
    }</p></div>
<div class="stats">{metrics}</div>
<p class="desc">{grade}</p>{warning}
{_steps(report)}
{_engine_section(report)}
{_native_section(report)}
{_logprob_summary(report)}
<section><h2>{_t("First visible difference", "首次可见差异")}</h2>
<p class="desc">{
        _t(
            "Earliest observed positions start at one. Without native token IDs we compare characters only. A dash means unchanged or unavailable.",
            "位置从 1 开始，各列取组内最早的差异。没有原生词元 ID 时只比较字符。横线表示未见变化或缺少观测。",
        )
    }</p>
{matrix}</section>
<section><h2>{_t("Individual replies", "逐条查看")}</h2>
<p class="desc">{
        _t(
            "Logprob lists the first differing score for a shared token. Length indicates a capped response. Cached counts are provided by the service.",
            "对数概率列标出相同词元首次出现分数变化的位置。length 表示达到长度上限，缓存数量取自服务回传。",
        )
    }</p>
{"".join(_case(c) for c in report["cases"])}</section>
<footer>{
        _t(
            "Client overlap cannot establish the actual GPU batch, cache path, or first differing layer. A changed reply can still be correct.",
            "客户端并发无法确认 GPU 实际批量、缓存路径或首次变化的层。输出有变化也可能答对。",
        )
    }</footer>
</main></body></html>"""
