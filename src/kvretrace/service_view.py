"""Standalone HTTP inspection report. No scripts or third-party resources."""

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
    if state == "matched" and r.get("native"):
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
                f'<code class="{css}">{label}<small>#{item["step"]} · {item["id"]}</small></code>'
            )
        blocks.append(
            f'<div><small>{title}</small><div class="pieces">{"".join(tiles)}</div></div>'
        )
    return f'<div class="grid">{"".join(blocks)}</div>'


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
                r.get("first_logprob") or "—",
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


def _path_cell(schedule):
    if not schedule:
        return _t("Unmeasured", "未记录")
    labels = {
        "aligned": _t("Aligned", "逐步对齐"),
        "batch_changed": _t("Batch differs", "批量不同"),
        "row_only": _t("Row only", "仅行号不同"),
    }
    state = schedule["status"]
    css = "gain" if state == "aligned" else "loss"
    cell = f'<span class="tag {css}">{labels[state]}</span>'
    for key, label, field in (
        ("first_batch", _t("Batch", "批量"), "batches"),
        ("first_row", _t("Row", "行号"), "rows"),
    ):
        event = schedule[key]
        if event:
            a, b = event[field]
            step = event["step"]
            cell += f"<small>{label} · {_t(f'step {step}', f'第 {step} 步')} · {a} → {b}</small>"
    segments = []
    for event in schedule["segments"]:
        a, b = event["batches"]
        x, y = event["rows"]
        segments.append(f"<code>{event['step']} · {a}[{x}] → {b}[{y}]</code>")
    label = _t("Step · batch[row]", "起始步 · 批量[行号]")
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
        width = first["batches"][0] != first["batches"][1]
        path += " · " + (_t("batch", "批量") if width else _t("row", "行号"))
        path += " " + " → ".join(map(str, first["batches" if width else "rows"]))
    kv = native["first_kv"]
    found = _t("None observed", "未见差异")
    if kv:
        step, layer = kv["step"], kv["layer"]
        found = _t(f"Step {step}, layer {layer}", f"第 {step} 步 · 第 {layer} 层")
        found += " · " + "".join(kv["parts"])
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


def _native_section(report):
    """Show the actual path of each reply without conflating client and worker rows."""
    if not report.get("xinference_trace"):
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
                    found = f"{kv['step']} / {kv['layer']} · {' + '.join(kv['parts'])}"
                    found += (
                        f"<small>{_t('Rows', '批量')} {' → '.join(map(str, kv['batches']))}</small>"
                    )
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
                    selected = _t("Rows", "批量") + " " + " → ".join(map(str, split["batches"]))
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
    return f"""<section><h2>{
        _t("Did the worker use the same batches and rows?", "实际批量和行号一致吗？")
    }</h2>
<div class="examples">{examples}</div>
{_schedule_summary(report)}
<p class="desc">{
        _t(
            "Counts cover valid concurrent replies. Examples favor a token split, then KV drift. Expand a path for step, batch width and zero-based row, from reference to test. Steps and layers start at one. Widths include padding. Checks end at the first changed token or the last paired step.",
            "统计只含有效并发回复。每组优先展示有词元分歧、其次有 KV 差异的样例。展开轨迹看各段起始步、批量和物理行号，左侧为基线。步和层从 1 开始，行号从 0 开始。批量可能含补算行。检查截至首个不同词元的预测步或最后一个成对步骤。",
        )
    }</p><details><summary>{_t("Show all worker paths", "查看全部逐步轨迹")}</summary>{
        matrix
    }</details><p class="desc">{
        _t(
            "KV checks cover the latest input position at each layer. Alignment does not verify other requests, kernels or causality. A normal stop boundary has no paired prediction. Partial bytes use tokenizer pieces.",
            "只核对每层最新输入位置的 KV 指纹。对齐无法确认同批其他请求、内核或因果关系。停止边界没有成对预测。下方词元片段用 ␣ 表示空格，遇到不完整字节时显示原始分词片段。",
        )
    }</p></section>"""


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
{_native_section(report)}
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
