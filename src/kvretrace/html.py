"""Self-contained report for inspecting delayed token divergence in a browser."""

from base64 import b64encode
from bisect import bisect_right
from hashlib import sha256
from html import escape

from .signal_view import signal_panel

_STYLE = """
:root{--ink:#122c32;--slate:#49616a;--line:#d6dfdc;--sea:#056d68;--hot:#b5421f;
      --mist:#e9f3ef;--paper:#fafbf8;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif;
     font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1120px,92%);margin:auto}
header,footer,.toolbar,.brand,.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.toolbar{justify-content:space-between}
header{padding:23px 0;border-bottom:2px solid var(--ink)}
.brand{font-weight:750;font-size:21px;letter-spacing:-.6px}
.brand svg{background:var(--sea);border-radius:8px}
.kicker,thead,.tag{font:600 12px/1.45 var(--mono);letter-spacing:1px;text-transform:uppercase}
.kicker{color:var(--sea)}
h1,h2,p{margin:0}
h1{font-size:clamp(30px,4vw,50px);letter-spacing:-.045em;line-height:1.1;margin:10px 0 12px}
h2{font-size:21px;letter-spacing:-.5px;line-height:1.2}
p,footer,small{color:var(--slate)}
small,footer{font-size:13px}
.intro{margin:32px 0 24px}
.hot{color:var(--hot)}
.note{margin:16px 0;padding:12px 16px;background:#fff0e6;border-left:3px solid var(--hot)}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:22px}
.panel{border:1px solid var(--line);border-radius:14px;background:white;padding:24px;min-width:0}
.panel p{font-size:14px;margin-top:8px}
.chart{display:flex;flex-direction:column;justify-content:space-between}
.plot{margin:16px -8px 0}
.bar{display:grid;grid-template-columns:58px 1fr 52px;align-items:center;gap:14px;
     padding:5px 8px;font:14px/1.4 var(--mono);text-align:right}
.bar:first-child{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:var(--slate)}
.bar span:nth-child(2){text-align:left}
.track{height:10px;background:#eef2ef;border-radius:2px}
.fill{display:block;height:100%;background:var(--sea);border-radius:2px}
.active{background:#fff0e6;color:var(--hot);font-weight:bold;border-radius:4px}
.active .fill{background:var(--hot)}
.stats{display:grid;gap:16px;background:var(--ink);border-color:var(--ink);align-content:space-between}
.stats p{margin-top:4px;color:#d5e3e5}
.stats .kicker{color:#89ddd1}
.num{color:white;font-size:26px;line-height:1.25;letter-spacing:-.7px;font-weight:600;margin-top:4px}
.num span{color:#93afaf}
section{margin-top:34px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:white;margin-top:14px}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
thead{color:var(--slate);background:#f0f4f1;letter-spacing:.4px}
th,td{padding:12px 14px}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:120px}
tbody tr{border-top:1px solid var(--line)}
tbody tr:hover{background:#f6faf7}
tbody th{font-weight:600}
tfoot{font-weight:650;border-top:2px solid var(--line);background:var(--mist)}
.desc{margin-top:10px;font-size:14px;max-width:92ch}
.controls{gap:10px;color:var(--slate);font-size:13px}
select{border:1px solid #aebfbc;border-radius:6px;padding:7px;background:white;
       color:var(--ink);margin-left:4px;max-width:min(68vw,220px);font:inherit}
.tag{font-size:11px;letter-spacing:.3px;color:var(--slate);border-radius:4px;background:#f1f4f3;
     display:inline-block;padding:3px 7px}
.loss{color:var(--hot);background:#fff0e6}
.gain{color:var(--sea);background:var(--mist)}
.caseid{font:14px var(--mono);max-width:260px;white-space:normal}
[hidden]{display:none!important}
footer{padding:16px 0 24px;border-top:1px solid var(--line);margin-top:30px}
@media(max-width:780px){.grid{grid-template-columns:1fr;gap:14px}.panel{padding:18px}
  .intro{margin-top:20px}.bar{gap:10px;grid-template-columns:52px 1fr 50px}
  .controls{width:100%}.num{font-size:22px}th,td{padding:10px}}
@media print{main{width:100%}.grid{grid-template-columns:1fr 1fr}.controls{display:none}
  .scroll{overflow:visible}.stats{background:white}.stats p,.stats .num,.stats .kicker{color:var(--ink)}
  .track,.fill{print-color-adjust:exact}th,td{font-size:10px;padding:5px}tr{break-inside:avoid}}
"""

# Avoid inserting trace data into JavaScript. Only read pre-rendered row attributes.
_FILTERS = """
const tools = document.getElementById("filters");
if (tools) {
  const model = document.getElementById("model");
  const kind = document.getElementById("kind");
  const rows = document.querySelectorAll("#cases tr");
  const visible = document.getElementById("visible");
  function show() {
    let n = 0;
    for (const row of rows) {
      const r = row.dataset;
      row.hidden = (model.value && model.value !== r.group) ||
                   (kind.value && !r.flags.split(" ").includes(kind.value));
      if (!row.hidden) n++;
    }
    visible.textContent = n + " of " + rows.length + " shown";
  }
  tools.hidden = false;
  tools.addEventListener("change", show);
  show();
}
"""


def _plot(delays, window):
    if not delays:
        return "<p>No delayed token differences to plot.</p>"
    steps = sorted(
        {0, window, delays[-1]} | {n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n < delays[-1]}
    )
    rows = [
        '<div class="bar"><span>Tokens</span><span>Share of divergences</span>'
        "<span>Missed</span></div>"
    ]
    for step in steps:
        missed = len(delays) - bisect_right(delays, step)
        pct = 100 * missed / len(delays)
        active = " active" if step == window else ""
        rows.append(
            f'<div class="bar{active}" title="Check {step} tokens · {pct:.1f}% missed">'
            f'<span>{step:,}</span><span class="track"><span class="fill" '
            f'style="width:{pct:.6f}%"></span></span><span>{missed:,}</span></div>'
        )
    return '<div class="plot">' + "".join(rows) + "</div>"


def _metrics(counts):
    n = counts["scored"]
    score = (
        f"{counts['lost']:,} lost <span> / </span> {counts['gained']:,} gained" if n else "Unscored"
    )
    tested = counts["back_tested"]
    recovered = f"{counts['back_restored']:,} <span>/ {tested:,}</span>" if tested else "Not tested"
    scoring = (
        f"Both answers were graded in {n:,} eligible {'pair' if n == 1 else 'pairs'}."
        if n
        else "No eligible pairs had both answers graded."
    )
    return f"""
    <div class="panel stats">
      <div><div class="kicker">Token divergence</div>
        <div class="num">{counts["diverged"]:,} <span>/ {counts["eligible"]:,}</span></div>
        <p>Eligible pairs whose generated tokens later differed.</p></div>
      <div><div class="kicker">Score changes</div><div class="num">{score}</div>
        <p>{scoring} A different token alone does not count as a lost answer.</p></div>
      <div><div class="kicker">Baseline sequence restored</div><div class="num">{recovered}</div>
        <p>Tested divergences where replacing new KV writes with clean copies
        reproduced the original tokens. This does not establish correctness.</p></div>
    </div>"""


def _breakdown(name, counts):
    scores = (
        f"<td>{counts['lost']:,}</td><td>{counts['gained']:,}</td>"
        if counts["scored"]
        else "<td>—</td><td>—</td>"
    )
    tested = counts["back_tested"]
    restored = f"{counts['back_restored']:,} / {tested:,}" if tested else "—"
    return (
        f'<tr><th scope="row">{escape(name)}</th><td>{counts["n"]:,}</td>'
        f"<td>{counts['unstable']:,}</td><td>{counts['eligible']:,}</td>"
        f"<td>{counts['diverged']:,}</td><td>{counts['missed']:,}</td>"
        f"<td>{counts['scored']:,}</td>{scores}<td>{restored}</td></tr>"
    )


def _cases(rows, window):
    if not rows:
        return ""
    models = list(dict.fromkeys(row["model"] for row in rows))
    options = "".join(f'<option value="{i}">{escape(m)}</option>' for i, m in enumerate(models))
    group = {m: i for i, m in enumerate(models)}
    items = []
    status = {True: "Yes", False: "No", None: "—"}
    tags = {
        "loss": ("loss", "Right → wrong"),
        "gain": ("gain", "Wrong → right"),
        "kept": ("", "Both right"),
        "miss": ("", "Both wrong"),
        "unscored": ("", "Unscored"),
    }
    for row in sorted(rows, key=lambda r: r["delay"], reverse=True):
        delay = row["delay"]
        missed = delay > window
        color, label = tags[row["outcome"]]
        flags = ("late " if missed else "") + ("flip" if color else "")
        result = '<strong class="hot">Missed</strong>' if missed else "Detected"
        items.append(
            f'<tr data-group="{group[row["model"]]}" data-flags="{flags}">'
            f'<th scope="row">{escape(row["model"])}</th>'
            f'<td class="caseid">{escape(str(row["id"]))}</td>'
            f"<td>+{delay:,}</td><td>{result}</td>"
            f'<td>{status[row["tied"]]}</td><td><span class="tag {color}">{label}</span></td>'
            f"<td>{status[row['back']]}</td></tr>"
        )
    return f"""
    <section>
      <div class="toolbar">
        <h2>Divergent cases</h2>
        <div class="controls" id="filters" hidden>
          <label>Model<select id="model"><option value="">All models</option>{options}</select></label>
          <label>Show<select id="kind"><option value="">All divergences</option>
            <option value="late">Missed in window</option>
            <option value="flip">Score changed</option></select></label>
          <span id="visible" role="status"></span>
        </div>
      </div>
      <p class="desc">Delay counts from the first token after restoration (+1).
        A tie flags equal top scores at the first difference. A dash means no measurement.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="Divergent cases">
        <table aria-label="Cases ordered by decreasing delay">
          <thead><tr><th>Model</th><th>Case</th><th>Delay</th><th>Window</th>
          <th>Tie</th><th>Answer</th><th>Restored</th></tr></thead>
          <tbody id="cases">{"".join(items)}</tbody>
        </table>
      </div>
    </section>"""


def _single(report, case):
    boundary = case["restore_after"]
    delay = case["delay"]
    gap = case.get("new_kv_linf")
    old = case.get("old_kv_linf")
    name = escape(case["model"])
    source = escape(report["source"])
    same = f"{old:.5g}" if old is not None else "Unknown"
    residual = f"{gap:.5g}" if gap is not None else "Unknown"
    restore = {True: "Matched", False: "Diverged", None: "Not tested"}[case["back"]]
    first = case["signal"][0]["step"]
    last = case["signal"][-1]["step"]
    window = report["window"]
    if delay:
        noun = "token" if delay == 1 else "tokens"
        headline = f'Output changed <span class="hot">{delay} {noun}</span> after restoration'
        intro = f"Both streams matched through token {boundary + delay - 1}. "
        intro += f"A check of the next {window} tokens after restoration would "
        intro += "miss the difference." if delay > window else "catch the difference."
    else:
        headline = "No token change after restoration"
        intro = f"The paired sequences matched through the end of this recording. Measurements end at step {last}."
    details = {
        True: "The reference sequence returned when the new writes were also replaced.",
        False: "Replacing the new writes did not recover the reference sequence.",
        None: "No comparison with clean replacement writes on a divergent pair.",
    }[case["back"]]
    outcome = {
        "loss": "Right → wrong",
        "gain": "Wrong → right",
        "kept": "Both right",
        "miss": "Both wrong",
        "unscored": "Answer correctness was not scored.",
    }[case["outcome"]]
    sustained = (
        f"With no restoration, the first change was at step {case['full_first']}."
        if case.get("full_first")
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · {name} · Trace</title><style>{_STYLE}
.states{{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:#365053;
border-radius:14px;overflow:hidden;color:white;margin:18px 0 24px}}
.states div{{padding:18px 22px;background:#102f34}}
.states .kicker{{color:#8be3ce;display:block}}.states b{{display:block;font-size:26px;margin:5px 0}}
.states p{{color:#e2edeb;font-size:14px}}.intro p{{max-width:91ch}}
.explain{{line-height:1.6;margin:0 0 22px;max-width:100ch}}.intro{{margin-bottom:18px}}
@media(max-width:700px){{.states{{grid-template-columns:1fr}}.states div{{padding:12px 16px}}}}
</style></head>
<body><main><header><div class="brand"><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true"
 fill="none" stroke-width="2.5"><path stroke="white" d="M6 23h7l9-12h6"/><path stroke="#9bf1d8" d="M13 23h15"/></svg>
KV Retrace</div><span class="kicker">KV error propagation · single trace</span></header>
<div class="intro"><div class="kicker">{name} · {escape(case["id"])} · Restore after step {boundary}</div>
<h1>{headline}</h1><p>{intro} {outcome}</p></div>
{signal_panel(case)}
<div class="states">
<div><span class="kicker">01 · Old KV after restore</span><b>{same}</b><p>Max absolute difference from the reference in restored slots.</p></div>
<div><span class="kicker">02 · New KV writes</span><b>{residual}</b><p>Max absolute difference in slots written during the intervention.</p></div>
<div><span class="kicker">03 · Replace new writes</span><b>{restore}</b><p>{details}</p></div></div>
<p class="explain">The curve compares next-token scores on identical input prefixes from step {first}.
It stops at the first different token or the observation limit. KV and logit differences use different units.
{sustained} Clean replacement uses a reference run.</p>
<footer><span>Source · {source}</span><span>KV Retrace · Offline report</span></footer></main></body></html>"""


def render_html(report: dict) -> str:
    """Return an offline HTML summary of a validated report, without raw token IDs."""
    if len(report["cases"]) == 1:
        case = report["cases"][0]
        if (
            case["eligible"]
            and case["control_ok"]
            and case.get("signal")
            and case.get("first_gap") is not None
        ):
            return _single(report, case)
    total = report["total"]
    window = report["window"]
    n, missed = total["diverged"], total["missed"]
    rows = [
        r for r in report["cases"] if r["eligible"] and r["control_ok"] and r["delay"] is not None
    ]
    delays = sorted(r["delay"] for r in rows)
    if n:
        noun = "divergence" if n == 1 else "divergences"
        headline = f'<span class="hot">{missed:,} of {n:,}</span> {noun} missed'
        intro = (
            f"Comparing the first {window:,} tokens after restoration would miss "
            f"{100 * missed / n:.1f}% of the observed token divergences."
        )
    elif total["eligible"]:
        headline = "No divergence observed"
        intro = "All eligible pairs matched through the end of their recorded sequences."
    else:
        headline = "No eligible pairs"
        intro = "The supplied traces cannot establish whether the recovered sequences match."
    warning = ""
    if total["unstable"]:
        warning = (
            f'<p class="note">Excluded {total["unstable"]:,} '
            f"{'pair' if total['unstable'] == 1 else 'pairs'} with unstable "
            "baseline controls. Check reproducibility before attributing changes.</p>"
        )
    models = "".join(_breakdown(name, c) for name, c in report["models"].items())
    exclusions = ""
    if total.get("ended") or total.get("early"):
        exclusions = (
            f" Of the stable pairs, {total.get('ended', 0):,} ended by the restoration step "
            f"and {total.get('early', 0):,} continued with a difference already present."
        )
    script_hash = b64encode(sha256(_FILTERS.encode("utf-8")).digest()).decode("ascii")
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{script_hash}'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · Recovery report</title><style>{_STYLE}</style></head>
<body><main>
<header>
  <div class="brand">
    <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true" fill="none" stroke-width="2.5">
      <path stroke="white" d="M6 23h7l9-12h6"/><path stroke="#9bf1d8" d="M13 23h15"/>
    </svg>KV Retrace
  </div>
  <span class="kicker">KV cache recovery report</span>
</header>
<div class="intro">
  <div class="kicker">Check window · {window:,} tokens</div>
  <h1>{headline}</h1><p>{intro}</p>{warning}
</div>
<div class="grid">
  <div class="panel chart">
    <div><h2>What a shorter check misses</h2>
    <p>Each bar counts pairs whose first difference appeared strictly after the check ended.</p></div>
    {_plot(delays, window)}
  </div>
  {_metrics(total)}
</div>
<section>
  <h2>Model breakdown</h2>
  <p class="desc">Eligible pairs have stable controls, identical tokens through restoration,
    and continued generation on both sides.{exclusions} Models may share prompts. Counts refer to pairs.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Model breakdown">
    <table aria-label="Counts by model">
    <thead><tr><th>Model</th><th>Pairs</th><th>Unstable</th><th>Eligible</th><th>Diverged</th>
      <th>Missed</th><th>Scored</th><th>Lost</th><th>Gained</th><th>Restored</th></tr></thead>
    <tbody>{models}</tbody><tfoot>{_breakdown("All pairs", total)}</tfoot>
    </table>
  </div>
</section>
{_cases(rows, window)}
<footer><span>Source · {escape(str(report["source"]))}</span><span>KV Retrace · Offline report</span></footer>
</main><script>{_FILTERS}</script></body></html>
"""
