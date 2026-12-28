"""Offline inspection of paired output-head stability after KV restoration."""

import json
from base64 import b64encode
from hashlib import sha256
from html import escape

from .html import _STYLE

_PANEL_STYLE = """
.grid{grid-template-columns:1fr 1fr}
.matrix{margin-top:16px;white-space:normal}
.matrix td{width:34%;border-left:1px solid var(--line)}
.matrix b{display:block;font-size:22px;letter-spacing:-.6px}
.matrix th:first-child{min-width:0}
.diagonal{background:var(--mist);color:var(--sea)}
.stats .num{font-size:23px}
#trace{max-height:365px;overflow:auto}
#trace thead{position:sticky;top:0}
#trace .track{display:inline-block;width:clamp(60px,14vw,180px);margin-right:14px;text-align:left}
#trace .fill{background:var(--sea)}
#trace .gap{display:inline-block;min-width:74px}
#trace .active{background:#fff0e6}
#selection{margin-top:14px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
@media(max-width:510px){.matrix td,.matrix th{padding:9px 5px}.matrix b{font-size:18px}}
@media print{#trace{max-height:none;overflow:visible}}
"""

_INSPECTOR = """
<section id="inspect" hidden>
  <div class="toolbar">
    <h2>Inspect a pair</h2>
    <div class="controls">
      <label>BB vs FF<select id="group">
        <option value="">All pairs</option>
        <option value="BB">BB only</option><option value="FF">FF only</option>
        <option value="both">Both</option><option value="neither">Neither</option>
      </select></label>
      <label>Prompt · KV bits<select id="pair"></select></label>
      <label>Trace<select id="head"><option value="BB">BB · BF16</option>
      <option value="FF">FF · FP32</option></select></label>
    </div>
  </div>
  <div id="selection" role="status"></div>
  <p id="switches"></p>
  <div id="trace" class="scroll" tabindex="0" role="region" aria-label="Recorded steps">
    <table aria-label="Matched-prefix scores">
      <thead><tr><th>Step · delay</th><th>Clean margin</th><th>Pulse margin</th>
        <th>Max logit gap</th><th>Tokens</th></tr></thead>
      <tbody id="steps"></tbody>
    </table>
  </div>
  <p class="desc">Margins measure the lead over the runner-up. Bars show the maximum
    absolute logit difference across the vocabulary, scaled to this trace.
    Each trace ends at the first different token or the end of the recording.</p>
</section>
"""

_SCRIPT = """
const get = id => document.getElementById(id);
const {cases, restore_after, window: limit} = JSON.parse(get("data").textContent);
const group = get("group"), pair = get("pair"), head = get("head");
const delay = step => step == null ? "none" : "+" + (step - restore_after);
const margin = value => value === 0 ? "0 · tie" : Number(value.toPrecision(5));

function render() {
  const row = cases[pair.value], body = get("steps");
  body.replaceChildren();
  get("trace").hidden = !row;
  get("switches").textContent = "";
  if (!row) {
    get("selection").textContent = "No pairs in this group.";
    return;
  }
  const first = row.first[head.value];
  const timing = first == null ? "No split observed" :
      first - restore_after > limit ? "Beyond the window" : "Within the window";
  get("selection").textContent = "First split · " + ["BB", "BF", "FB", "FF"]
    .map(key => key + " " + delay(row.first[key])).join(" · ") + " / " +
    head.value + " · " + timing;
  get("switches").textContent = "First change when switching heads · Clean " +
    delay(row.clean_change) + " · Pulse " + delay(row.pulse_change);
  const trace = row[head.value + "_gaps"];
  const peak = trace.reduce((max, point) => Math.max(max, point[2]), 0);
  trace.forEach(([clean, pulse, gap], i) => {
    const step = restore_after + 1 + i;
    const tr = body.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = step + " · +" + (i + 1);
    tr.append(label);
    tr.insertCell().textContent = margin(clean);
    tr.insertCell().textContent = margin(pulse);
    const cell = tr.insertCell();
    const track = document.createElement("span"), bar = document.createElement("span");
    track.className = "track";
    bar.className = "fill";
    bar.style.width = (peak ? gap / peak * 100 : 0) + "%";
    track.append(bar);
    const value = document.createElement("span");
    value.className = "gap";
    value.textContent = Number(gap.toPrecision(5));
    cell.append(track, value);
    tr.insertCell().textContent = step === first ? "Split" : "Match";
    if (step === first) tr.className = "active";
  });
  get("trace").scrollTop = 0;
}

function filter() {
  pair.replaceChildren();
  if (group.value === "BB" || group.value === "FF") head.value = group.value;
  cases.forEach(({id, bits, first}, i) => {
    const key = first.BB != null ? (first.FF != null ? "both" : "BB") :
                                  (first.FF != null ? "FF" : "neither");
    if (!group.value || key === group.value) pair.add(new Option(id + " · " + bits, i));
  });
  pair.disabled = head.disabled = !pair.length;
  render();
}
group.onchange = filter;
pair.onchange = head.onchange = render;
get("inspect").hidden = false;
filter();
"""


def _overview(matched, clean_changed, prompts):
    n = matched["n"]

    def cell(key):
        count = matched[key]
        style = ' class="diagonal"' if key in ("BB", "FF") else ""
        return f"<td{style}>{key} · {count:,}<b>{count / n:.1%}</b></td>"

    def delta(key):
        change = (matched[key] - matched["BB"]) * 100 / n
        return f"{matched['BB']:,} → {matched[key]:,} <span>({change:+.2f} pp)</span>"

    return f"""
<div class="grid">
  <div class="panel">
    <h2>Pairs with a token split</h2>
    <p>Each cell uses the same {n:,} pairs. The first letter names the clean head
      and the second names the pulse head. B means BF16 and F means FP32.</p>
    <table class="matrix" aria-label="Token divergences by clean and pulse head">
      <thead><tr><th>Clean ↓</th><th>Pulse B</th><th>Pulse F</th></tr></thead>
      <tbody>
        <tr><th scope="row">Clean B</th>{cell("BB")}{cell("BF")}</tr>
        <tr><th scope="row">Clean F</th>{cell("FB")}{cell("FF")}</tr>
      </tbody>
    </table>
  </div>
  <div class="panel stats">
    <div><div class="kicker">Same policy · BB → FF</div>
      <div class="num">{delta("FF")}</div>
      <p>Switch both heads. Splits occurred in BB only for {matched["native_only"]:,} pairs,
        FF only for {matched["fp_only"]:,}, both for {matched["both"]:,}
        and neither for {matched["neither"]:,}.</p></div>
    <div><div class="kicker">Fixed clean reference · BB → BF</div>
      <div class="num">{delta("BF")}</div>
      <p>Switch only the pulse head. Switching the clean head itself changed
        the reference for {clean_changed:,} of {prompts:,} checked prompts.</p></div>
    <p>Changes in split rate are in percentage points (pp).</p>
  </div>
</div>"""


def _timing(cases, boundary, window):
    def row(key):
        split = [r for r in cases if r["first"][key] is not None]
        missed = sum(r["first"][key] > boundary + window for r in split)
        ties = [r[key + "_gaps"][-1][:2] for r in split]
        return (
            f'<tr><th scope="row">{key}</th><td>{len(split) - missed:,}</td>'
            f"<td>{missed:,}</td><td>{sum(c == 0 for c, _ in ties):,}</td>"
            f"<td>{sum(p == 0 for _, p in ties):,}</td>"
            f"<td>{sum(0 in pair for pair in ties):,}</td></tr>"
        )

    return f"""
<section>
  <h2>When did tokens first differ?</h2>
  <p class="desc">The first decision after restoration is +1. The {window:,}-token check
    misses splits strictly after +{window:,}. Tie counts cover first splits only.
    A zero margin marks equal top scores. A tie alone cannot establish the cause of a split.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Split timing and ties">
    <table aria-label="Same-policy splits">
      <thead><tr><th>Policy</th><th>Within check</th><th>Missed</th>
        <th>Clean tie</th><th>Pulse tie</th><th>Either tied</th></tr></thead>
      <tbody>{row("BB")}{row("FF")}</tbody>
    </table>
  </div>
</section>"""


def _alerts(report):
    rows = []
    for head, observations in report["observations"].items():
        for key, label in (("same_step", "At split"), ("one_step_ahead", "One step ahead")):
            counts = observations[key]
            rows.append(
                f"<tr><th scope='row'>{head} · {label}</th><td>{counts['steps']:,}</td>"
                f"<td>{counts['alerts']:,}</td><td>{counts['hits']:,} / {counts['events']:,}</td></tr>"
            )
    return f"""
<section>
  <h2>Would a small margin give advance warning?</h2>
  <p class="desc">An alert fires when the pulse winner leads the runner-up by at most
    {report["margin"]:.6g}. A hit means the tokens split at that step or, in the second
    test, exactly one step later. The latter excludes first-step splits and observations
    without a next step. This threshold is exploratory.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Margin alerts">
    <table><thead><tr><th>Test</th><th>Steps</th><th>Alerts</th><th>Hits / possible splits</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table>
  </div>
</section>"""


def render_panel_html(report: dict) -> str:
    """Render the validated matched panel without any network requests."""
    boundary, window = report["restore_after"], report["window"]
    contents = '<p class="note">No jointly eligible prompts. Split rates are unavailable.</p>'
    if report["cases"]:
        contents = _overview(report["matched"], report["clean_changed"], report["identity_checked"])
        contents += _timing(report["cases"], boundary, window)
        data = {key: report[key] for key in ("cases", "restore_after", "window")}
        raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        contents += _INSPECTOR + f'<script type="application/json" id="data">{raw}</script>'
        contents += f"<script>{_SCRIPT}</script>" + _alerts(report)
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · Paired-head stability</title><style>{_STYLE}{_PANEL_STYLE}</style></head>
<body><main>
<header>
  <div class="brand">
    <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true" fill="none" stroke-width="2.5">
      <path stroke="white" d="M6 23h7l9-12h6"/><path stroke="#9bf1d8" d="M13 23h15"/>
    </svg>KV Retrace
  </div>
  <span class="kicker">Paired-head stability</span>
</header>
<div class="intro">
  <div class="kicker">Restore after step {boundary:,} · Check window {window:,} tokens</div>
  <h1>Token stability after restoration</h1>
  <p>{report["both_eligible_prompts"]:,} of {report["n_prompts"]:,} prompts were eligible
    at both KV bit widths. Each contributes two pairs. A split means the clean and
    temporarily perturbed (pulse) runs chose different tokens. Answer accuracy is unmeasured.</p>
</div>
{contents}
<footer><span>Source · {escape(report["source"])}</span><span>KV Retrace · Offline report</span></footer>
</main></body></html>
"""
