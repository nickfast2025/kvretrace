"""Offline view of one paired logit trace, ending at the first token change."""

from math import isfinite

_STYLE = """
.kr-signal{margin:18px 0 24px;background:white;color:#122c32;padding:22px 24px 0;
  border:1px solid #d6dfdc;border-radius:14px;break-inside:avoid;min-width:0}
.kr-signal figcaption{display:flex;align-items:center;justify-content:space-between;
  flex-wrap:wrap;gap:8px 20px;font-size:16px;font-weight:650}
.kr-signal .kr-key{display:flex;gap:8px 16px;flex-wrap:wrap;font-size:13px;font-weight:450}
.kr-signal .kr-key span{display:flex;align-items:center;gap:7px}
.kr-signal .kr-key span:before{content:"";width:16px;border-top:3px solid #056d68}
.kr-signal .kr-key .kr-shaded:before{height:12px;background:#e4eceb;border:1px solid #c8d6d4}
.kr-signal .kr-key .kr-tie:before{width:7px;height:7px;border:2px solid #845a17;border-radius:50%}
.kr-signal .kr-key .kr-change:before{width:10px;height:10px;border:none;background:#b5421f;border-radius:50%}
.kr-signal .kr-frame{padding:42px 19px 38px 70px}
.kr-signal .kr-plot{display:block;overflow:visible;fill:#49616a;font:12px ui-monospace,Consolas,monospace}
.kr-signal .kr-summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(185px,100%),1fr));
  gap:16px 22px;border-top:1px solid #d6dfdc;margin:0;padding:16px 0 20px}
.kr-signal dt,.kr-signal small{color:#49616a;font-size:13px;line-height:1.45}
.kr-signal dd{margin:4px 0 0;font-weight:650;font-size:21px;line-height:1.25;letter-spacing:-.4px}
.kr-signal dd small{display:block;font-weight:400;letter-spacing:0;margin-top:3px}
.kr-signal .kr-peak{color:#056d68}
.kr-signal .kr-flip{color:#b5421f}
@media(max-width:690px){
  .kr-signal{padding:14px 14px 0}
  .kr-signal .kr-frame{padding-left:57px;padding-right:12px}
  .kr-signal .kr-plot{font-size:11px}
  .kr-signal .kr-extra{display:none}
  .kr-signal .kr-summary{grid-template-columns:1fr 1fr;gap:12px}
  .kr-signal dd{font-size:18px}
}
"""


def _fmt(x):
    return f"{x:.4g}" if x else "0"


def _plot(trace, boundary, flip):
    # Keep text and markers in physical pixels. Only scale the line and area.
    count = len(trace)
    start, stop = trace[0]["step"], trace[-1]["step"]
    top = max(r["linf"] for r in trace)
    height = 166

    def x(step):
        return 50.0 if start == stop else 100 * (step - start) / (stop - start)

    def y(value):
        return height * (1 - value / top) if top else height

    label = f"Maximum absolute logit differences for steps {start} through {stop}."
    if flip:
        label += f" First different token at step {flip['step']}."
    elements = [
        f'<svg class="kr-plot" width="100%" height="{height}" role="img" aria-label="{label}">',
        f"<title>{label}</title>",
    ]
    if boundary >= start:
        edge = x(boundary + 0.5) if boundary < stop else 100.0
        elements.append(f'<rect width="{edge:.5f}%" height="{height}" fill="#eef2f2"/>')
    for i in range(5):
        yy = height * (1 - i / 4)
        elements.append(f'<line y1="{yy}" x2="100%" y2="{yy}" stroke="#dce6e4"/>')
        if top or not i:
            value = _fmt(top * (i / 4))
            elements.append(f'<text x="-9" y="{yy + 4}" text-anchor="end">{value}</text>')

    if start <= boundary < stop:
        edge = x(boundary + 0.5)
        anchor = "start" if edge < 40 else "end" if edge > 60 else "middle"
        elements.append(
            f'<line x1="{edge:.5f}%" x2="{edge:.5f}%" y1="-8" y2="{height}" '
            'stroke="#49616a" stroke-dasharray="4 4"/>'
            f'<text x="{edge:.5f}%" y="-15" text-anchor="{anchor}" font-weight="600">'
            f"Restored after {boundary}</text>"
        )
    ticks = min(count - 1, 6)
    for i in range(ticks + 1):
        step = start + round((stop - start) * i / max(ticks, 1))
        extra = "" if i in (0, ticks // 2, ticks) else "kr-extra"
        elements.append(
            f'<text class="{extra}" x="{x(step):.5f}%" y="{height + 21}" '
            f'text-anchor="middle">{step}</text>'
        )
    if count > 1:
        coords = " ".join(f"{10 * x(r['step']):.4f},{y(r['linf']):.3f}" for r in trace)
        elements.append(
            f'<svg width="100%" height="{height}" viewBox="0 0 1000 {height}" '
            'preserveAspectRatio="none" overflow="visible">'
            f'<polygon points="0,{height} {coords} 1000,{height}" fill="#056d68" fill-opacity=".11"/>'
            f'<polyline points="{coords}" fill="none" stroke="#056d68" stroke-width="2.5" '
            'stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
        )
    for row in trace:
        step, gap = row["step"], row["linf"]
        center = f'cx="{x(step):.5f}%" cy="{y(gap):.3f}"'
        tip = f"Step {step} · gap {_fmt(gap)} · clean margin {_fmt(row['margin'])}"
        if row["flip"]:
            elements.append(
                f'<circle {center} r="11" fill="#b5421f" fill-opacity=".17"/>'
                f'<circle {center} r="6" fill="#b5421f" stroke="white" stroke-width="2">'
                f"<title>{tip} · token changed</title></circle>"
            )
        elif row["margin"] == 0:
            elements.append(
                f'<circle {center} r="4" fill="white" stroke="#845a17" stroke-width="2">'
                f"<title>{tip} · clean top two tied</title></circle>"
            )
        elif count <= 48 or step in (start, stop, boundary + 1) or gap == top > 0:
            elements.append(
                f'<circle {center} r="3.5" fill="#056d68" stroke="white" stroke-width="1.2">'
                f"<title>{tip}</title></circle>"
            )
    return "".join(elements) + "</svg>"


def _readout(title, value, detail, color=""):
    return f'<div><dt>{title}</dt><dd class="{color}">{value}<small>{detail}</small></dd></div>'


def signal_panel(case: dict) -> str:
    """Plot a single validated signal in logit units, comparing only matched prefixes."""
    trace = case.get("signal")
    if not trace:
        return ""
    boundary = case["restore_after"]
    post = [r for r in trace if r["step"] > boundary]
    flip = next((r for r in trace if r["flip"]), None)
    labels = []
    keys = "<span>Logit gap</span>"
    if trace[0]["step"] <= boundary:
        keys += '<span class="kr-shaded">During perturbation</span>'
    if any(r["margin"] == 0 and not r["flip"] for r in trace):
        keys += '<span class="kr-tie">Tie without change</span>'
    if post:
        first = post[0]
        peak = max(post, key=lambda r: r["linf"])
        labels.append(_readout("First after restore", _fmt(first["linf"]), f"Step {first['step']}"))
        labels.append(
            _readout("Peak after restore", _fmt(peak["linf"]), f"Step {peak['step']}", "kr-peak")
        )
        if len(post) > 1 and first["linf"] > 0:
            ratio = peak["linf"] / first["linf"]
            if isfinite(ratio):
                labels.append(_readout("Peak / first", f"{_fmt(ratio)}×", "After restoration"))
    else:
        labels.append(
            _readout("After restoration", "Unobserved", "Trace ends before the next step")
        )
    if flip:
        keys += '<span class="kr-change">First different token</span>'
        margin = flip["margin"]
        detail = f"Clean margin {_fmt(margin)}" if margin else "Clean top two tied"
        labels.append(_readout("First different token", f"Step {flip['step']}", detail, "kr-flip"))
    else:
        labels.append(
            _readout("First different token", "None observed", f"Through step {trace[-1]['step']}")
        )
    return f"""<style>{_STYLE}</style>
<figure class="kr-signal">
  <figcaption>Max absolute logit difference by generation step
    <span class="kr-key">{keys}</span>
  </figcaption>
  <div class="kr-frame">{_plot(trace, boundary, flip)}</div>
  <dl class="kr-summary">{"".join(labels)}</dl>
</figure>"""
