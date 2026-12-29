"""Offline, bilingual comparison of batch widths on a shared input trajectory."""

import json
from base64 import b64encode
from hashlib import sha256
from html import escape

from .html import _STYLE

_CSS = """
header{padding:16px 0}
.brand i{font:700 16px var(--mono);padding:6px 8px;color:white;background:var(--sea);border-radius:7px}
button,summary,select{cursor:pointer}
button{background:white;color:var(--sea);padding:6px 10px;font:600 14px system-ui;
       border:1px solid var(--line);border-radius:7px}
button:hover,button[aria-pressed=true]{background:var(--sea);color:white;border-color:var(--sea)}
select{font-size:14px}
#controls{margin:20px 0 16px}
#question{font-size:18px;font-weight:650;color:var(--ink)}
h1{font-size:clamp(24px,3.7vw,42px);line-height:1.25}
h1{display:flex;gap:0 .23em;flex-wrap:wrap}h1 span{min-width:0}
#widths{display:flex;flex-wrap:wrap;gap:5px;margin-top:16px}
#widths button{min-width:40px}
#widths small{align-self:center;margin-right:8px}
#metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:#375157;
         border-radius:13px;overflow:hidden;margin-top:18px}
.metric{background:var(--ink);padding:17px 20px;min-width:0}
.metric .kicker{color:#93e3d7}
.metric p{color:#dee9eb;margin-top:4px;font-size:14px}
.num{font:600 clamp(17px,2vw,23px)/1.4 var(--mono);margin-top:6px}
.hint{margin-top:10px;font-size:14px}
section{margin-top:24px}
.grid{gap:18px;grid-template-columns:1.15fr 1fr}
.panel{padding:20px}
.panel .scroll{margin-top:12px;max-height:336px}
table{font-size:14px}
tbody td,tbody th{white-space:normal}
th,td{padding:9px}
th:first-child,td:first-child{min-width:70px}
thead{position:sticky;top:0}
code,pre{font-family:var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.score{color:var(--sea);background:var(--mist);font-weight:700}
tr.focus{background:#fff4ea}
summary{font-weight:600;color:var(--sea);margin-top:12px}
pre{padding:14px;background:var(--mist);font-size:14px;border-radius:8px}
#hits{columns:3;column-gap:32px;font:13px/1.75 var(--mono);margin-top:12px}
#hits div{display:flex;justify-content:space-between;gap:12px;break-inside:avoid;
          border-bottom:1px solid var(--line)}
#coverage{max-width:100ch}
@media(max-width:900px){.grid{grid-template-columns:1fr}#hits{columns:2}.metric{padding:15px}}
@media(max-width:690px){#metrics{grid-template-columns:1fr}.metric{padding:12px 16px}
 .metric p{margin-top:2px}.panel{padding:14px}#hits{columns:1}.brand{font-size:18px}
 #controls{gap:6px}.num{margin-top:2px}.panel .scroll{max-height:300px}
 #widths button{min-width:34px}table{font-size:13px}td,th{padding:7px}}
@media print{#widths,#lang,select{display:none}.metric{background:white}
 #metrics .metric *{color:var(--ink)}.panel .scroll{max-height:none}}
"""

_SCRIPT = r"""
(() => {
"use strict";
const by = id => document.getElementById(id);
const data = JSON.parse(by("data").textContent), recorded = data.source === "recorded";
const ref = data.reference_width;
let zh = navigator.language.startsWith("zh"), ci=0, ri=0, si=0;
const t = (en,cn) => zh ? cn : en;
function node(tag, text, css) {
  const n=document.createElement(tag);
  if (text != null) n.textContent=text;
  if (css) n.className=css;
  return n;
}
function button(label, action, active) {
  const b=node("button",label);
  b.type="button"; b.onclick=action;
  b.setAttribute("aria-pressed",String(active));
  return b;
}
function table(id, headers, rows, selected=-1) {
  const table=node("table"), head=table.createTHead().insertRow(), body=table.createTBody();
  headers.forEach(h => head.append(node("th",h)));
  rows.forEach((cells,i) => {
    const tr=body.insertRow();
    if (i===selected) tr.className="focus";
    for (const v of cells) {
      const td=tr.insertCell();
      if (v instanceof Node) td.append(v); else td.textContent=v;
    }
  });
  by(id).replaceChildren(table);
}
const step = i => zh ? "第 "+i+" 步" : "Step "+i;
const width = n => n + t(n===1?" row":" rows"," 行");
const same = () => t("No difference seen","未见差异");
const pretty = x => JSON.stringify(x).slice(1,-1).replace(/^ +/,s=>"␠".repeat(s.length));
function location(hit) {
  return hit ? step(hit.step)+" · "+hit.point : same();
}
function metric(label, value, detail) {
  const box=node("div",null,"metric");
  box.append(node("div",label,"kicker"),node("div",value,"num"),node("p",detail));
  return box;
}
function pointDetail(hit) {
  if (!hit) return t("Within the measured steps","在这次观测范围内");
  const labels = {input_norm:"输入归一化输出",q_proj:"查询投影",k_proj:"键投影",v_proj:"值投影",
    final_norm:"最终归一化输出",block:"整层输出",K:"新增键",V:"新增值",attention_before_o:"注意力输出投影前"};
  const name=labels[hit.point.split(".").at(-1)];
  const layer=hit.layer===null ? "" : (zh?"第 "+hit.layer+" 层":"Layer "+hit.layer);
  return [layer,zh&&name,hit.elements+t(" differing elements"," 个分量不同")].filter(Boolean).join(" · ");
}
function pickWidth(index) {
  ri=index;
  const run=data.cases[ci].runs[ri], s=run.summary;
  si=Math.min(s.first_forward?.step ?? Infinity,s.first_kv?.step ?? Infinity,
              s.first_score ?? Infinity,s.first_choice ?? Infinity,run.steps.length)-1;
  draw();
}
function draw() {
  const c=data.cases[ci], run=c.runs[ri], s=run.summary, last=run.steps.at(-1);
  const changed=s.first_choice!==null;
  const label=(row,id) => {
    const token=row.scores.find(x=>x.id===id).label;
    return recorded ? c.options[token]+" ("+token+")" : "“"+pretty(token)+"” #"+id;
  };
  document.documentElement.lang=zh?"zh-CN":"en";
  by("lang").textContent=t("中文","English");
  by("mode").textContent=data.model+"  /  "+t("Batch comparison","批量对比")+"  /  "+
    (recorded?t("Recorded","实测回放"):t("Local probe","本地实测"));
  by("caseLabel").textContent=t("Example","样例");
  by("case").value=ci;
  by("case").parentElement.hidden=data.cases.length<2;
  by("promptLabel").textContent=t("Full prompt","查看完整输入");
  by("prompt").textContent=c.prompt;
  by("question").textContent=recorded?c.prompt.split("\n\n").at(-1).split("\n")[0]:
    t("Next token at ","下一词元 · ")+step(last.index);
  const choice=t(" chose "," 选 ");
  by("title").replaceChildren(
    node("span",width(ref)+choice+label(last,last.reference)),
    node("span","→ "+width(run.width)+choice+label(last,last.observed),changed?"hot":""));
  by("verdict").textContent=recorded ?
    t("Correct answer ","标准答案 ")+label(last,c.gold)+"   ·   "+
    (s.reference_correct?t("Correct","答对"):t("Incorrect","答错"))+
    " → "+(s.observed_correct?t("correct","答对"):t("incorrect","答错")) :
    t("Ungraded · Shared inputs through ","未判对错 · 两组输入对齐至 ")+step(last.index)+
    " · "+({choice_changed:t("first different choice","首次改选"),eos:t("end token","结束词元"),
            limit:t("step limit","步数上限")}[run.stop]);
  by("widths").replaceChildren(node("small",t("Test batch size","对比批量")));
  c.runs.forEach((r,i)=>by("widths").append(button(r.width,()=>{
    pickWidth(i); by("widths").children[i+1].focus({preventScroll:true});
  },i===ri)));
  by("metrics").replaceChildren(
    metric(t("First forward difference","首次前向差异"),location(s.first_forward),pointDetail(s.first_forward)),
    metric(t("First new KV difference","首次新增 KV 差异"),location(s.first_kv),pointDetail(s.first_kv)),
    metric(t("First choice change","首次改选"),changed?step(s.first_choice):same(),
      s.first_score?t("First changed scores · ","首次观测到分数变化 · ")+step(s.first_score):
      t("Measured scores match","已测分数一致")));
  by("boundary").textContent=recorded ?
    t("Forced inputs. Only step 3 scores the four choices. Fine-grained taps cover layers 1–3. All 36 layers include block outputs and new K/V.",
      "固定输入三步，仅第 3 步对四个选项打分。前 3 层细查模块，全部 36 层检查整层输出和新增 K/V。"):
    t("Shared prefix and input tokens. Every step scores the full vocabulary. Both paths stop at the first different choice, EOS or the step limit.",
      "共享前缀，逐步输入相同词元。每步对全词表打分，首次改选、共同结束或达到步数上限时停止。");
  by("timelineTitle").textContent=t("Follow the shared inputs","逐步对照");
  by("timelineHint").textContent=t("Select a step to inspect its scores and changed elements.","选择步骤查看分数和差异分量。");
  const traceRows=run.steps.map((r,i)=>[
    button(r.index,()=>{si=i; drawStep();},false),
    node("code",pretty(r.input)),node("code",r.first||"—"),node("code",r.first_kv||"—"),
    r.reference===null?t("Unscored","未评分"):r.reference===r.observed?t("Same","一致"):node("b",t("Changed","改选"),"hot")
  ]);
  table("timeline",[t("Step","步骤"),t("Input","输入"),t("Forward","前向"),"KV",t("Choice","选词")],traceRows);
  by("allTitle").textContent=t("Compare batch sizes","不同批量下的首次差异");
  by("allHint").textContent=t("The first measured difference helps narrow the search. Its cause requires a separate test. A dash means no difference observed.",
    "首次可见差异用于缩小排查范围，原因还需单独验证。横线表示在已测范围内未见差异。");
  const widths=c.runs.map((r,i)=>{
    const a=r.summary, end=r.steps.at(-1);
    return [button(width(r.width),()=>{pickWidth(i);by("controls").scrollIntoView();},i===ri),
      location(a.first_forward),location(a.first_kv),a.first_score||"—",a.first_choice||"—",
      node("span",label(end,end.observed),a.first_choice?"hot":"")];
  });
  table("all",[t("Batch","批量"),t("Forward","前向"),"KV",t("Scores · step","分数变化步骤"),
    t("Choice · step","改选步骤"),recorded?t("Answer","答案"):t("Last choice","末步选词")],widths,ri);
  by("coverage").textContent=recorded?
    t("Selected panel of 10 prior disagreements and 4 controls. Frequencies do not estimate population error rates. The same prefilled row was copied to each width. Row zero was compared against the 16-copy reference.",
      "原始面板定向挑选 10 道既往改选题和 4 道对照题，不能估计总体错误率。将同一行预填缓存复制到各批量，对比各组第 0 行与 16 行副本的第 0 行。"):
    t("The local probe copies one intact prefix to both widths and follows row zero. Differences in a next token alone do not establish an answer error.",
      "本地探针将同一个完整前缀复制到两个批量，比较各组第 0 行。单个词元改变并不能证明答案错误。");
  drawStep();
}

function drawStep() {
  const c=data.cases[ci], run=c.runs[ri], r=run.steps[si];
  const timeline=by("timeline");
  timeline.querySelectorAll("tbody tr").forEach((tr,i)=>{
    tr.classList.toggle("focus",i===si);
    tr.querySelector("button").setAttribute("aria-pressed",String(i===si));
    if (i===si) {
      const offset=tr.getBoundingClientRect().top-timeline.getBoundingClientRect().top;
      if (offset<timeline.querySelector("thead").offsetHeight || offset+tr.offsetHeight>timeline.clientHeight)
        timeline.scrollTop+=offset-(timeline.clientHeight-tr.offsetHeight)/2;
    }
  });
  const end=run.steps.length;
  by("end").hidden=si===end-1;
  by("end").textContent=(run.summary.first_choice?t("See choice change · ","查看改选 · "):
    t("See final scores · ","查看末步分数 · "))+step(end);
  by("end").onclick=()=>{si=end-1; drawStep(); timeline.querySelector("tr.focus button").focus({preventScroll:true});};
  by("scoreTitle").textContent=step(r.index)+" · "+t("Candidate scores","候选分数");
  by("scoreTable").hidden=!r.scores.length;
  const info=by("scoreHint");
  if (!r.scores.length) {
    info.textContent=t("No decision recorded for this input.","这一步只输入固定词元，没有记录选词分数。");
    by("scoreTable").replaceChildren();
  } else {
    const tied=key=>{
      const best=Math.max(...r.scores.map(x=>x[key]));
      return r.scores.filter(x=>x[key]===best).length>1;
    };
    const tiedWidths=[tied("ref")?width(ref):"",tied("test")?width(run.width):""].filter(Boolean);
    info.textContent=(recorded?t("Four choices","四个选项"):t("Top two per side, combined","两组各取前两名，合并展示"))+
      " · "+r.logit_elements+t(" changed scores"," 个分数发生变化")+
      (tiedWidths.length?" · "+tiedWidths.join(" / ")+t(" tied at the top. Lowest token ID wins."," 最高分并列，取词元 ID 较小者。"):"");
    const scores=[...r.scores].sort((a,b)=> b.ref-a.ref || a.id-b.id);
    table("scoreTable",[t("Candidate","候选"),"ID",width(ref),width(run.width)],
      scores.map(x=>[node("code",recorded?x.label+" · "+c.options[x.label]:pretty(x.label)),x.id,
        node("b",x.ref+(r.reference===x.id?" ✓":""),r.reference===x.id?"score":""),
        node("b",x.test+(r.observed===x.id?" ✓":""),r.observed===x.id?"score":"")]));
  }
  const entries=Object.entries(r.different_elements);
  by("hitTitle").textContent=step(r.index)+" · "+entries.length+t(" changed taps"," 个观测点有差异")+
    " · "+r.kv_elements+t(" changed KV elements"," 个新增 KV 分量不同");
  by("hitHint").textContent=t("Counts are differing BF16 bit patterns per tap. KV writes are listed separately after forward taps in layer order, K before V.",
    "数字表示各观测点 BF16 位模式不同的分量数。前向观测点按执行顺序排列，新增 KV 另按层号排列，同层先 K 后 V。");
  by("hits").replaceChildren(...entries.map(([key,count])=>{
    const row=node("div");
    row.append(node("span",key),node("b",count));
    return row;
  }));
}
data.cases.forEach((c,i)=>by("case").add(new Option(c.id,i)));
by("lang").onclick=()=>{zh=!zh; draw();};
by("case").onchange=()=>{ci=Number(by("case").value);pickWidth(ri);};
pickWidth(0);
})();
"""


def render_batch_html(report: dict) -> str:
    """Create a standalone file with escaped JSON and a hash-pinned interaction script."""
    data = json.dumps(report, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    case = report["cases"][0]
    run = case["runs"][0]
    hit = run["summary"]["first_forward"]
    fallback = f"Step {hit['step']} · {hit['point']}" if hit else "No forward difference observed"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · Batch comparison · {escape(report["model"])}</title>
<style>{_STYLE}{_CSS}</style></head>
<body><main>
<header><div class="brand"><i>KV</i> KV Retrace</div>
<div class="controls"><span class="kicker" id="mode"></span><button id="lang">中文</button></div>
</header>
<noscript><p>{escape(case["id"])} · {report["reference_width"]} → {run["width"]} rows ·
{escape(fallback)}. Enable JavaScript for the interactive trace.</p></noscript>
<div class="toolbar" id="controls">
  <p id="question"></p><label><span id="caseLabel"></span><select id="case"></select></label>
</div>
<div aria-live="polite"><h1 id="title"></h1><p id="verdict"></p></div>
<details><summary id="promptLabel"></summary><pre id="prompt"></pre></details>
<div id="widths"></div><div id="metrics"></div><p id="boundary" class="hint"></p>
<section class="grid">
  <div class="panel"><h2 id="timelineTitle"></h2><p id="timelineHint"></p>
    <div class="scroll" id="timeline" tabindex="0"></div></div>
  <div class="panel"><h2 id="scoreTitle"></h2><p id="scoreHint"></p>
    <div class="scroll" id="scoreTable" tabindex="0"></div><p><button id="end" hidden></button></p></div>
</section>
<details><summary id="hitTitle"></summary><p class="hint" id="hitHint"></p><div id="hits"></div></details>
<section><h2 id="allTitle"></h2><p class="hint" id="allHint"></p>
  <div id="all" class="scroll" tabindex="0"></div></section>
<footer><span id="coverage"></span><span>KV Retrace · Offline</span></footer>
</main><script type="application/json" id="data">{data}</script><script>{_SCRIPT}</script>
</body></html>
"""
