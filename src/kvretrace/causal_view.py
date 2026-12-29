"""Standalone bilingual viewer for matched batch runs and one-value KV replays."""

import json
from base64 import b64encode
from hashlib import sha256
from html import escape

from .html import _STYLE

_CSS = """
header{padding:16px 0}
.brand i{font:700 16px var(--mono);padding:6px 8px;color:white;background:var(--sea);border-radius:7px}
h1{font-size:clamp(26px,3.7vw,41px);line-height:1.2;letter-spacing:-.035em}
button,summary,select{cursor:pointer}
button{font:600 14px system-ui;padding:7px 12px;border:1px solid var(--line);background:white;
 color:var(--sea);border-radius:7px}
button:hover,button[aria-pressed=true]{background:var(--sea);color:white;border-color:var(--sea)}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #146ec0;outline-offset:2px}
#lesson{margin:24px 0 12px;scroll-margin-top:12px}
#lesson .toolbar{align-items:center}
#question{max-width:94ch;white-space:pre-wrap}
select{font:600 14px var(--mono);color:var(--ink)}
code{font:600 14px/1.5 var(--mono);overflow-wrap:anywhere;white-space:pre-wrap;
 padding:2px 4px;background:#edf4f1;border-radius:4px}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:#385057;
 border-radius:12px;overflow:hidden;margin-top:18px}
.metric{padding:16px 20px;background:var(--ink)}
.metric .kicker{color:#9ce2d8}
.metric .num{font-size:22px;letter-spacing:-.4px}
.metric small{display:block;color:#dee9eb;margin-top:5px}
#views,#filters{display:flex;flex-wrap:wrap;gap:7px;margin:18px 0 13px}
section{margin-top:22px}.panel{padding:20px 22px}
#focus{min-height:0}
#focus h2{font-size:20px;line-height:1.4}
#focus p{font-size:15px;line-height:1.6}
#focus>small{display:block;margin-top:10px}
#focus span>small{display:inline;margin-left:5px;white-space:nowrap}
#focus code{background:var(--mist)}
.trackline{display:flex;gap:2px;height:13px;margin:18px 0 10px}
.trackline i{border-radius:3px;min-width:6px}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:14px;color:var(--slate);margin-bottom:14px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.prefix{background:#91a8b0}.wait{background:var(--sea)}.split{background:#d56234}
.spot{border-top:1px solid var(--line);padding-top:12px;margin-top:16px}
.spot strong{color:var(--sea)}
#focus .aside{background:#f1f6f4;padding:11px 14px;border-radius:7px;font-size:14px}
#focus .scroll{margin:16px 0 10px}
.score tr:last-child{background:#eff7f4}
td,th{padding:10px 14px}
td:first-child,th:first-child{min-width:95px}
.scroll td{white-space:normal}
.scroll small{display:inline!important;margin-left:4px;white-space:nowrap}
.score td:nth-child(2){color:var(--sea);font-weight:650}
#counts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:16px 0}
.count{background:var(--mist);padding:12px 14px;border-radius:9px}
.count strong{display:block;color:var(--sea);font-size:24px;line-height:1.35}
.count span{font-size:14px}
#catalog{max-height:440px}
#catalog td:first-child button{font:600 13px var(--mono);max-width:190px;overflow-wrap:anywhere}
#catalog thead{position:sticky;top:0;z-index:1}
#catalog tr.current{background:#e0f2ec}
#catalog .match{font-weight:bold;color:var(--sea)}
#filters button{font-size:13px;padding:6px 10px}
#browsing{display:block;margin-top:9px}
#about{margin:20px 0 24px}summary{color:var(--sea);font-weight:600}
#about p{margin-top:10px;max-width:100ch}
@media(max-width:780px){
 .controls{width:auto}
 .panel{padding:16px}
 #counts{grid-template-columns:repeat(2,1fr)}
 .metric{padding:12px}
 .metric .num{font-size:18px}
 .scroll td,.scroll th{padding:9px;font-size:13px}
 .score td,.score th{padding:7px}
 .score td:first-child,.score th:first-child{min-width:68px}
 .score code{font-size:12px}
}
@media(max-width:560px){
 #lesson{margin-top:16px}
 #mode{font-size:11px}
 .brand{font-size:18px}
 header{padding:12px 0}
 #views button{padding:7px 9px;font-size:13px}
 .metrics{grid-template-columns:1fr}
 .metric{display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:3px 8px;padding:10px 13px}
 .metric .num{margin:0;font-size:17px;text-align:right}
 .metric small{grid-column:1/-1;margin:0}
 #focus h2{font-size:18px}
 .panel{padding:14px}
 #focus p,.legend{font-size:14px}
 .scroll small{display:block!important;margin:2px 0}
 #catalog>table,#catalog tbody{display:block}
 #catalog thead{display:none}
 #catalog tr{display:grid;grid-template-columns:1fr 1fr;padding:7px}
 #catalog td:before{content:attr(data-label);display:block;color:var(--slate);font-size:12px}
 #catalog td{padding:5px;text-align:left}
 #catalog td:first-child{grid-column:1/-1}
}
@media print{#lang,#views,#filters,select{display:none}
 .metric{background:white}.metric *{color:var(--ink)!important}
 .scroll,#catalog{max-height:none;overflow:visible}
 .trackline,.legend{print-color-adjust:exact}
}
"""

_SCRIPT = r"""
(() => {
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent), rows = data.rows;
const t = (en,cn) => zh ? cn : en;
const step = n => t("Step "+n,"第 "+n+" 步");
const lag = r => r.reverse_first != null && r.reverse_first > r.step;
const split = r => r.step != null;
const hit = r => r.replicated === true;
const single = r => hit(r) && r.full_flip === false;
const pretty = s => JSON.stringify(s).slice(1,-1).replace(/ /g,"␣").replace(/\\n/g,"↵");
const fmt = x => Number(x).toLocaleString("en-US");
const start = rows.find(r=>r.delay) || rows.find(lag) || rows.find(hit) || rows.find(split) || rows[0];
let zh=location.hash==="#zh", selected=start, view="", filter=0;
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function button(label, active, action) {
  const b=node("button",label);
  b.type="button";
  b.setAttribute("aria-pressed",String(active));
  b.onclick=action;
  return b;
}
function table(headers, values) {
  const tbl=node("table"), head=tbl.createTHead().insertRow(), body=tbl.createTBody();
  headers.forEach(h=>head.append(node("th",h)));
  values.forEach(row=>{
    const tr=body.insertRow();
    row.forEach((value,i)=>{
      const cell=tr.insertCell();
      if (i) cell.dataset.label=headers[i];
      if (value instanceof Node) cell.append(value);
      else cell.textContent=value;
    });
  });
  return tbl;
}
function token(r,id) {
  const s=r.labels?.[String(id)];
  const el=node("span");
  el.append(node("code",s==null?"#"+id:pretty(s)));
  if (s!=null) el.append(node("small","#"+id));
  return el;
}
function pair(r,ids) {
  const n=node("span");
  if (ids) n.append(token(r,ids[0])," → ",token(r,ids[1]));
  else n.textContent="—";
  return n;
}
function metric(label,value,hint) {
  const div=node("div",null,"metric");
  div.append(node("div",label,"kicker"),node("div",value,"num"),node("small",hint));
  return div;
}
function status(r) {
  if (hit(r)) return t("Replicated","已复验");
  if (r.replicated===false) return t("Not reproduced","未复现");
  if (r.full) return t("No hit in search","搜索未命中");
  return t("Not tested","未测试");
}
function timing(r) {
  if (r.reverse_first!=null) return step(r.reverse_first);
  if (r.reverse_first===null) return t("No split observed","未见分歧");
  return t("Not tested","未测试");
}
function natural(r) {
  if (split(r)) return step(r.step);
  return r.status==="same"?t("No split observed","未见分歧"):t("Inconclusive","无法判断");
}
function scoreboard(r,choices) {
  const div=node("div",null,"score scroll");
  div.tabIndex=0;
  function scored(id,score) {
    const el=token(r,id);
    el.append(node("div",score));
    return el;
  }
  div.append(table([t("Run","路径"),t("Chosen","选中"),t("Runner-up","第二名"),t("Lead","分差")],
    choices.filter(([_,p])=>p).map(([label,p])=>[
      label,scored(p.winner,p.top_scores[0]),scored(p.runner_up,p.top_scores[1]),
      p.ties>1?node("strong",t("Tie × ","并列 × ")+p.ties,"hot"):
        Number((p.top_scores[0]-p.top_scores[1]).toPrecision(5))
    ])));
  return div;
}
function place(r,reverse) {
  const box=node("div",null,"spot");
  const pos=r.position+1, input=pos<=r.prompt_len;
  const loc=input?t("input token ","输入词元 ")+pos:t("generated token ","生成词元 ")+(pos-r.prompt_len);
  const label=t("Layer ","第 ")+r.layer+t(" "," 层 ")+r.part+" · "+t("KV head ","KV 头 ")+
    (r.head+1)+" · "+loc+" · "+t("component ","分量 ")+(r.feature+1);
  box.append(node("strong",label));
  if (r.position_token!=null) box.append(" ",node("code",pretty(r.position_token)));
  const v=reverse?[...r.values].reverse():r.values;
  const p=node("p",t("One BF16 value  ","一个 BF16 数值　"));
  p.append(node("code",v[0])," → ",node("code",v[1]));
  box.append(p,node("small",t("Coordinates start at 1. Input positions include chat formatting.",
    "坐标从 1 开始，输入位置包含对话模板。")));
  return box;
}
function batch(r,box) {
  const e=r.earliest;
  box.append(node("h2",t("Compare identical prompts at two batch sizes","同一输入，比较两种批量")));
  if (r.pair) {
    const p=node("p",step(r.step)+t(" · One row → first of four  "," · 单行 → 四行中的第一行　"));
    p.append(pair(r,r.pair));box.append(p);
  } else if (r.status==="same") {
    box.append(node("p",t("Both runs chose the same tokens throughout the recorded window.",
      "两路在记录窗口内选择了完全相同的词元。")));
  }
  if (r.one && r.four) {
    box.append(scoreboard(r,[[t("One row","单行"),r.one],[t("Four rows","四行"),r.four]]));
    box.append(node("small",t("Processed scores at the first split. A tie can change the winner.",
      "首次分歧步的处理后分数。并列可能影响选词。")));
  }
  let note=t("No comparable cache measurement.","没有可比较的缓存记录。");
  if (r.status==="prefill") note=t("The first prediction split. Prefill has no incoming KV to edit.",
    "首个词元就不同。预填阶段没有传入的历史 KV 可供替换。");
  else if (r.status==="short") note=t("A baseline ended early. This case was not screened.",
    "基线提前结束，此题未进入干预搜索。");
  else if (e) note=t(
    "First observed cache difference in history order at position "+(e.position+1)+
    ", layer "+e.layer+" "+e.part+". "+fmt(r.changed_history)+" differing values. Observation alone does not identify the cause.",
    "按历史位置排序，首次可见缓存差异位于第 "+(e.position+1)+" 个位置、第 "+e.layer+" 层 "+
    e.part+"。共 "+fmt(r.changed_history)+" 个值不同。最早观测到差异的位置不能直接认定为原因。");
  else if (r.changed_history===0) note=t("No difference in the compared history.","可比较的历史未见差异。");
  box.append(node("p",note,"aside"));
}
function forward(r,box) {
  box.append(node("h2",step(r.step)+t(" · Keep one row, copy from four"," · 固定单行，换入四行的值")));
  box.append(scoreboard(r,[[t("One row","单行原始"),r.one],[t("All history","全部历史"),r.full],
    [t("One value","单个数值"),r.after]]));
  box.append(node("small",t("Processed scores. Full history was tested at this step only.",
    "表中为处理后分数，整份替换仅比较这一步。")));
  if (hit(r)) {
    const outcome=r.both_donor_outputs?
      t("Both repeats matched the four-row token sequence throughout the recorded window.",
        "两次复验都与四行基线在记录窗口内的全部词元一致。"):
      r.both_donor_tokens?
      t("Both repeats matched the four-row choice at this step. Full sequences did not both match.",
        "两次都匹配四行当步选词，但未能两次都匹配完整序列。"):
      t("Both repeats changed the choice. They did not both select the four-row token.",
        "两次复验都改变选词，但未能两次都选中四行原词元。");
    box.append(node("p",outcome,"aside"));
    if (single(r)) box.append(node("p",t("A single value changed the choice. Copying the whole history left it unchanged.",
      "只换一个值会改选，换入整份历史却保持原选择。")));
  } else box.append(node("p",r.replicated===false?
    t("The selected edit did not replicate. Treat the score change as exploratory.",
      "选中的干预未通过复验，表中单值分数只代表筛选结果。"):
    t("No single value was isolated within the search budget. Untested edits may still matter.",
      "有限搜索未锁定单值，不能排除其他位置或组合的影响。"),"aside"));
  if (r.values) box.append(place(r,false));
  if (r.group_hits!=null && data.groups)
    box.append(node("small",r.group_hits+" / "+data.groups+
      t(" group edits changed the choice before narrowing the search."," 组替换改变当步选择，之后再缩小搜索范围。")));
}
function reverse(r,box) {
  box.append(node("h2",step(r.step)+t(" · Keep four rows, change the first row only",
    " · 固定四行，只替换第一行的一个数值")));
  const d=r.delay;
  if (lag(r)) {
    const n=r.reverse_first-r.step;
    const rail=node("div",null,"trackline"), key=node("div",null,"legend");
    function segment(size,color,label) {
      if (!size) return;
      const stripe=node("i",null,color), note=node("span");
      stripe.style.flexGrow=size;
      rail.append(stripe);
      note.append(node("i",null,color),label);
      key.append(note);
    }
    segment(r.step-1,"prefix",t("Before edit · ","干预前 · ")+(r.step-1));
    segment(n,"wait",t("Still matching · ","换值后仍相同 · ")+n);
    segment(1,"split",step(r.reverse_first)+t(" · first split"," · 首次分歧"));
    box.append(rail,key);
    const p=node("p",t("Baseline → edited at ","四行原始 → 换值后　")+step(r.reverse_first)+"　");
    if (d?.pair) p.append(pair(r,d.pair));
    else p.append(t("Token IDs not recorded.","未记录具体词元。"));
    box.append(p);
    if (d?.same_step_logits!=null) {
      const note=d.same_step_logits?
        t("The full raw score vectors had the same fingerprint at the edit step.",
          "换值当步，完整原始分数向量的指纹相同。"):
        t("The raw score fingerprints already differed at the edit step.","换值当步，原始分数指纹已不同。");
      box.append(node("p",note+" "+t("The timeline tracks token choices only.","时间线只反映选词是否一致。"),"aside"));
    }
    const check=d?.repeats>0?
      t("Additional matching trials · ","追加复验匹配次数　")+d.repeats+
        (d.controls>0?" · "+t("unchanged controls · ","结果不变的对照次数　")+d.controls:""):
      t("Original observation only. No additional repeats verified.","仅见原始记录，未验证追加复验。");
    box.append(node("small",check));
  } else box.append(node("p",r.reverse_first===null?
    t("The edited row kept its original choices throughout the recorded window.",
      "替换后，目标行在记录窗口内保持原选择。"):
    t("The edited row diverged immediately at ","目标行在干预当步就出现分歧 · ")+step(r.step)));
  if(r.values) box.append(place(r,true));
  box.append(node("p",t(
    "The edited value stays in the cache. This run does not test what happens after restoring it.",
    "该值随历史保留，未测量把它换回后是否仍会改选。")));
}
function draw() {
  const r=selected;
  $("case").value=rows.indexOf(r);
  $("question").textContent=r.prompt || "";
  $("question").hidden=!r.prompt;
  $("title").textContent=lag(r)?
    t("First split "+(r.reverse_first-r.step)+" tokens after a reverse edit",
      "反向换值后，连续 "+(r.reverse_first-r.step)+" 个词元相同才改选"):
    hit(r)?t("A single KV value changed the choice","只换一个 KV 数值就改变选词"):
    split(r)?t("Batch sizes first disagree at step "+r.step,"不同批量在第 "+r.step+" 步首次改选"):
    r.status==="same"?t("Same choices within the recorded window","记录窗口内选词一致"):
    t("No conclusive comparison","缺少可判定的对照");
  $("metrics").replaceChildren(
    metric(t("Batch comparison","批量对比"),natural(r),t("One row vs first of four","单行与四行首行的首次分歧")),
    metric(t("Single edit","单值替换"),status(r),t("Copy from four into one","将四行的值换入单行")),
    metric(t("Reverse edit","反向替换"),timing(r),t("First change vs unedited four","相对原四行的首次改选")));
  const modes=[[batch,t("Batch only","只改批量")]];
  if (r.full) modes.push([forward,t("Edit one row","正向替换")]);
  if (r.reverse_first!==undefined) modes.push([reverse,t("Reverse edit","反向替换")]);
  $("views").replaceChildren(...modes.map(([fn,name],i)=>button(name,view===fn,()=>{
    view=fn; draw(); $("views").children[i].focus({preventScroll:true});
  })));
  $("views").hidden=modes.length===1;
  $("focus").replaceChildren();
  view(r,$("focus"));
}
function select(r) {
  selected=r;
  view=lag(r)?reverse:r.full?forward:batch;
  draw(); list();
}
function list() {
  const categories=[
    [t("All","全部"),()=>true],
    [t("Replicated","单值已复验"),hit],
    [t("Single only","单值生效，整份未改选"),single],
    [t("Delayed reverse","反向延迟"),lag],
    [t("One-row tie","单行并列"),r=>r.one?.ties>1],
    [t("Four-row tie","四行并列"),r=>r.four?.ties>1],
    [t("No split","选词一致"),r=>r.status==="same"]
  ];
  $("filters").replaceChildren();
  categories.forEach(([title,condition],i)=>{
    const n=rows.filter(condition).length;
    if (!n) return;
    $("filters").append(button(title+" "+n,i===filter,()=>{
      filter=i; list(); $("filters").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
    }));
  });
  const subset=rows.filter(categories[filter][1]);
  const tbl=table([t("Case","题目"),t("Batch split","批量分歧"),t("One → four","单行 → 四行"),
    t("Single edit","单值替换"),t("Reverse split","反向分歧")], subset.map(r=>[
      button(r.key,selected===r,()=>{
        select(r); $("title").focus({preventScroll:true}); $("lesson").scrollIntoView();
      }),natural(r),pair(r,r.pair),node("span",status(r),hit(r)?"match":""),timing(r)
    ]));
  const idx=subset.indexOf(selected);
  if(idx>=0) tbl.tBodies[0].rows[idx].className="current";
  $("catalog").replaceChildren(tbl);
}
function setup() {
  document.documentElement.lang=zh?"zh-CN":"en";
  $("lang").textContent=t("中文","English");
  $("mode").textContent=data.model+" / "+({recorded:t("Recorded","内置实测"),
    archive:t("Imported","导入记录"),local:t("Local","本地实测")}[data.source] || t("Replay","回放"));
  $("name").textContent=t("KV intervention","KV 干预实验");
  $("choose").textContent=t("Case","题目");
  $("aboutTitle").textContent=t("Method and limits","方法与边界");
  $("limits").textContent=t("Same prompt in one or four rows. Only the first row is tracked. "+
    "The forward and reverse edits happen just before the original batch split. "+
    "A change of token is not an accuracy measurement. A selected coordinate may be one of many.",
    "同一输入分别用单行和四行推理，只跟踪第一行。正反两个方向都在原始批量首次分歧步之前换值。"+
    "选词变化不能判断答案对错，找到的位置也未必是唯一能产生影响的位置。");
  $("coverage").textContent=t("Generation limit · ","最多生成词元数　")+data.cap+" · "+
    t("␣ marks spaces. ↵ marks newlines. A dash indicates unavailable token IDs.",
      "␣ 表示空格，↵ 表示换行，横线表示没有可展示的词元 ID。");
  $("foot").textContent=t("Token agreement only · Answer quality ungraded","仅检验词元一致性 · 未评判答案质量");
  $("lesson").hidden=$("all").hidden=!selected;
  $("empty").textContent=t("No runs available.","未提供可供比较的记录。");
  $("empty").hidden=!!selected;
  if(!selected) return;
  $("allTitle").textContent=t("Results across cases","逐题结果");
  $("browsing").textContent=t("Choose a case to inspect it above. Filters change the table only.",
    "点题号查看详细对照。筛选仅影响下表。");
  const screened=rows.filter(r=>r.one && r.four);
  function count(label,n,d) {
    const div=node("div",null,"count");
    div.append(node("strong",d?n+" / "+d:"—"),node("span",label));
    return div;
  }
  $("counts").replaceChildren(
    count(t("Batch splits / cases","批量分歧 / 题目"),rows.filter(split).length,rows.length),
    count(t("Replicated / screened","单值复验通过 / 已筛查"),rows.filter(hit).length,screened.length),
    count(t("Full token matches / replicated","全段匹配四行 / 复验通过"),
      rows.filter(r=>hit(r)&&r.both_donor_outputs).length,rows.filter(hit).length),
    count(t("Delayed / reverse tests","延迟改选 / 反向替换"),
      rows.filter(lag).length,rows.filter(r=>r.reverse_first!==undefined).length));
  const obs=data.observations;
  $("ties").hidden=!screened.length || !(obs?.tied?.one || obs?.tied?.four);
  if (!$("ties").hidden) {
    const ratio=k=>screened.filter(r=>hit(r)&&r[k].ties>1).length+"/"+obs.tied[k];
    const groups=[["one",t("one-row tie","单行并列")],["four",t("four-row tie","四行并列")]];
    $("ties").textContent=t("Replicated edits by top-score tie at the first batch split · ",
      "按首次批量分歧时的最高分并列分组，单值复验命中　")+
      groups.filter(([k])=>obs.tied[k]).map(([k,name])=>name+" "+ratio(k)).join(" · ")+
      t(". Exploratory comparison with a limited, directional search.","。事后观察，搜索方向与范围有限。");
  }
  draw(); list();
}
rows.forEach((r,i)=>$("case").add(new Option(r.key,i)));
$("case").onchange=()=>select(rows[Number($("case").value)]);
$("lang").onclick=()=>{zh=!zh;setup();};
view=selected && (lag(selected)?reverse:selected.full?forward:batch);
setup();
})();
"""


def render_causal_html(report: dict) -> str:
    """Embed the exported measurements as inert data. Only the fixed viewer can run."""
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'">
<title>KV Retrace · KV intervention · {escape(report["model"])}</title>
<style>{_STYLE}{_CSS}</style></head>
<body><main>
<header><div class="brand"><i>KV</i> KV Retrace</div>
<div class="controls"><span class="kicker" id="mode"></span><button id="lang">中文</button></div>
</header>
<noscript>Enable JavaScript to compare the recorded interventions offline.</noscript>
<p id="empty"></p>
<section id="lesson">
 <div class="toolbar"><span class="kicker" id="name"></span>
 <label><span id="choose"></span> <select id="case"></select></label></div>
 <h1 id="title" aria-live="polite" tabindex="-1"></h1>
 <p id="question"></p>
 <div class="metrics" id="metrics"></div>
 <div id="views"></div>
 <div class="panel" id="focus" aria-live="polite"></div>
</section>
<section id="all" class="panel">
 <h2 id="allTitle"></h2><div id="counts"></div><p id="ties"></p>
 <div id="filters"></div><small id="browsing"></small>
 <div class="scroll" id="catalog" tabindex="0"></div>
</section>
<details id="about"><summary id="aboutTitle"></summary><p id="limits"></p><p id="coverage"></p></details>
<footer><span id="foot"></span><span>KV Retrace · Offline</span></footer>
</main><script type="application/json" id="data">{payload}</script><script>{_SCRIPT}</script>
</body></html>
"""
