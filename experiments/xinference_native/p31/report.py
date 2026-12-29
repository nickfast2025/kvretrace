"""Build a self-contained, inspectable Chinese report from an audited run."""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import median

from audit import audit
from panel import CAP, QUESTIONS

GROUP_NAMES = {"explain": "英文解释", "create": "创意写作", "reason": "数学推理", "zh": "中文"}
STATES = {
    "same": "输出一致",
    "short": "提前结束",
    "prefill": "首步改选",
    "no_history": "无历史差异",
}


def label(row, token):
    text = row["labels"].get(str(token), "")
    text = text.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")
    if "\ufffd" in text:
        text = "字节片段"
    return f"<code>{escape(text)}</code> <small>#{int(token)}</small>"


def score(row, choice):
    winners = choice["winner"], choice["runner_up"]
    names = "　".join(
        f"#{int(t)}　{v:g}" for t, v in zip(winners, choice["top_scores"], strict=True)
    )
    ties = choice["ties"]
    note = f" · {ties} 项并列第一" if ties > 1 else ""
    return f'{label(row, choice["winner"])}<p class="meta">{names}{note}</p>'


def category(r):
    if r["status"] != "eligible":
        return "other", STATES[r["status"]]
    if r.get("replicated"):
        return "yes", "单值已复验"
    if "replicated" in r:
        return "fail", "复验未通过"
    if r["screen_hits"]:
        return "group", "仅组替换命中"
    return "none", "本轮未命中"


def detail(r):
    key = r["key"]
    name = GROUP_NAMES[key.split("-")[0]]
    tag, status = category(r)
    e = r.get("earliest")
    seen = f"第 {e['step']} 步 · 第 {e['layer']} 层 {e['part']}" if e else "未观察到"
    short = r["status"] == "short"
    if short:
        seen = "未评估"
    first = f"第 {r['step']} 步" if r["step"] else ("未评估" if short else "窗口内一致")
    extra = ""
    if "screen_hits" in r:
        full = label(r, r["full_history_token"])
        extra = f"""<p>相同前缀下，单行选 {label(r, r["pair"][0])}，四行选 {label(r, r["pair"][1])}。
        这一刻的历史缓存有 {r["changed_history"]:,} 个数值不同。</p>
        <p>87 组替换中有 {r["screen_hits"]} 组改变了单行选择，换入全部历史后选中 {full}。含缩小范围和空操作，共回放 {r["probes"]} 次。</p>"""
    if "replicated" in r:
        pos = r["position"]
        n = pos - r["prompt_len"] + 1
        source = f"生成的第 {n} 个词元" if n > 0 else f"输入的第 {pos + 1} 个词元"
        a, b = r["values"]
        rev = (
            f"第 {r['reverse_first']} 步首次改变"
            if r["reverse_first"]
            else f"前 {CAP} 步保持原选择"
        )
        token = "是" if r["both_donor_tokens"] else "否"
        out = "是" if r["both_donor_outputs"] else "否"
        extra += f"""<div class="note"><b>固定坐标</b>　第 {r["layer"]} 层 {r["part"]}，头 {r["head"]}，位置 {pos}（{source}），特征 {r["feature"]}。
        <div class="num">{a} → {b}</div></div>
        <div class="choices"><div><h4>单行原选择</h4>{score(r, r["before"])}</div>
        <div><h4>只换一个数值 · 筛选</h4>{score(r, r["after"])}</div></div>
        <p>两次复验都选中了四行的词元吗？<b>{token}</b>　两次都与四行完整输出一致吗？<b>{out}</b></p>
        <p>反向替换时，四行的目标请求{rev}。同值回写和换后撤回都保持了原单行结果。</p>"""
        if r.get("delay_verified"):
            ids = r.get("delay_pair")
            names = f"（#{ids[0]} → #{ids[1]}）" if ids else ""
            extra += f"""<div class="note"><b>反向延迟 · 事后复验</b>　在第 {r["step"]} 步前换值，
            从该步起连续 {r["reverse_first"] - r["step"]} 个词元都没变，到第 {r["reverse_first"]} 步才改选{names}。
            第一次观察后又从头复现两遍，同值回写和撤回对照均未改变原四行输出。</div>"""
        elif r.get("delay_verified") is False:
            extra += "<p>反向延迟的事后复验未能全部复现。</p>"
    elif tag in {"none", "group"}:
        extra += "<p>在规定的搜索范围内，没有锁定单个数值。还可能存在未试到的位置或组合。</p>"
    elif tag == "other":
        extra += "<p>未进入单值搜索。此题保留在 32 题总数中。</p>"
    extra_tags = []
    if r.get("reverse_first") is not None and r["reverse_first"] > r["step"]:
        extra_tags.append("delayed")
    if r.get("replicated"):
        if not r["full_history_flip"]:
            extra_tags.append("local")
        if not r["both_donor_tokens"]:
            extra_tags.append("third")
        if r["both_donor_outputs"]:
            extra_tags.append("allids")
    return f'''<details data-tag="{tag}" data-extra="{" ".join(extra_tags)}" data-key="{key}">
    <summary><span>{name} {key[-2:]}</span><span>{seen}</span><span>{first}</span><span class="chip">{status}</span></summary>
    <div class="inside"><strong>{escape(QUESTIONS[key])}</strong>{extra}</div></details>'''


def render(s):
    rows = s["rows"]
    dr = s["delayed_reverse"]
    extra = ""
    if dr["observed"]:
        intervals = sorted(
            r["reverse_first"] - r["step"]
            for r in rows
            if r.get("reverse_first") is not None and r["reverse_first"] > r["step"]
        )
        extra = f"""<p><strong>反向替换后，有 {dr["observed"]} 题出现延迟改选。</strong> 这几题分别连续生成了 {"、".join(map(str, intervals))} 个与原来相同的词元，随后才第一次改变选择。"""
        if dr["retested"]:
            extra += f"""事后追加的 {dr["retested"]} 题复验中，{dr["matched"]} 题两次都重现了首次分歧步和输出指纹。"""
        extra += "这些延迟案例单独统计，不计入单行的复验数。</p>"
    splits = s["split_steps"]
    timing = (
        f"最早第 {min(splits)} 步，中位数第 {median(splits):g} 步，最晚第 {max(splits)} 步。"
        if splits
        else ""
    )
    categories = [
        ("all", "全部"),
        ("yes", "单值已复验"),
        ("group", "仅组替换命中"),
        ("none", "本轮未命中"),
        ("other", "未进入搜索"),
        ("fail", "复验未通过"),
    ]
    filters = []
    for tag, name in categories:
        count = sum(tag == "all" or category(r)[0] == tag for r in rows)
        if count:
            filters.append(
                f'<button data-filter="{tag}" aria-pressed="{str(tag == "all").lower()}">{name} {count}</button>'
            )
    subgroups = []
    for tag, name, count in (
        ("delayed", "反向延迟", dr["observed"]),
        ("local", "单值改选，整份未改", s["single_not_full"]),
        ("third", "改选第三个词元", s["confirmed"] - s["donor_token"]),
        ("allids", "整段一致", s["donor_output"]),
    ):
        if count:
            subgroups.append(
                f'<button data-filter="{tag}" aria-pressed="false">{name} {count}</button>'
            )
    cards = [
        ("测出 KV 数值差异", s["observed_cache_changes"], "观察旧缓存"),
        ("批量变化后改选", len(splits), f"比较前 {CAP} 个词元"),
        ("单值干预复验通过", s["confirmed"], f"{s['locked']} 题锁定了候选位置"),
        ("复现四行整段输出", s["donor_output"], "比较两次完整输出 ID"),
    ]
    boxes = "".join(
        f"<div><span>{name}</span><b>{num}</b><small>{note}</small></div>"
        for name, num, note in cards
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KV Retrace · 32 题的单值干预复验</title>
<style>{STYLE}</style><main>
<header><strong>KV RETRACE　/　P3.1</strong><span>Qwen3-0.6B　·　Xinference 5.1.0　·　BF16</span></header>
<h1>只换一个缓存值，<br>有多少题会改变选词？</h1>
<p>同一道题，先单独生成，再与另外三份相同请求一起生成，或反过来做。在两种批量首次选出不同词元的那一步，保持单行计算，用四行实测的历史缓存数值做替换。上轮用过的自行车题没有参加本轮。</p>
<section class="stats">{boxes}</section>
<p>在事先固定的 {s["n"]} 题中，{s["statuses"].get("same", 0)} 题的两种批量在观察期内输出一致。其余符合搜索条件的有 {s["screened"]} 题。{timing}</p>
<article><h2>换了一个词元，后面也会一样吗？</h2>
<p>分组替换让 {s["any_screen_hit"]} 道题改变了选择。通过单值复验的 {s["confirmed"]} 题里，<strong>{s["donor_token"]} 题两次都选中了四行的那个词元，{s["donor_output"]} 题两次都复现了四行的全部 {CAP} 个词元。</strong></p>
<p><strong>{s["single_not_full"]} 题只换一个数能改选，换掉整份历史却没改选。</strong> 因此，整份替换没有触发变化时，仍需检查更小的范围。反向把单行的值换进四行，在 {s["locked"]} 道复验题中有 {s["reverse_donor_token"]} 道当步选中了单行原词元。</p>
<p>单行换入四行的全部历史后，{s["screened"] - s["full_history_flip"]} 题仍选单行原词元，{s["full_history_donor"]} 题改选四行原词元，{s["full_history_flip"] - s["full_history_donor"]} 题改选了第三个词元。这组对照只比较同一步的选择。</p>
<p>通过复验的题中，{s["confirmed_top_ties"]} 题在替换前已有最高分并列，{s["tie_only_after"]} 题到替换后才并列，{s["confirmed"] - s["confirmed_top_ties"] - s["tie_only_after"]} 题两次都没有并列。</p>
{extra}
<div class="note">这里看的是词元 ID 有没有变。未评判答案对错，未测压缩后的精度损失。样本为自拟题目，结果只描述本次运行。</div></article>
<h2>逐题查看</h2><p class="meta">展开一行查看提示、分差和干预结果。首次观测位置和能触发改选的位置可能不同。</p>
<nav>{"".join(filters)}</nav>
<nav>{"".join(subgroups)}</nav>
<div class="legend"><span>题目</span><span>首次观察到 KV 差异</span><span>首次改选</span><span>单值搜索</span></div>
<section id="rows">{"".join(detail(r) for r in rows)}</section>
<article><h2>如何复核</h2><p>单行输入和四行第 0 行共用同一提示，温度为 0。先无探针运行，再检查捕获前向输入后的词元和缓存指纹。每题在首次改选的那一步测试 87 组替换，最多选 6 个单列继续二分。共 {s["probes"]:,} 次单步回放，包含空操作。没有穷举所有位置。</p>
<p>搜索完成后才在新进程复验。两次干预都要重现搜索时的分数指纹和实际选词。另有 {s["controls"]} 次同值回写或撤回对照。修改的只有目标行中一个 BF16 数值，按 16 位字核验。固定坐标复验仍使用同一道题。</p>
<p>步和层从 1 计数。位置、头和特征从 0 计数。提示阶段写入的位置统一记为第 1 步。␣ 代表空格，↵ 代表换行，# 后是词元 ID。展示的是采样处理后的前两名分数。</p>
<a href="summary.json">审计摘要</a>　<a href="data/plan.json">固定方案</a>　<a href="data/baseline.jsonl">原生对照</a>　<a href="data/search.jsonl">单步搜索</a>　<a href="data/confirm.jsonl">复验记录</a></article>
<footer>KV Retrace · 本机离线实验　/　方案指纹 {s["plan"][:12]}</footer>
</main><script>{SCRIPT}</script></html>"""


STYLE = """*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#162e37;font:16px/1.75 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1070px;margin:auto;padding:24px clamp(15px,4vw,45px) 44px}header{display:flex;flex-wrap:wrap;gap:8px;justify-content:space-between;border-bottom:1px solid #cddbd7;padding-bottom:16px;font-size:14px}strong,a{color:#046253}h1{font-size:clamp(30px,4vw,47px);line-height:1.28;letter-spacing:-.035em;margin:34px 0 12px}p{margin:10px 0}h2{font-size:22px;margin:4px 0 10px}h4{margin:0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:22px 0}.stats div,article,details{background:white;border:1px solid #d6e1de;border-radius:14px}.stats div{padding:16px;display:grid;align-content:start}.stats b{font-size:41px;line-height:1.45}.stats div:nth-child(3){background:#075c51;color:white;border-color:#075c51}.stats div:nth-child(3) small{color:#d1f5eb}
small,.meta,footer{color:#496570;font-size:14px}article{padding:clamp(16px,3vw,28px);margin:20px 0 30px}.note{font-size:15px;background:#eaf4ee;border-left:4px solid #04775c;padding:10px 14px;margin-top:12px}.num,code{font:600 16px/1.6 Consolas,monospace;color:#0f526d;overflow-wrap:anywhere}
nav{display:flex;gap:7px;flex-wrap:wrap;margin:18px 0}button{font:inherit;font-size:14px;color:#29494e;border:1px solid #c8d4cf;background:white;padding:6px 14px;border-radius:26px;cursor:pointer}button[aria-pressed=true]{color:white;background:#104c46;border-color:#104c46}
.legend,summary{display:grid;gap:12px;align-items:center;grid-template-columns:1fr 1.5fr .95fr 1fr;padding:12px 18px;font-size:15px}.legend{font-size:14px;color:#4e676e}
details{margin-bottom:7px;border-radius:9px}summary{cursor:pointer;list-style:none}summary span:first-child:before{content:"＋ ";color:#06735e}details[open] summary span:first-child:before{content:"－ "}
.inside{padding:17px;border-top:1px solid #dae7e5;overflow-wrap:anywhere}.chip{font-size:14px;color:#4e6973}details[data-tag=yes] .chip{color:#007b5d;font-weight:bold}details[data-tag=group] .chip{color:#a04c18}.choices{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.choices>div{background:#f2f6f8;padding:12px}.choices p{margin:1px 0}
@media(max-width:760px){.stats{grid-template-columns:1fr 1fr}.stats div{padding:11px}.stats span{font-size:14px}.stats small{font-size:12px}.legend{display:none}summary{grid-template-columns:1fr 1fr;padding:11px;gap:6px;font-size:13px}summary span:nth-child(2){grid-area:2/1/3/3}summary span:nth-child(2):before{content:"缓存首差　"}summary span:nth-child(3){grid-area:3/1/4/3}summary span:nth-child(3):before{content:"输出首差　"}.choices{grid-template-columns:1fr}.chip{text-align:right}header{font-size:12px}}
"""
SCRIPT = """const btns=document.querySelectorAll('nav button');
btns.forEach(b=>b.addEventListener('click',()=>{
  const f=b.dataset.filter;
  btns.forEach(x=>x.setAttribute('aria-pressed',String(b===x)));
  document.querySelectorAll('details').forEach(x=>{x.hidden=f!=='all'&&x.dataset.tag!==f&&!x.dataset.extra.split(' ').includes(f)});
}));"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing data/")
    root = parser.parse_args().folder
    result = audit(root / "data")
    (root / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (root / "index.html").write_text(render(result), encoding="utf8")
