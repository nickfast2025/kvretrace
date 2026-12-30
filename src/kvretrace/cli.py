"""Command line for offline traces, local probes and HTTP service inspections."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, audit, demo, render_html, run_probe
from .batch import probe_batch, recorded_batch
from .batch_view import render_batch_html
from .causal import archive_causal, probe_causal, recorded_causal
from .causal_view import render_causal_html
from .panel import audit_panel, recorded_panel
from .panel_view import render_panel_html
from .service import _control_drift, inspect_service
from .service_view import render_saved_inspection, render_service_html


def _parser():
    parser = argparse.ArgumentParser(
        prog="kvretrace", description="Trace KV changes, batch differences and delayed token drift."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument(
        "--window", type=int, default=8, help="tokens checked after restoration (default 8)"
    )
    output.add_argument("--html", type=Path, help="write a standalone HTML report")
    output.add_argument("--json", type=Path, help="write a report without token arrays")
    common = argparse.ArgumentParser(add_help=False, parents=[output])
    common.add_argument(
        "--fail-on",
        choices=["divergence", "missed", "loss"],
        help="exit 1 on selected regression, 3 if inconclusive",
    )
    cmd = parser.add_subparsers(dest="cmd", required=True)
    causal = cmd.add_parser(
        "causal", help="test whether replacing one measured KV value changes token choices"
    )
    data = causal.add_mutually_exclusive_group()
    data.add_argument("--model", type=Path, help="local full-attention Qwen3 or Llama checkpoint")
    data.add_argument("--archive", type=Path, help="P3.2 32-question result ZIP")
    causal.add_argument(
        "--delay", type=Path, help="optional reverse replication JSON for --archive"
    )
    causal.add_argument("--case", help="select a recorded or imported case, e.g. reason-08")
    prompt = causal.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", help="one local test prompt")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text file for the local test")
    causal.add_argument("--steps", type=int, help="local decode limit (default 64)")
    causal.add_argument("--device", help="local device, e.g. cpu or cuda")
    causal.add_argument(
        "--include-text", action="store_true", help="show private input and token labels in exports"
    )
    causal.add_argument("--html", type=Path, help="write an offline intervention report")
    causal.add_argument("--json", type=Path, help="write structured evidence")
    view = cmd.add_parser("view", help="render a saved service inspection offline")
    view.add_argument("input", type=Path, help="JSON previously exported by inspect")
    view.add_argument("--html", type=Path, required=True, help="new standalone HTML report")
    inspect = cmd.add_parser(
        "inspect", help="check a test service across client concurrency levels"
    )
    inspect.add_argument("--endpoint", required=True, help="API base including /v1")
    inspect.add_argument("--model", required=True, help="served model name or Xinference UID")
    inspect.add_argument("--api", choices=["chat", "completions"], default="chat")
    inspect.add_argument("--api-key-env", help="name of environment variable with the bearer key")
    inspect.add_argument(
        "--xi-vllm-log",
        type=Path,
        help="match chat requests to a local Xinference 5.1.0 vLLM engine log (thinking off)",
    )
    inspect.add_argument(
        "--xi-vllm-trace-dir",
        type=Path,
        help="also verify private vLLM 0.16.0 worker and output traces with --xi-vllm-log",
    )
    inspect.add_argument(
        "--xi-trace-dir",
        type=Path,
        help="read private traces from an instrumented local Xinference 5.1.0 worker",
    )
    inspect.add_argument(
        "--vllm-trace-dir",
        type=Path,
        help="read private packed-token traces from a local vLLM 0.16.0 probe worker",
    )
    prompt_source = inspect.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument(
        "--prompts", type=Path, help="UTF-8 JSONL with id, prompt and optional expected"
    )
    prompt_source.add_argument("--prompt", help="one test prompt")
    inspect.add_argument(
        "--concurrency",
        default="1,2,4",
        help="client levels from 1 to 64. Two serial controls always run",
    )
    inspect.add_argument("--max-tokens", type=int, default=64)
    inspect.add_argument("--timeout", type=float, default=60, help="socket timeout in seconds")
    inspect.add_argument(
        "--token-ids", action="store_true", help="request the return_token_ids extension"
    )
    inspect.add_argument(
        "--logprobs",
        action="store_true",
        help="request scores for chosen tokens (requires IDs for alignment)",
    )
    inspect.add_argument(
        "--include-text", action="store_true", help="include prompts and replies in exports"
    )
    inspect.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and count requests without contacting the service",
    )
    inspect.add_argument(
        "--fail-on", choices=["divergence", "loss"], help="exit 1 on regression, 3 if inconclusive"
    )
    inspect.add_argument("--json", type=Path, help="export the inspection report as JSON")
    inspect.add_argument("--html", type=Path, help="write a standalone HTML report")
    batch = cmd.add_parser("batch", help="locate the first visible difference across batch widths")
    source = batch.add_mutually_exclusive_group()
    source.add_argument("--case", help="recorded case ID, e.g. addition-129 (default all)")
    source.add_argument("--model", type=Path, help="local Qwen3 or Llama directory instead of demo")
    prompts = batch.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="raw prompt text for a local model")
    prompts.add_argument("--prompt-file", type=Path, help="read a local UTF-8 prompt")
    batch.add_argument("--reference", type=int, help="local reference width (default 16)")
    batch.add_argument("--widths", help="comma-separated test widths, e.g. 15,2,1")
    batch.add_argument("--steps", type=int, help="local decision limit (default 8)")
    batch.add_argument("--device", help="local device, auto, cpu, cuda or cuda:N")
    batch.add_argument("--html", type=Path, help="standalone report including prompt and tokens")
    batch.add_argument("--json", type=Path, help="all comparisons including prompt and tokens")
    panel = cmd.add_parser(
        "panel", parents=[output], help="compare matched and fixed-reference output heads"
    )
    panel.add_argument(
        "input", nargs="?", type=Path, help="panel JSONL, - for stdin, or omit for Qwen3-8B"
    )
    panel.add_argument(
        "--margin", type=float, default=0.125, help="disturbed top-two gap alert threshold"
    )
    panel.add_argument(
        "--restore-after", type=int, default=14, help="restoration boundary for external rows"
    )
    demo_cmd = cmd.add_parser(
        "demo", parents=[common], help="trace a recorded KV perturbation offline"
    )
    recorded = demo_cmd.add_mutually_exclusive_group()
    recorded.add_argument(
        "--case", choices=["basil", "rainbow"], default="basil", help="select a recorded trace"
    )
    recorded.add_argument(
        "--study", action="store_true", help="show a separate three-model recovery study"
    )
    own = cmd.add_parser("audit", parents=[common], help="read paired token traces from JSONL")
    own.add_argument("input", type=Path, help="one record per line, or - for stdin")
    probe = cmd.add_parser("probe", parents=[common], help="run a greedy local Transformers probe")
    probe.add_argument("model_path", help="local full-attention Qwen3 or Llama directory")
    group = probe.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", help="raw prompt text")
    group.add_argument("--prompt-file", type=Path, help="read a UTF-8 prompt from a local file")
    probe.add_argument("--bits", type=int, choices=[4, 8, 16], default=4, help="16 = identity")
    probe.add_argument("--start", type=int, default=32, help="tokens generated before perturbation")
    probe.add_argument(
        "--duration", type=int, default=8, help="decisions reading low precision history"
    )
    probe.add_argument("--max-new-tokens", type=int, default=128)
    probe.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    probe.add_argument("--label", default="local", help="public display name for reports")
    probe.add_argument("--id", default="probe", help="case identifier")
    probe.add_argument("--save-trace", type=Path, help="save generated token IDs (may reveal text)")
    return parser


def _records(stream):
    for i, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON at line {i}, column {e.colno}") from e


def _show(report):
    print(f"KV Retrace | {report['source']} | window {report['window']}")
    if len(report["cases"]) == 1:
        row = report["cases"][0]
        if row["eligible"] and row.get("first_gap") is not None:
            print(f"Restored after step {row['restore_after']}")
            if row.get("old_kv_linf") is not None and row.get("new_kv_linf") is not None:
                print(
                    f"KV max abs difference: old {row['old_kv_linf']:.5g}, new writes {row['new_kv_linf']:.5g}"
                )
            print(
                f"Logit gap after restore: first {row['first_gap']:.5g}, peak {row['peak_gap']:.5g} at step {row['peak_step']}"
            )
    c = report["total"]
    print(
        f"{c['n']} {'pair' if c['n'] == 1 else 'pairs'}, {c['eligible']} eligible, {c['unstable']} unstable, "
        f"{c['ended']} ended, {c['early']} already diverged"
    )
    if c["eligible"]:
        print(f"Delayed divergences: {c['diverged']} / {c['eligible']}")
        if c["diverged"]:
            print(f"Missed by window: {c['missed']} / {c['diverged']}")
        print(
            f"Scored: {c['scored']} | lost {c['lost']} | gained {c['gained']}"
            if c["scored"]
            else "No answer scores supplied."
        )
        if c["back_tested"]:
            print(f"Clean writes restored the reference: {c['back_restored']} / {c['back_tested']}")
    else:
        print("No eligible pairs. Check trace lengths, early divergence and control stability.")
    if len(report["cases"]) == 1:
        c = report["cases"][0]
        if c["delay"] is not None:
            print(f"First difference: +{c['delay']} (generated token {c['first']})")
        elif c["first"] is not None:
            print(f"First difference at generated token {c['first']} ({c['status']})")
        if c["full_first"] is not None:
            print(f"Sustained low precision first difference: token {c['full_first']}")


def _worker_line(label, reply):
    """Keep shape, KV and token evidence together for one client slot."""
    native = reply["native"]
    schedule = native["schedule"]
    fields = [
        label,
        f"{schedule['status']} through step {native['shared_steps']}",
        f"aligned prefix {schedule['aligned_steps']}",
    ]
    for key, name, field in (("first_batch", "batch", "batches"), ("first_row", "row", "rows")):
        event = schedule[key]
        if event:
            fields.append(f"first {name} difference step {event['step']} {event[field]}")
    kv = native["first_kv"]
    if kv:
        context = (
            "aligned through here" if schedule["first_kv_aligned"] else "shape or row differed"
        )
        fields.append(
            f"first observed KV step {kv['step']} layer {kv['layer']} {''.join(kv['parts'])} ({context})"
        )
    else:
        fields.append("no new-position KV difference observed")
    if "split" in native:
        fields.append(f"first token {reply['first_token']}")
        if "ids" in native["split"]:
            fields.append(f"IDs {native['split']['ids']}")
    elif reply["first_token"] is not None:
        fields.append(f"stop boundary {reply['first_token']} (no paired token)")
    else:
        fields.append("same observed token IDs")
    if native.get("packed"):
        fields.append(f"packed token rows | request counts {native['request_counts']}")
        if reply.get("first_logprob"):
            fields.append(f"first logprob change {reply['first_logprob']}")
    return " | ".join(fields)


def _inspect(args):
    try:
        levels = [int(n) for n in args.concurrency.split(",")]
    except ValueError as exc:
        raise ValueError("Use comma-separated integers for --concurrency") from exc
    if args.prompts is None:
        cases = [{"id": "prompt-1", "prompt": args.prompt}]
    else:
        with args.prompts.open(encoding="utf-8-sig") as stream:
            cases = list(_records(stream))
    key = None
    if args.api_key_env is not None and not args.dry_run:
        key = os.environ.get(args.api_key_env)
        if not key:
            raise ValueError("The requested API key environment variable is missing or empty")
    if args.dry_run and (args.html or args.json or args.fail_on):
        raise ValueError("Use --dry-run without export paths or --fail-on")
    report = inspect_service(
        args.endpoint,
        args.model,
        cases,
        concurrency=levels,
        api=args.api,
        api_key=key,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        token_ids=args.token_ids,
        logprobs=args.logprobs,
        xi_trace_dir=args.xi_trace_dir,
        vllm_trace_dir=args.vllm_trace_dir,
        xi_vllm_log=args.xi_vllm_log,
        xi_vllm_trace_dir=args.xi_vllm_trace_dir,
        include_text=args.include_text,
        dry_run=args.dry_run,
        progress=lambda i, n, state: print(
            f"[{i}/{n}] serial control {state}", file=sys.stderr, flush=True
        ),
    )
    if args.dry_run:
        print(
            f"Dry run | {report['cases']} prompts | up to {report['max_requests']} requests, "
            f"{report['max_output_tokens']} requested output tokens | no HTTP requests sent"
        )
        return 0
    total = report["total"]
    evidence = "local Xinference worker trace" if args.xi_trace_dir else "server batch size unknown"
    if args.vllm_trace_dir:
        evidence = "local vLLM worker trace | batch = packed input tokens"
    if args.xi_vllm_log:
        evidence = "Xinference → vLLM | " + (
            "worker trace + engine log" if args.xi_vllm_trace_dir else "engine log only"
        )
    print(f"KV Retrace | {args.model} | {total['requests']} requests | {evidence}")
    if args.xi_vllm_log:
        replicas = [
            reply["xi_engine"]["replica"]
            for case in report["cases"]
            for reply in (
                case["reference"],
                case["control"],
                *(item for wave in case["waves"] for item in wave["outputs"]),
            )
            if "xi_engine" in reply
        ]
        print(
            f"Engine events verified {len(replicas)}/{total['requests']} | "
            f"replica indices {sorted(set(replicas))}"
        )
    for case in report["cases"]:
        control = case["control"]
        if control["status"] == "matched" and control.get("first_logprob"):
            print(
                f"{case['id']} | serial outputs matched but selected-token logprobs "
                f"differed at step {control['first_logprob']}"
            )
        if _control_drift(control):
            print(f"{case['id']} | serial outputs matched but worker observations differed")
            print(_worker_line("  serial repeat", control))
        if control["status"] != "matched":
            print(
                f"{case['id']} | skipped | {control.get('error') or control.get('reason') or control['status']}"
            )
        for wave in case["waves"]:
            outputs = wave["outputs"]
            scored = [r for r in outputs if r["status"] in ("matched", "changed")]
            n = sum(r["status"] == "changed" for r in scored)
            token = min((r["first_token"] for r in scored if r["first_token"]), default="-")
            char = min((r["first_char"] for r in scored if r["first_char"]), default="-")
            print(
                f"{case['id']} | concurrency {wave['concurrency']} (peak {wave['client_peak']}) | "
                f"changed {n}/{len(scored)} | first token {token} | first character {char} | "
                f"unavailable {len(outputs) - len(scored)}"
            )
            if args.logprobs:
                measured = [r for r in scored if r["logprob_steps"]]
                first = min(
                    (r["first_logprob"] for r in measured if r["first_logprob"]),
                    default="none" if measured else "unmeasured",
                )
                print(
                    f"  Shared-token logprobs | measured {len(measured)}/{len(scored)} | "
                    f"first difference {first}"
                )
            for index, reply in enumerate(outputs, 1):
                if "native" in reply:
                    print(_worker_line(f"  client {index}", reply))
    print(
        f"Stable controls {total['stable']} | unstable {total['unstable']} | "
        f"errors {total['errors']} | inconclusive {total['inconclusive']} | "
        f"aligned token pairs {total['token_pairs']}/{total['comparisons']}"
    )
    if total["graded"]:
        print(
            f"Exact match | graded {total['graded']} | lost {total['lost']} | gained {total['gained']}"
        )
    if args.logprobs:
        lp = total["logprob"]
        print(
            f"Selected-token logprobs | changed {lp['changed']}/{lp['measured']} measured | "
            f"changed with matching output {lp['changed_with_matching_output']} | "
            f"no shared tokens {lp['no_shared_tokens']} | unavailable {lp['unavailable']} | "
            f"serial score drift {lp['control_drift']}"
        )
    if report["xinference_trace"] or report["vllm_trace"]:
        s = total["schedule"]
        print(
            f"Worker paths | aligned {s['aligned']} | batch differed {s['batch_changed']} | "
            f"row only {s['row_only']} | unknown {s['unknown']} | "
            f"KV changed with matching output {s['kv_without_output_change']}"
        )
        if s["batch_changed"] or s["row_only"]:
            print(
                "For a fixed-schedule check, replay with matching batch widths and row positions."
            )
    if total["comparisons"] > total["token_pairs"]:
        print("Text-only pairs have no verified token position.")
    if total["capped_pairs"]:
        print(f"{total['capped_pairs']} capped pairs cover the returned window only.")
    if total["partial_overlap"]:
        print(f"Client concurrency fell short in {total['partial_overlap']} groups.")
    if args.json:
        _write(args.json, json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    if args.html:
        _write(args.html, render_service_html(report))
    if (
        total["errors"]
        or total["unstable"]
        or total["inconclusive"]
        or total["partial_overlap"]
        or not total["comparisons"]
    ):
        return 3
    if args.fail_on == "loss":
        if total["graded"] != total["comparisons"]:
            return 3
        return int(total["lost"] > 0)
    return int(args.fail_on == "divergence" and total["changed"] > 0)


def _batch(args):
    widths = None
    if args.widths is not None:
        try:
            widths = [int(w) for w in args.widths.split(",")]
        except ValueError as e:
            raise ValueError("Use comma-separated integers for --widths") from e
    if args.model is None:
        if any(
            x is not None
            for x in (args.prompt, args.prompt_file, args.reference, args.steps, args.device)
        ):
            raise ValueError("Prompt, reference, steps and device options require --model")
        report = recorded_batch(case=args.case, widths=widths)
    else:
        if args.prompt is None and args.prompt_file is None:
            raise ValueError("--model requires --prompt or --prompt-file")
        prompt = (
            args.prompt
            if args.prompt_file is None
            else args.prompt_file.read_text(encoding="utf-8-sig")
        )
        report = probe_batch(
            args.model,
            prompt,
            reference_width=16 if args.reference is None else args.reference,
            widths=(1, 2, 15) if widths is None else widths,
            steps=8 if args.steps is None else args.steps,
            device=args.device or "auto",
        )
    _show_batch(report)
    if args.json:
        _write(args.json, json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    if args.html:
        _write(args.html, render_batch_html(report))
    return 0


def _causal(args):
    if args.delay is not None and args.archive is None:
        raise ValueError("--delay requires --archive")
    if args.model is not None:
        if args.case is not None:
            raise ValueError("--case is only for recorded or imported data")
        if args.prompt is None and args.prompt_file is None:
            raise ValueError("--model requires --prompt or --prompt-file")
        prompt = (
            args.prompt
            if args.prompt_file is None
            else args.prompt_file.read_text(encoding="utf-8-sig")
        )
        report = probe_causal(
            args.model,
            prompt,
            steps=64 if args.steps is None else args.steps,
            device=args.device or "auto",
            include_text=args.include_text,
        )
    elif any(x is not None for x in (args.prompt, args.prompt_file, args.steps, args.device)):
        raise ValueError("Prompt, steps and device options require --model")
    elif args.archive is not None:
        report = archive_causal(
            args.archive, delay=args.delay, case=args.case, include_text=args.include_text
        )
    else:
        report = recorded_causal(case=args.case)
    _show_causal(report)
    if args.json:
        _write(args.json, json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    if args.html:
        _write(args.html, render_causal_html(report))
    return 3 if all(r["status"] == "short" for r in report["rows"]) else 0


def _show_causal(report):
    s, obs, rows = report["summary"], report["observations"], report["rows"]
    print(f"KV Retrace | {report['model']} | {report['source']} | 1 vs 4 rows | answers ungraded")
    print(
        f"Cases: {s['questions']} | screened: {obs['screened']} | replicated edits: {s['confirmed']} | full donor outputs: {s['donor_output']}"
    )
    print(
        f"Top ties, single / four: {obs['tied']['one']} / {obs['tied']['four']} | single edit changed choice but full history did not: {len(obs['single_without_full'])}"
    )
    if len(rows) > 1:
        print("Cases (--case):", ", ".join(r["key"] for r in rows))
    focus = next((r for r in rows if r.get("delay")), None)
    row = focus or next((r for r in rows if r.get("replicated")), rows[0])
    print(
        f"{row['key']} | natural first split: {row['step'] if row.get('step') else row['status']}"
    )
    if "one" in row:
        for name in ("one", "four", "full", "after"):
            if name in row:
                top = row[name]
                print(
                    f"  {name:>5} | token {top['winner']} | top scores {top['top_scores']} | leaders {top['ties']}"
                )
    if row.get("replicated"):
        print(
            f"Forward | layer {row['layer']} {row['part']} | head {row['head'] + 1}, position {row['position'] + 1}, component {row['feature'] + 1} (one-based)"
        )
        if row.get("delay"):
            d = row["delay"]
            print(
                f"Reverse | edit before step {row['step']} | first change {d['first']} | lag {d['lag']} | repeats {d['repeats']}"
            )
        else:
            print("Reverse | first change:", row.get("reverse_first") or "none observed")
    elif row["status"] == "eligible":
        print("No replicated single-value change in this bounded search.")
    elif row["status"] == "short":
        print("Stopped early. No causal screen.")


def _show_batch(report):
    def where(hit):
        return f"step {hit['step']} {hit['point']} ({hit['elements']})" if hit else "-"

    case = report["cases"][0]
    print(
        f"KV Retrace | {report['model']} | {report['source']} | reference {report['reference_width']} rows"
    )
    if report["source"] == "recorded":
        print("Selected examples. Only the final step scores four choices.")
        print("Cases (--case):", ", ".join(c["id"] for c in report["cases"]))
    else:
        print("Full-vocabulary greedy decisions. Answer correctness ungraded.")
    print(f"{case['id']} | first observed differences | counts in parentheses | - = none observed")
    for run in case["runs"]:
        s = run["summary"]
        last = run["steps"][-1]
        if case["gold"] is not None:
            options = {x["id"]: case["options"][x["label"]] for x in last["scores"]}
            result = f"{options[last['reference']]} -> {options[last['observed']]} (gold {options[case['gold']]})"
        else:
            result = f"token ID {last['reference']} -> {last['observed']} ({run['stop']})"
        print(
            f"{run['width']:>3} rows | forward {where(s['first_forward'])} | "
            f"KV {where(s['first_kv'])} | score step {s['first_score'] or '-'} | "
            f"choice step {s['first_choice'] or '-'} | {result}"
        )
    if len(report["cases"]) > 1:
        print("Showing the first case. HTML and JSON include all selected cases.")


def _panel(args):
    options = dict(window=args.window, margin=args.margin)
    if args.input is None:
        if args.restore_after != 14:
            raise ValueError("The recorded panel restores after step 14")
        report = recorded_panel(**options)
    elif str(args.input) == "-":
        report = audit_panel(_records(sys.stdin), restore_after=args.restore_after, **options)
    else:
        with args.input.open(encoding="utf-8-sig") as stream:
            report = audit_panel(_records(stream), restore_after=args.restore_after, **options)
    n = report["matched"]["n"]
    print(f"KV Retrace | {report['source']} | window {args.window}")
    print(
        f"Eligible at both widths: {report['both_eligible_prompts']} / {report['n_prompts']} prompts"
    )
    print(
        f"Clean sequences changed by head switch: {report['clean_changed']} / {report['identity_checked']} checked"
    )
    if n:
        grid = report["matched"]
        print(f"Token disagreements / {n} pairs (clean then disturbed, B=BF16, F=FP32 head)")
        print("  ".join(f"{k}={grid[k]}" for k in ("BB", "BF", "FB", "FF")))
        for k, name in (("FF", "Both heads"), ("BF", "Fixed BF16 reference")):
            print(f"{name} vs BB: {100 * (grid[k] - grid['BB']) / n:+.2f} pp")
        for key, obs in report["observations"].items():
            print(f"{key} missed by window: {obs['missed']} / {grid[key]}")
            for metric in ("same_step", "one_step_ahead"):
                v = obs[metric]
                print(f"  {metric}: {v['hits']} hits / {v['events']} events, {v['alerts']} alerts")
    else:
        print("No jointly eligible prompts. Comparison unavailable.")
    if args.json:
        _write(args.json, json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    if args.html:
        _write(args.html, render_panel_html(report))
    return 0 if n else 3


def _gate(report, mode):
    if not mode:
        return 0
    for name, c in report["models"].items():
        if c["unstable"] or not c["eligible"] or (mode == "loss" and c["scored"] < c["eligible"]):
            print(
                f"Inconclusive for {name}. Check controls, eligible counts and scoring.",
                file=sys.stderr,
            )
            return 3
    key = {"divergence": "diverged", "missed": "missed", "loss": "lost"}[mode]
    return int(report["total"][key] > 0)


def _check_paths(args):
    seen = set()
    for key in ("html", "json", "save_trace"):
        path = getattr(args, key, None)
        if path is None:
            continue
        if path.exists() or path.is_symlink() or path.resolve() in seen:
            raise ValueError(f"Choose a new file for --{key.replace('_', '-')}: {path}")
        if not path.parent.is_dir():
            raise ValueError(f"Output folder does not exist: {path.parent}")
        seen.add(path.resolve())


def _write(path, contents):
    if path is not None:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(contents)
        print(f"Saved {path}")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if getattr(args, "window", 0) < 0:
            raise ValueError("--window must be nonnegative")
        _check_paths(args)
        if args.cmd == "view":
            _write(args.html, render_saved_inspection(args.input))
            return 0
        if args.cmd == "causal":
            return _causal(args)
        if args.cmd == "inspect":
            return _inspect(args)
        if args.cmd == "batch":
            return _batch(args)
        if args.cmd == "panel":
            return _panel(args)
        if args.cmd == "demo":
            report = demo(window=args.window, study=args.study, case=args.case)
        elif args.cmd == "audit":
            if str(args.input) == "-":
                report = audit(_records(sys.stdin), window=args.window)
            else:
                with args.input.open(encoding="utf-8-sig") as f:
                    report = audit(_records(f), window=args.window)
        else:
            prompt = (
                args.prompt
                if args.prompt_file is None
                else args.prompt_file.read_text(encoding="utf-8-sig")
            )
            row = run_probe(
                args.model_path,
                prompt,
                bits=args.bits,
                start=args.start,
                duration=args.duration,
                max_new_tokens=args.max_new_tokens,
                device=args.device,
                model_label=args.label,
                case_id=args.id,
            )
            mode = "Identity" if args.bits == 16 else f"INT{args.bits} simulation"
            report = audit(
                [row],
                window=args.window,
                source=f"{mode} | start {args.start} | duration {args.duration}",
            )
            report["probe"] = {
                k: getattr(args, k)
                for k in ("bits", "start", "duration", "max_new_tokens", "device")
            }
            _write(args.save_trace, json.dumps(row) + "\n")
        _show(report)
        if args.json:
            _write(args.json, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if args.html:
            _write(args.html, render_html(report))
        return _gate(report, args.fail_on)
    except ImportError as e:
        print(f"Missing probe dependency. Install kvretrace[hf]. {e}", file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"kvretrace: {e}", file=sys.stderr)
    return 2
