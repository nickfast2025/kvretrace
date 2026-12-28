"""Command line for offline measurements, user traces and local HF probes."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__, audit, demo, render_html, run_probe
from .panel import audit_panel, recorded_panel
from .panel_view import render_panel_html


def _parser():
    parser = argparse.ArgumentParser(
        prog="kvretrace", description="Audit token drift after KV restoration."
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
        if args.window < 0:
            raise ValueError("--window must be nonnegative")
        _check_paths(args)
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
