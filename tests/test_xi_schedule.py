"""Exercise worker schedule comparisons using already joined, synthetic replies."""

import json
import unittest
from unittest.mock import patch

from kvretrace import inspect_service, render_service_html
from kvretrace.cli import _worker_line
from kvretrace.service import _compare, _schedule_totals


def _reply(
    path=((2, 0), (2, 0), (2, 0)),
    *,
    text="abc",
    kv_step=None,
    finish="stop",
    dtype="torch.bfloat16",
    layers=1,
):
    steps = []
    for i, (batch, row) in enumerate(path, 1):
        kv = [["a" * 32, "b" * 32] for _ in range(layers)]
        if i == kv_step:
            kv[-1][1] = "c" * 32
        steps.append({"batch": batch, "row": row, "kv": kv})
    ids = list(map(ord, text))
    return {
        "text": text,
        "token_ids": ids,
        "prompt_token_ids": [42],
        "finish_reason": finish,
        "cached_tokens": None,
        "xi": {"ids": ids, "steps": steps, "dtype": dtype},
    }


class XinferenceScheduleTests(unittest.TestCase):
    def test_summary_warns_on_serial_drift_and_keeps_each_pair_together(self):
        one = ((1, 0),) * 3
        two = ((2, 0),) * 3
        replies = [
            _reply(one),
            _reply(one, kv_step=2),
            _reply(two, kv_step=1),
            _reply(((1, 0), (2, 1), (3, 2)), text="axc", kv_step=2),
        ]
        with patch("kvretrace.service.ServiceClient.generate", side_effect=replies):
            report = inspect_service(
                "http://localhost:9997/v1",
                "test",
                [{"id": "<unsafe>", "prompt": "private input"}],
                concurrency=(1, 2),
                xi_trace_dir=".",
            )
        self.assertEqual(report["total"]["changed"], 1)
        totals = report["total"]["schedule"]
        self.assertEqual(totals["batch_changed"], 2)
        self.assertEqual(totals["control_drift"], 1)
        self.assertEqual(totals["kv_without_output_change"], 1)
        self.assertEqual(totals["split_unaligned"], 1)
        self.assertEqual(totals["split_aligned"], 0)
        html = render_service_html(report)
        self.assertIn("请先检查基线", html)
        self.assertIn("&lt;unsafe&gt;", html)
        self.assertNotIn("<unsafe>", html)
        self.assertNotIn("private input", html)
        self.assertNotIn("private input", json.dumps(report))
        self.assertNotIn("a" * 32, html)
        self.assertNotIn("axc", html)
        example = html.split('<div class="example">', 1)[1].split("</div></div>", 1)[0]
        self.assertIn("第 2 步 · 第 1 层", example)
        self.assertIn("第 2 个词元", example)
        self.assertIn("第 2 步", example)
        self.assertNotIn("第 1 步", example)
        outputs = report["cases"][0]["waves"][0]["outputs"]
        changed = next(o for o in outputs if o["first_token"])
        line = _worker_line("worker", changed)
        self.assertIn("first batch difference step 2", line)
        self.assertIn("first observed KV step 2 layer 1", line)
        self.assertNotIn("IDs [", line)
        self.assertEqual(len(changed["native"]["schedule"]["segments"]), 2)

    def test_legacy_export_does_not_establish_alignment(self):
        with patch(
            "kvretrace.service.ServiceClient.generate", side_effect=[_reply() for _ in range(4)]
        ):
            report = inspect_service(
                "http://localhost:9997/v1",
                "test",
                [{"id": "a", "prompt": "p"}],
                concurrency=(1, 2),
                xi_trace_dir=".",
            )
        row = report["cases"][0]
        self.assertEqual(report["total"]["schedule"]["aligned"], 2)
        for r in [row["control"], *row["waves"][0]["outputs"]]:
            del r["native"]["schedule"]
        del report["total"]["schedule"]
        self.assertEqual(_schedule_totals(report["cases"])["unknown"], 2)
        self.assertIn("未记录</span> <b>2</b>", render_service_html(report))

    def test_aligned_token_split_is_distinct_from_stop_and_unknown(self):
        base = _reply()
        change = _compare(base, _reply(text="axc"))
        stopped = _compare(base, _reply(((2, 0),), text="a"))
        plain = _compare(base, _reply(), allow_ids=False)
        bad = {"status": "error"}
        row = {
            "control": _compare(base, base),
            "waves": [{"outputs": [change, stopped, plain, bad]}],
        }
        summary = _schedule_totals([row])
        self.assertEqual(summary["aligned"], 2)
        self.assertEqual(summary["split_aligned"], 1)
        self.assertEqual(summary["stop_boundaries"], 1)
        self.assertEqual(summary["unknown"], 1)
        self.assertIn("stop boundary 2", _worker_line("test", stopped))

    def test_same_batch_sizes_in_different_order(self):
        ref = _reply(((2, 0), (4, 0), (2, 0)))
        reply = _reply(((2, 0), (2, 0), (4, 0)))
        result = _compare(ref, reply)
        self.assertEqual(result["status"], "matched")
        schedule = result["native"]["schedule"]
        self.assertEqual(schedule["status"], "batch_changed")
        self.assertEqual(schedule["aligned_steps"], 1)
        self.assertEqual(schedule["first_batch"], {"step": 2, "batches": [4, 2], "rows": [0, 0]})
        self.assertIsNone(schedule["first_row"])
        self.assertIsNone(schedule["first_kv_aligned"])

    def test_row_change_breaks_alignment_even_if_it_recovers_before_kv_drift(self):
        reply = _reply(((2, 0), (2, 1), (2, 0)), kv_step=3)
        native = _compare(_reply(), reply)["native"]
        self.assertEqual(native["first_kv"]["step"], 3)
        schedule = native["schedule"]
        self.assertEqual(schedule["status"], "row_only")
        self.assertEqual(schedule["aligned_steps"], 1)
        self.assertIsNone(schedule["first_batch"])
        self.assertEqual(schedule["first_row"], {"step": 2, "batches": [2, 2], "rows": [0, 1]})
        self.assertIs(schedule["first_kv_aligned"], False)

    def test_early_kv_drift_does_not_hide_later_row_and_batch_changes(self):
        reply = _reply(((2, 0), (2, 1), (4, 3)), kv_step=1)
        native = _compare(_reply(), reply)["native"]
        self.assertEqual(native["first_kv"]["step"], 1)
        schedule = native["schedule"]
        self.assertIs(schedule["first_kv_aligned"], True)
        self.assertEqual(schedule["status"], "batch_changed")
        self.assertEqual(schedule["aligned_steps"], 1)
        self.assertEqual(schedule["first_row"], {"step": 2, "batches": [2, 2], "rows": [0, 1]})
        self.assertEqual(schedule["first_batch"], {"step": 3, "batches": [2, 4], "rows": [0, 3]})

    def test_first_prediction_includes_schedule_and_kv_at_token_split(self):
        reply = _reply(((4, 3), (2, 0), (2, 0)), text="xbc", kv_step=1)
        result = _compare(_reply(), reply)
        self.assertEqual(result["first_token"], 1)
        native = result["native"]
        self.assertEqual(native["shared_steps"], 1)
        self.assertEqual(native["first_kv"]["step"], 1)
        schedule = native["schedule"]
        self.assertEqual(schedule["status"], "batch_changed")
        self.assertEqual(schedule["aligned_steps"], 0)
        for field in ("first_batch", "first_row"):
            self.assertEqual(schedule[field], {"step": 1, "batches": [2, 4], "rows": [0, 3]})
        self.assertIs(schedule["first_kv_aligned"], False)

    def test_ignore_schedule_and_kv_after_first_different_token(self):
        reply = _reply(((2, 0), (2, 0), (4, 3)), text="axc", kv_step=3)
        result = _compare(_reply(), reply)
        self.assertEqual(result["first_token"], 2)
        native = result["native"]
        self.assertEqual(native["shared_steps"], 2)
        self.assertIsNone(native["first_kv"])
        schedule = native["schedule"]
        self.assertEqual(schedule["status"], "aligned")
        self.assertEqual(schedule["aligned_steps"], 2)
        self.assertIsNone(schedule["first_batch"])
        self.assertIsNone(schedule["first_row"])
        self.assertIsNone(schedule["first_kv_aligned"])

    def test_stopped_prefix_has_no_paired_prediction_at_length_difference(self):
        short = _reply(((2, 0), (2, 0)), text="ab")
        long = _reply(((2, 0), (2, 0), (4, 3)), kv_step=3)
        for ref, reply in ((short, long), (long, short)):
            with self.subTest(reference=ref["text"]):
                result = _compare(ref, reply)
                self.assertEqual(result["status"], "changed")
                self.assertEqual(result["first_token"], 3)
                native = result["native"]
                self.assertNotIn("split", native)
                self.assertEqual(native["shared_steps"], 2)
                self.assertEqual(native["schedule"]["status"], "aligned")
                self.assertEqual(native["schedule"]["aligned_steps"], 2)
                self.assertIsNone(native["first_kv"])

    def test_inconclusive_pairs_have_no_schedule_verdict(self):
        for reply, reason in (
            (_reply(((2, 0), (2, 0)), text="ab", finish="length"), "cut_short"),
            (_reply(finish="length"), "finish_mismatch"),
            (_reply(dtype="torch.float32"), "kv_layout_mismatch"),
            (_reply(layers=2), "kv_layout_mismatch"),
        ):
            with self.subTest(reason=reason, layers=len(reply["xi"]["steps"][0]["kv"])):
                result = _compare(_reply(), reply)
                self.assertEqual(result["status"], "inconclusive")
                self.assertEqual(result["reason"], reason)
                self.assertNotIn("schedule", result.get("native", {}))
