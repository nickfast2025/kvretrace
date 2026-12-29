"""Offline checks of the locked P3.1 panel, search order and cache writes."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

P31 = Path(__file__).resolve().parents[1] / "experiments" / "xinference_native" / "p31"
# The scripts use sibling imports and cohort adds p2 to sys.path.
with patch.object(sys, "path", [str(P31), *sys.path]), patch.dict(sys.modules):
    for name in (
        "panel",
        "cohort",
        "search",
        "causal",
        "scan",
        "confirm",
        "audit",
        "report",
        "delayed",
    ):
        sys.modules.pop(name, None)
    import audit
    import cohort
    import confirm
    import delayed
    import panel
    import report
    import search


class PanelTests(unittest.TestCase):
    def test_delayed_subset_is_not_selected_on_lag(self):
        data = dict(
            rows=[
                dict(key=f"k{i}", step=4, reverse_first=step)
                for i, step in enumerate((None, 4, 5, 36, 102))
            ]
        )
        self.assertEqual(delayed.delayed_keys(data), ["k2", "k3", "k4"])
        self.assertEqual(delayed.first_change([2, 3, 4], [2, 3]), 3)
        self.assertIsNone(delayed.first_change([2, 3], [2, 3]))
        self.assertEqual(delayed.first_change([2, 3], [2, 4, 5]), 2)

    def test_report_escapes_fragments_and_distinguishes_id_from_text(self):
        label = report.label({"labels": {"1": " <html>\n"}}, 1)
        self.assertNotIn("<html>", label)
        self.assertIn("␣&lt;html&gt;↵", label)
        self.assertIn("#1", label)

    def test_screen_rejects_new_winner_and_incomplete_schedule(self):
        b = dict(step=3, pair=[42, 81], changed_history=56)

        def record(cols):
            return dict(
                spec=dict(cols=cols),
                n=len(cols),
                choice=dict(winner=42, step=3),
                flipped=False,
                score_hash="x",
            )

        log = [record([])] + [record(x["cols"]) for x in search.selectors()] + [record([])]
        s = dict(trials=log, donor=dict(winner=81, step=3), winner=None)
        self.assertEqual(audit.check_screen(b, s), 0)
        with self.assertRaisesRegex(ValueError, "winner"):
            audit.check_screen(b, dict(s, winner=log[1]))
        del log[11]
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.check_screen(b, s)

    def test_only_select_from_complete_ordered_panel(self):
        self.assertEqual((panel.CAP, panel.SEEDS), (112, 6))
        self.assertEqual(len(set(panel.QUESTIONS.values())), 32)
        digest = panel.plan_hash()
        plan = [dict(plan=panel.PLAN, digest=digest)]
        rows = [dict(key=k, plan=digest, status="same") for k in panel.QUESTIONS]
        rows[3]["status"] = "eligible"
        with patch.object(search, "read", side_effect=[plan, rows]):
            self.assertEqual(search.inputs(P31), [rows[3]])
        for invalid in (rows[:-1], rows[::-1], [dict(rows[0], plan="stale"), *rows[1:]]):
            with patch.object(search, "read", side_effect=[plan, invalid]):
                with self.assertRaisesRegex(ValueError, "incomplete panel"):
                    search.inputs(P31)


class ScheduleTests(unittest.TestCase):
    def test_group_hits_alone_do_not_seed_bisection(self):
        seen = []

        def probe(spec):
            cols = spec["cols"]
            seen.append(tuple(cols))
            return dict(spec=spec, flipped=len(cols) > 1, n=len(cols))

        self.assertIsNone(search.schedule(probe))
        expected = [(j,) for j in range(56)] + [(j, j + 1) for j in range(0, 56, 2)]
        expected.extend([tuple(range(0, 56, 2)), tuple(range(1, 56, 2)), tuple(range(56))])
        self.assertCountEqual(seen, expected)

    def test_bisect_left_first_and_stop_at_first_singleton(self):
        calls = []

        def probe(spec):
            cols = spec["cols"]
            lo, hi = spec.get("span", [0, 5])
            hit = cols in ([2], [4]) and lo <= 3 < hi
            calls.append(dict(spec=spec, n=hi - lo, flipped=hit))
            return calls[-1]

        winner = search.schedule(probe)
        self.assertIs(winner, calls[-1])
        self.assertEqual(winner["n"], 1)
        self.assertEqual(
            [t["spec"] for t in calls[87:]],
            [dict(cols=[2], span=s) for s in ([0, 2], [2, 5], [2, 3], [3, 5], [3, 4])],
        )

    def test_only_six_smallest_hit_columns_when_neither_half_flips(self):
        attempts = []

        def probe(spec):
            col = spec["cols"][0]
            if "span" in spec:
                attempts.append(col)
                return dict(spec=spec, flipped=False)
            return dict(spec=spec, flipped=len(spec["cols"]) == 1, n=57 - col)

        self.assertIsNone(search.schedule(probe))
        self.assertEqual(attempts, [55, 55, 54, 54, 53, 53, 52, 52, 51, 51, 50, 50])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class CompareTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.refs = {
            w: dict(
                prompt=[20, 21, 22],
                params=[0],
                ids=list(range(panel.CAP)),
                meta=dict(finish="length"),
                kv=torch.zeros(4, 2, 3 + panel.CAP, 2, dtype=torch.bfloat16),
            )
            for w in (1, 4)
        }
        self.four = self.refs[4]

    def test_cache_drift_without_output_split(self):
        self.four["kv"][2, 0, 1, 0] = 1
        report = cohort.compare(self.refs)
        self.assertEqual(report["status"], "same")
        self.assertIsNone(report["step"])
        self.assertEqual(report["changed_history"], 1)
        self.assertEqual(report["earliest"], dict(position=1, step=1, layer=2, part="K"))

    def test_short_or_non_length_finish_excluded_even_if_ids_differ(self):
        self.four["ids"][5] = 77
        self.four["meta"]["finish"] = "stop"
        self.assertEqual(cohort.compare(self.refs)["status"], "short")
        self.four["meta"]["finish"] = "length"
        self.four["ids"].pop()
        self.assertEqual(cohort.compare(self.refs)["status"], "short")

    def test_misaligned_inputs_are_rejected(self):
        for key in ("prompt", "params"):
            with self.subTest(key=key), patch.dict(self.four, {key: [42]}):
                with self.assertRaisesRegex(ValueError, "input mismatch"):
                    cohort.compare(self.refs)

    def test_first_prediction_is_not_a_decode_intervention(self):
        self.four["ids"][0] = 12
        self.four["kv"][2, 0, 0, 0] = 1
        row = cohort.compare(self.refs)
        self.assertEqual(row["status"], "prefill")
        self.assertEqual(row["changed_history"], 0)
        self.assertNotIn("earliest", row)

    def test_late_split_uses_only_history_before_current_forward(self):
        self.four["ids"][108:110] = [200, 201]
        # At step 109 with a three-token prompt, position 110 is written by this forward.
        self.four["kv"][0, 1, 110, 0] = 1
        self.assertEqual(cohort.compare(self.refs)["status"], "no_history")
        self.four["kv"][3, 1, 109, 1] = 2
        report = cohort.compare(self.refs)
        self.assertEqual(
            (report["status"], report["step"], report["pair"]), ("eligible", 109, [108, 200])
        )
        self.assertEqual(report["changed_history"], 1)
        self.assertEqual(report["earliest"], dict(position=109, step=108, layer=2, part="V"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class ReplaceTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.a = torch.zeros(4, 2, 6, 3, dtype=torch.bfloat16)
        self.b = self.a.clone()
        self.b[1, 0, 2, 2] = 1
        self.b[1, 1, 0, 1] = 2
        self.b[1, 1, 4, 0] = 3
        self.b[2, 1, 3, 2] = 4
        self.batch = self.a.unsqueeze(1).repeat(1, 4, 1, 1, 1)
        self.batch[:, 1:] = 9
        self.expected = self.batch.clone()

    def replace(self, **spec):
        return search.replace(list(self.batch), self.a, self.b, spec)

    def test_confirmation_patches_only_one_bf16_word_and_can_undo(self):
        coord = (1, 1, 4, 0)
        for action in ("self", "undo", "swap", "reverse"):
            test = self.batch.clone()
            observed = confirm.patch(list(test), self.a, self.b, coord, action)
            self.assertEqual(observed["net"], int(action in {"swap", "reverse"}))
            self.assertEqual(observed["transient"], int(action != "self"))
            self.assertEqual((test != self.batch).sum().item(), observed["net"])
            self.assertTrue(test[:, 1:].equal(self.batch[:, 1:]))
        with self.assertRaisesRegex(ValueError, "footprint"):
            confirm.patch(list(self.batch), self.a, self.a, coord, "swap")

    def test_span_indexes_differences_only_within_selected_column(self):
        result = self.replace(cols=[1], span=[1, 2])
        self.assertEqual(result, (1, [1, 1, 0, 1]))
        self.expected[1, 0, 1, 0, 1] = 2
        self.assertTrue(self.batch.equal(self.expected))

    def test_singleton_column_and_full_columns_leave_peers_untouched(self):
        self.assertEqual(self.replace(cols=[]), (0, None))
        self.assertEqual(self.replace(cols=[2]), (1, [2, 1, 3, 2]))
        self.expected[2, 0] = self.b[2]
        self.assertTrue(self.batch.equal(self.expected))
        self.assertEqual(self.replace(cols=[0, 1]), (3, None))
        self.expected[1, 0] = self.b[1]
        self.assertTrue(self.batch.equal(self.expected))

    def test_bad_columns_and_spans_are_rejected(self):
        for cols in ([-1], [4], [1, 1]):
            with self.subTest(cols=cols), self.assertRaisesRegex(ValueError, "invalid column"):
                self.replace(cols=cols)
        with self.assertRaisesRegex(ValueError, "span requires one column"):
            self.replace(cols=[1, 2], span=[0, 1])
        for span in ([-1, 1], [1, 1], [2, 1], [0, 4]):
            with self.subTest(span=span), self.assertRaisesRegex(ValueError, "outside difference"):
                self.replace(cols=[1], span=span)
        self.assertTrue(self.batch.equal(self.expected))

    def test_bitwise_stale_target_rejected_before_write(self):
        self.batch[1, 0, 0, 0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "stale replay"):
            self.replace(cols=[1])
