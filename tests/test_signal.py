import unittest

from kvretrace import audit, demo, render_html


class SignalTests(unittest.TestCase):
    def test_featured_trace(self):
        first = demo()["cases"][0]
        self.assertEqual((first["restore_after"], first["first"], first["delay"]), (14, 62, 48))
        self.assertEqual(first["peak_step"], 25)
        self.assertTrue(first["back"])
        report = demo(case="rainbow")
        c = report["cases"][0]
        self.assertEqual((c["restore_after"], c["first"], c["delay"]), (12, 31, 19))
        self.assertEqual([p["step"] for p in c["signal"]], list(range(9, 32)))
        self.assertTrue(c["signal"][-1]["flip"])
        self.assertTrue(c["tied"])
        self.assertTrue(c["back"])
        self.assertEqual(c["old_kv_linf"], 0)
        self.assertGreater(c["new_kv_linf"], 0)
        self.assertEqual(c["peak_gap"], max(p["linf"] for p in c["signal"] if p["step"] > 12))
        self.assertEqual(c["first_gap"], c["signal"][4]["linf"])
        self.assertEqual(demo(case="rainbow", window=19)["total"]["missed"], 0)
        self.assertIn("Clean top two tied", render_html(report))

    def test_input_limits(self):
        point = dict(step=2, linf=1, margin=0, flip=False)
        row = dict(
            model="<script>",
            id="x",
            base=[3, 5, 8],
            copy=[3, 5, 8],
            pulse=[3, 5, 6],
            restore_after=1,
            signal=[point, dict(point, step=3, flip=True)],
        )
        report = audit([row])
        self.assertEqual(report["cases"][0]["peak_step"], 2)
        self.assertIn("&lt;script&gt;", render_html(report))
        for bad in [
            {"signal": [dict(point, step=4)]},
            {"signal": [point, point]},
            {"signal": [dict(point, linf=float("inf"))]},
            {"new_kv_linf": float("nan")},
            {"signal": [dict(point, margin=-1)]},
            {"signal": [dict(point, flip=True)]},
            {"signal": [dict(point, step=3)]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit([row | bad])
