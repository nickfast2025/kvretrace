import unittest

from kvretrace import audit, demo, first_difference


def sample(**fields):
    return {
        "model": "tiny",
        "id": "a",
        "restore_after": 2,
        "base": [1, 2, 3, 4, 5],
        "copy": [1, 2, 3, 4, 5],
        "pulse": [1, 2, 3, 4, 6],
        **fields,
    }


class CoreTests(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(first_difference([0], [0, 1]), 2)
        self.assertEqual(first_difference([0, 1], [0]), 2)
        self.assertIsNone(first_difference([0], [0]))
        self.assertEqual(first_difference([2], [1]), 1)
        c = audit([sample()], window=3)
        self.assertEqual(c["cases"][0]["delay"], 3)
        self.assertEqual(c["total"]["missed"], 0)
        self.assertEqual(audit([sample()], window=2)["total"]["missed"], 1)
        self.assertEqual(audit([sample(pulse=[1, 2, 6])], window=0)["cases"][0]["delay"], 1)

    def test_ineligible(self):
        c = audit([sample(copy=[0]), sample(id="b", pulse=[1, 2]), sample(id="c", pulse=[7, 2, 3])])
        self.assertEqual([row["status"] for row in c["cases"]], ["unstable", "ended", "early"])
        self.assertFalse(any(row["eligible"] for row in c["cases"]))
        self.assertEqual(c["total"]["diverged"], 0)
        self.assertEqual(c["total"]["n"], 3)

    def test_score_and_oracle_are_independent(self):
        r = audit(
            [
                sample(base_ok=False, pulse_ok=True, back=[1, 2, 3, 4, 5], tied=False),
                sample(id="b", base_ok=True, pulse_ok=False, back=[1, 2, 3, 4, 0], tied=True),
                sample(model="second", base_ok=False, pulse_ok=False),
                sample(id="c", base_ok=True, pulse_ok=True),
                sample(id="d"),
            ]
        )
        self.assertEqual(
            [row["outcome"] for row in r["cases"]], ["gain", "loss", "miss", "kept", "unscored"]
        )
        self.assertEqual(r["total"]["back_tested"], 2)
        self.assertEqual(r["total"]["back_restored"], 1)
        self.assertEqual(r["total"]["scored"], 4)
        self.assertEqual(r["total"]["tied"], 1)

    def test_optional_arms(self):
        row = audit([sample(full=[1, 2, 7], pulse=[1, 2, 3, 4, 5], back=[1, 2, 3, 4, 5])])["cases"][
            0
        ]
        self.assertEqual(row["full_first"], 3)
        self.assertIsNone(row["delay"])
        self.assertIsNone(row["back"])

    def test_reject_invalid_data(self):
        for rows in [
            [],
            [0],
            [sample(), sample()],
            [sample(base=[True])],
            [sample(copy=[])],
            [sample(base_ok=True)],
            [sample(model="")],
            [sample(id="x\ny")],
            [sample(restore_after=0)],
            [sample(pulse=[-1])],
            [sample(tied=2)],
            [sample(back=[1, 0, 3])],
            [sample(full=[1, 9, 3])],
            [sample(pulse=[1, 2, 3, 4, 5], base_ok=True, pulse_ok=False)],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit(rows)
        for v in (True, -1, 0.5):
            with self.assertRaises(ValueError):
                audit([sample()], window=v)

    def test_demo_totals(self):
        r = demo(study=True)
        self.assertEqual(
            r["total"],
            dict(
                n=384,
                eligible=208,
                unstable=0,
                early=53,
                ended=123,
                diverged=49,
                tied=32,
                missed=34,
                lost=1,
                gained=1,
                scored=208,
                back_restored=38,
                back_tested=38,
            ),
        )
        self.assertEqual(max(c["delay"] or 0 for c in r["cases"]), 117)
        self.assertEqual(
            [c["delay"] for c in r["cases"] if c["eligible"] and c["outcome"] == "loss"], [10]
        )
        for w, m in [(0, 49), (1, 45), (4, 39), (8, 34), (16, 18), (32, 10), (64, 4), (117, 0)]:
            self.assertEqual(demo(window=w, study=True)["total"]["missed"], m)
