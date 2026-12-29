"""Synthetic P3.2 data, without model weights or a user archive."""

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from kvretrace.causal_archive import load_archive

# Use the protocol producer from this checkout to exercise schema compatibility.
_EXP = Path(__file__).resolve().parents[1] / "experiments"
with (
    patch.object(
        sys,
        "path",
        [str(_EXP / "qwen3_8b" / "p32"), str(_EXP / "xinference_native" / "p31"), *sys.path],
    ),
    patch.dict(sys.modules),
):
    for mod in (
        "runner",
        "audit",
        "backend",
        "cohort",
        "preflight",
        "panel",
        "search",
        "confirm",
        "causal",
        "scan",
    ):
        sys.modules.pop(mod, None)
    import runner
    from scan import selectors


def _fixture():
    env = dict(
        model="Qwen3-8B",
        tf32=False,
        transformers="4.57.3",
        python="3.11",
        cuda="13.0",
        gpu="test",
        torch="test",
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        weights="863b796013d5ea72ecce59eb0e95c4589ea7e04c469a48daccf0824b105a3f1d",
    )
    plan = runner.identity(env, "73187353f73d9ea75a0f53e2d71f353494857b4f9eddfc716adb0ab589348658")
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    single = dict(
        prompt_hash=a,
        params=runner.PARAMS,
        prompt_len=10,
        tokens=112,
        finish="length",
        ids_hash=a,
        kv_hash=a,
        peers=[],
    )

    def four(digest):
        return dict(single, ids_hash=digest, kv_hash=digest, peers=[[digest, digest]] * 3)

    def baseline(k):
        return dict(
            key=k, step=None, status="same", changed_history=0, arms={"1": single, "4": four(a)}
        )

    records = {k: dict(baseline=baseline(k), screen=None) for k in runner.ALL}
    key = runner.ALL[0]
    base = records[key]["baseline"]
    base.update(
        pair=[1, 2],
        step=2,
        status="eligible",
        changed_history=2,
        earliest=dict(step=1, layer=1, part="V", position=0),
    )
    base["arms"]["4"] = four(b)
    one = dict(step=2, winner=1, runner_up=2, ties=2, top_scores=[2.0, 2.0])
    donor = dict(step=2, winner=2, runner_up=1, ties=1, top_scores=[2.0, 1.0])

    def probe(spec):
        hit = spec["cols"] == [1]
        return dict(
            spec=spec,
            flipped=hit,
            n=2 if 1 in spec["cols"] else 0,
            choice=donor if hit else one,
            score_hash=b if hit else a,
        )

    hit = dict(probe(dict(cols=[1], span=[0, 1])), n=1, coord=[1, 0, 0, 1], values=[1.0, 2.0])
    clean = probe(dict(cols=[]))
    ts = [clean, *map(probe, selectors(36)), hit, clean]
    records[key]["screen"] = dict(
        key=key,
        step=2,
        pair=[1, 2],
        labels={"1": "x", "2": "y"},
        donor=donor,
        donor_hash=b,
        trials=ts,
        winner=hit,
    )

    def trial(action):
        swap, rev = action == "swap", action == "reverse"
        return dict(
            action=action,
            width=4 if rev else 1,
            first=2 if swap else 8 if rev else None,
            score_hash=b if swap or rev else a,
            choice=donor if swap or rev else one,
            meta=dict(four(b), ids_hash=c) if rev else dict(single, ids_hash=b) if swap else single,
            donor_token=swap,
            donor_output=swap,
            write=dict(positions=10, transient=int(action != "self"), net=int(swap or rev)),
        )

    primary = dict(
        key=key,
        coord=hit["coord"],
        values=hit["values"],
        replicated=True,
        step=2,
        trials=list(map(trial, ["self", "swap", "undo", "reverse", "swap"])),
    )
    confirms = {key: dict(result=primary, source=runner.digest(records[key]))}
    archive = dict(
        protocol=plan,
        keys=runner.ALL,
        search=records,
        confirm=confirms,
        summary=runner.results(records, confirms, runner.ALL, 36),
    )

    def repeat(mode):
        t = trial("reverse")
        if mode != "reverse":
            t.update(meta=four(b), first=None, action=mode, write=trial(mode)["write"])
        for name in ("width", "donor_token", "donor_output"):
            del t[name]
        return dict(t, exact=True, pair=[3, 4] if mode == "reverse" else None)

    post = dict(
        key=key,
        step=2,
        first=8,
        lag=6,
        coord=list(hit["coord"]),
        controls_ok=True,
        replicated=2,
        passed=True,
        trials=list(map(repeat, ["undo", "reverse", "self", "reverse"])),
    )
    delay = dict(schema="p32-delay-v1", protocol=plan, post_hoc=True, results=[post], passed=True)
    return archive, delay


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / "panel.zip"
        self.delay = Path(tmp.name) / "repeat.json"

    def write(self, data, delay):
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for k, v in data.items():
                z.writestr(k + ".json", runner.encode(v))
        delay.setdefault("source_sha256", hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.delay.write_bytes(runner.encode(delay))

    def test_reverse_observation_needs_both_linked_repeats(self):
        self.write(*_fixture())
        rows, env = load_archive(self.archive)
        self.assertEqual(len(rows), 32)
        self.assertEqual(env["model"], "Qwen3-8B")
        self.assertNotIn("delay", rows[0])
        self.assertEqual(rows[0]["reverse_first"], 8)
        self.assertFalse(rows[0]["full_flip"])
        self.assertTrue(rows[0]["both_donor_outputs"])
        self.assertEqual(rows[0]["words"], ["3f80", "4000"])
        extra, _ = load_archive(self.archive, self.delay)
        self.assertEqual(
            extra[0].pop("delay"),
            dict(first=8, lag=6, pair=[3, 4], repeats=2, controls=2, same_step_logits=True),
        )
        self.assertEqual(rows, extra)

    def test_rejects_inconsistent_evidence(self):
        k = runner.ALL[0]
        for field, value in [
            ("protocol.schema", "other"),
            ("keys", []),
            ("summary.confirmed", 2),
            (f"search.{k}.baseline.changed_history", 9),
            (f"search.{k}.screen.trials.3.choice.ties", 2),
            (f"search.{k}.screen.trials.112.spec.span", [1, 3]),
            (f"confirm.{k}.source", "0" * 64),
            (f"confirm.{k}.result.trials.0.score_hash", "d" * 64),
            (f"confirm.{k}.result.trials.2.meta.ids_hash", "e" * 64),
            (f"confirm.{k}.result.trials.3.write.net", 0),
            ("delay.source_sha256", "d" * 64),
            ("delay.results", []),
            ("delay.results.0.coord.2", 1),
            ("delay.results.0.first", 10),
            ("delay.results.0.trials.1.pair.1", 5),
            ("delay.results.0.trials.2.meta.ids_hash", "d" * 64),
            ("delay.results.0.trials.3.choice.winner", 1),
        ]:
            with self.subTest(field=field):
                data, delay = _fixture()
                tree = json.loads(json.dumps(dict(data, delay=delay)))
                parts = field.split(".")
                node = tree
                for part in parts[:-1]:
                    node = node[int(part) if part.isdigit() else part]
                last = parts[-1]
                node[int(last) if last.isdigit() else last] = value
                delay = tree.pop("delay")
                self.write(tree, delay)
                with self.assertRaises(ValueError):
                    load_archive(self.archive, self.delay)

    def test_invalid_files(self):
        for raw in (b"invalid", b"x" * (8 * 1024**2 + 1)):
            self.archive.write_bytes(raw)
            with self.assertRaises(ValueError):
                load_archive(self.archive)
        self.write(*_fixture())
        with zipfile.ZipFile(self.archive, "a") as z:
            z.writestr("extra.json", b"{}")
        with self.assertRaisesRegex(ValueError, "panel JSON"):
            load_archive(self.archive)
