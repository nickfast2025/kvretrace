"""No GPU or additional dependencies required for the upload contract."""

import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from experiments.qwen3_8b.p32.build import build


class KitTests(unittest.TestCase):
    def test_built_kit_works_without_xinference_or_local_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kv_p32.zip"
            build(path)
            proc = subprocess.run(
                [sys.executable, "-B", "-S", str(path), "--help"], cwd=folder, capture_output=True
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with zipfile.ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(json.loads(z.read("model-manifest.json"))["files"]), 12)
            with patch.object(sys, "path", [str(path), *sys.path]), patch.dict(sys.modules):
                for n in (
                    "audit",
                    "causal",
                    "cohort",
                    "panel",
                    "runner",
                    "search",
                    "scan",
                    "confirm",
                    "backend",
                    "preflight",
                ):
                    sys.modules.pop(n, None)
                import runner
                import search

                self.assertEqual(len(runner.PILOT), 4)
                self.assertEqual(len(set(runner.ALL)), 32)
                specs = list(search.selectors(runner.LAYERS))
                self.assertEqual(len(specs), 111)
                self.assertEqual(specs[-1]["cols"], list(range(72)))
                step = 7

                def trial(cols):
                    return dict(
                        spec=dict(cols=cols),
                        n=len(cols),
                        choice=dict(step=step, winner=10),
                        flipped=False,
                        score_hash="score",
                    )

                data = dict(key=runner.PILOT[0], step=step, pair=[10, 11], changed_history=72)
                screen = dict(
                    donor=dict(step=step, winner=11),
                    winner=None,
                    trials=[trial([]), *(trial(t["cols"]) for t in specs), trial([])],
                )
                self.assertEqual(runner.check_screen(data, screen, 36), 0)
                with patch.object(
                    search, "compare", return_value={k: v for k, v in data.items() if k != "key"}
                ):
                    search.replay_refs(None, data, False, lambda *args, **kwargs: None)
                    with self.assertRaisesRegex(ValueError, "baseline drift"):
                        search.replay_refs(
                            None, dict(data, step=12), False, lambda *args, **kwargs: None
                        )
                with self.assertRaisesRegex(ValueError, "missing or reordered"):
                    runner.check_screen(data, screen, 28)
