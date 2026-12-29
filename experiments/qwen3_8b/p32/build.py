"""Build a deterministic upload with the frozen prompts, manifest and audit logic only."""

import argparse
import zipfile
from pathlib import Path


def build(file):
    root = Path(__file__).resolve().parent
    xi = root.parents[1] / "xinference_native"
    items = {
        item.name: item
        for item in (
            root.parents[2] / "LICENSE",
            root.parent / "data" / "model-manifest.json",
            xi / "p2" / "causal.py",
            xi / "p2" / "scan.py",
            *(
                xi / "p31" / name
                for name in ("cohort.py", "panel.py", "audit.py", "search.py", "confirm.py")
            ),
            root / "backend.py",
            root / "runner.py",
            root / "preflight.py",
        )
    }
    with zipfile.ZipFile(file, "x") as z:
        for name, source in items.items():
            z.writestr(
                zipfile.ZipInfo(name),
                source.read_bytes().replace(b"\r\n", b"\n"),
                zipfile.ZIP_DEFLATED,
            )
        z.writestr(zipfile.ZipInfo("__main__.py"), "from runner import main\nmain()\n")
    print(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    build(p.parse_args().file)
