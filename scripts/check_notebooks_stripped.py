"""Fail if any committed notebook carries outputs or execution counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def dirty_cells(path: Path) -> list[int]:
    nb = json.loads(path.read_text())
    bad = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs") or cell.get("execution_count") is not None:
            bad.append(i)
    return bad


def main(folder: str) -> int:
    failures = 0
    for path in sorted(Path(folder).glob("*.ipynb")):
        bad = dirty_cells(path)
        if bad:
            failures += 1
            print(f"{path}: outputs in cells {bad}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "notebooks"))
