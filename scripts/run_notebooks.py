"""Execute every notebook headless, in order, without writing outputs back.

Committed notebooks stay stripped; their figures land in docs/figures.
Run after `make research` (the notebooks read data/market and data/results).
Pass --save DIR to keep executed copies (for example under data/, which is ignored).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def execute(path: Path, save_dir: Path | None) -> float:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}}
    )
    start = time.perf_counter()
    client.execute()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, save_dir / path.name)
    return time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, default=None, help="directory for executed copies")
    parser.add_argument("names", nargs="*", help="notebook names (default: all)")
    args = parser.parse_args()
    if not (ROOT / "data" / "results" / "summary.json").exists():
        print("data/results missing: run `make research` first", file=sys.stderr)
        return 2
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    if args.names:
        paths = [p for p in paths if p.stem in set(args.names)]
    for path in paths:
        try:
            seconds = execute(path, args.save)
        except CellExecutionError as err:
            print(f"FAILED {path.name}\n{err}", file=sys.stderr)
            return 1
        print(f"ok  {path.name:<34} {seconds:6.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
