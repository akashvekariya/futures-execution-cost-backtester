"""Golden-file helper: compare a JSON summary with a committed reference.

Regenerate references deliberately with ``UPDATE_GOLDEN=1 uv run pytest``.
Floats compare with a small relative tolerance so that last-bit differences
between platforms (libm, BLAS) do not fail CI, while any real change does.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

GOLDEN_DIR = Path(__file__).parent / "golden"
REL_TOL = 1e-7


def _compare(path: str, expected: Any, actual: Any) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        errors = []
        if set(expected) != set(actual):
            errors.append(f"{path}: keys {sorted(expected)} != {sorted(actual)}")
        for key in set(expected) & set(actual):
            errors += _compare(f"{path}.{key}", expected[key], actual[key])
        return errors
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(expected)} != {len(actual)}"]
        out: list[str] = []
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            out += _compare(f"{path}[{i}]", e, a)
        return out
    if isinstance(expected, float) or isinstance(actual, float):
        ok = math.isclose(float(expected), float(actual), rel_tol=REL_TOL, abs_tol=1e-12)
        return [] if ok else [f"{path}: {expected!r} != {actual!r}"]
    return [] if expected == actual else [f"{path}: {expected!r} != {actual!r}"]


def check_golden(name: str, payload: dict[str, Any]) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    normalised = json.loads(json.dumps(payload))
    if os.environ.get("UPDATE_GOLDEN") == "1":
        path.write_text(json.dumps(normalised, indent=2, sort_keys=True) + "\n")
        return
    if not path.exists():
        raise AssertionError(f"missing golden file {path}; run with UPDATE_GOLDEN=1 once")
    errors = _compare(name, json.loads(path.read_text()), normalised)
    assert not errors, "golden mismatch:\n" + "\n".join(errors[:20])
