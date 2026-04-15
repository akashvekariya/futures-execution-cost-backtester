"""Parquet persistence with a manifest that ties data to its config and seed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from edgecosts import __version__
from edgecosts.config import Settings
from edgecosts.market.generator import MarketData

TABLES = ("bars", "rolls", "events", "sessions", "truth")
MANIFEST = "manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_market(market: MarketData, out_dir: str | Path, settings: Settings) -> dict[str, object]:
    """Write every table as parquet plus ``manifest.json``; returns the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    for name in TABLES:
        frame: pd.DataFrame = getattr(market, name)
        path = out / f"{name}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        files[name] = {"rows": len(frame), "sha256": _sha256(path)}
    manifest: dict[str, object] = {
        "edgecosts_version": __version__,
        "seed": settings.seed,
        "config_fingerprint": settings.fingerprint(),
        "n_sessions": settings.market.n_sessions,
        "bar_seconds": settings.session.bar_seconds,
        "files": files,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def load_manifest(data_dir: str | Path) -> dict[str, object]:
    path = Path(data_dir) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"no {MANIFEST} in {data_dir}; run `edgecosts generate` first")
    loaded: dict[str, object] = json.loads(path.read_text())
    return loaded


def load_market(data_dir: str | Path, settings: Settings | None = None) -> MarketData:
    """Load a saved market. If ``settings`` is given, refuse data made from another config."""
    manifest = load_manifest(data_dir)
    if settings is not None and manifest["config_fingerprint"] != settings.fingerprint():
        raise ValueError(
            f"data in {data_dir} was generated from config {manifest['config_fingerprint']}, "
            f"not {settings.fingerprint()}; regenerate it"
        )
    tables = {name: pd.read_parquet(Path(data_dir) / f"{name}.parquet") for name in TABLES}
    return MarketData(**tables)
