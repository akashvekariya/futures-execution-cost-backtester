"""Command line interface: ``edgecosts generate | backtest | walkforward | report``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from edgecosts import __version__
from edgecosts.config import Settings, load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

DEFAULT_CONFIG = Path("configs/default.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]
SeedOpt = Annotated[int | None, typer.Option("--seed", help="Override the config seed.")]


def _settings(config: Path, seed: int | None = None) -> Settings:
    settings = load_settings(config)
    return settings if seed is None else settings.model_copy(update={"seed": seed})


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def validate(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Validate a config file and print its fingerprint."""
    settings = load_settings(config)
    typer.echo(f"{config}: ok (fingerprint {settings.fingerprint()})")


@app.command()
def generate(
    config: ConfigOpt = DEFAULT_CONFIG,
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("data/market"),
    seed: SeedOpt = None,
) -> None:
    """Generate the seeded synthetic market and save it as parquet."""
    from edgecosts.market.generator import generate_market
    from edgecosts.market.io import save_market

    settings = _settings(config, seed)
    start = time.perf_counter()
    market = generate_market(settings)
    save_market(market, out, settings)
    bars = market.bars
    typer.echo(
        f"generated {len(bars):,} bars, {settings.market.n_sessions} sessions, "
        f"{bars['contract'].nunique()} contracts, {len(market.events)} event days "
        f"(seed {settings.seed}, config {settings.fingerprint()}) "
        f"in {time.perf_counter() - start:.1f}s -> {out}"
    )
