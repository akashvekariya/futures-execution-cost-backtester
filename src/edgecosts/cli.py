"""Command line interface: ``edgecosts generate | backtest | walkforward | report``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from edgecosts import __version__
from edgecosts.config import load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def validate(config: ConfigOpt = Path("configs/default.yaml")) -> None:
    """Validate a config file and print its fingerprint."""
    settings = load_settings(config)
    typer.echo(f"{config}: ok (fingerprint {settings.fingerprint()})")
