"""Command line interface: ``edgecosts generate | backtest | walkforward | report``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from edgecosts import PROJECT_NAME, __version__
from edgecosts.config import Settings, load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help=PROJECT_NAME)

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


def _parse_params(raw: list[str]) -> dict[str, float]:
    params: dict[str, float] = {}
    for item in raw:
        key, sep, value = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        params[key.strip()] = float(value)
    return params


@app.command()
def backtest(
    strategy: Annotated[str, typer.Option("--strategy", "-s")] = "ofi_momentum",
    config: ConfigOpt = DEFAULT_CONFIG,
    data: Annotated[Path, typer.Option("--data", "-d")] = Path("data/market"),
    param: Annotated[list[str] | None, typer.Option("--param", "-p", help="key=value")] = None,
    seed: SeedOpt = None,
) -> None:
    """Backtest one strategy configuration under every standard fill model."""
    from edgecosts.backtest.data import load_research_data
    from edgecosts.backtest.engine import run_backtest
    from edgecosts.execution.factory import standard_models
    from edgecosts.strategies import config_id, get_strategy, param_grid

    settings = _settings(config, seed)
    if strategy not in settings.strategies:
        raise typer.BadParameter(f"{strategy!r} is not in the config's strategies")
    params = param_grid(settings.strategies[strategy])[0] | _parse_params(param or [])
    rd = load_research_data(data, settings)
    target = get_strategy(strategy)(rd.bars, params, rd.ctx)
    typer.echo(config_id(strategy, params))
    typer.echo(f"{'model':<15}{'trades':>8}{'edge(t)':>9}{'move(t)':>9}{'sharpe':>8}{'pnl':>12}")
    for label, model in standard_models(settings).items():
        s = run_backtest(rd.view, target, model, settings.contract).summary
        typer.echo(
            f"{label:<15}{s['trades']:>8.0f}{s['edge_ticks']:>9.3f}{s['gross_move_ticks']:>9.3f}"
            f"{s['sharpe_ann']:>8.2f}{s['total_pnl']:>12,.0f}"
        )


RuleOpt = Annotated[Path, typer.Option("--rule", exists=True, dir_okay=False)]
DEFAULT_RULE = Path("docs/decision-rule.md")


@app.command()
def walkforward(
    config: ConfigOpt = DEFAULT_CONFIG,
    data: Annotated[Path, typer.Option("--data", "-d")] = Path("data/market"),
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("data/results"),
    rule: RuleOpt = DEFAULT_RULE,
    seed: SeedOpt = None,
) -> None:
    """Run the pre-registered study: grid x folds x fill models, DSR, PBO, bootstrap, stress."""
    from edgecosts.backtest.data import load_research_data
    from edgecosts.decision import load_rule
    from edgecosts.research.study import run_study, save_study

    settings = _settings(config, seed)
    registered = load_rule(rule)
    if settings.seed != registered.seed:
        typer.echo(
            f"note: seed {settings.seed} is not the pre-registered seed {registered.seed}; "
            "treat this as a development run"
        )
    rd = load_research_data(data, settings)
    study = run_study(rd, registered, log=typer.echo)
    path = save_study(study, out)
    typer.echo(f"study finished in {study.meta['seconds']}s -> {path}")
    for name, st in study.strategies.items():
        ev = st.evidence()
        typer.echo(
            f"{name:<24} gross {ev.gross_edge_ticks:+.3f}t  net {ev.net_edge_ticks:+.3f}t "
            f"[{st.net_ci.low:+.3f}, {st.net_ci.high:+.3f}]  DSR {ev.dsr:.3f}  PBO {ev.pbo:.2f}"
        )


@app.command()
def report(
    config: ConfigOpt = DEFAULT_CONFIG,
    results: Annotated[Path, typer.Option("--results", "-r")] = Path("data/results"),
    rule: RuleOpt = DEFAULT_RULE,
    docs: Annotated[Path, typer.Option("--docs")] = Path("docs"),
    readme: Annotated[Path | None, typer.Option("--readme")] = Path("README.md"),
    data: Annotated[Path | None, typer.Option("--data", "-d", help="unused; for make")] = None,
    seed: SeedOpt = None,
) -> None:
    """Apply the pre-registered rule to saved results; write docs/report.md and figures."""
    from edgecosts.decision import load_rule
    from edgecosts.report.build import build_report

    del data
    settings = _settings(config, seed)
    decisions = build_report(results, settings, load_rule(rule), rule, docs, readme)
    for name, d in decisions.items():
        typer.echo(f"{name:<24} {d.verdict}")
    typer.echo(f"wrote {docs / 'report.md'} and figures in {docs / 'figures'}")
