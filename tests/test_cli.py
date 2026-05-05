from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from edgecosts import PROJECT_NAME, __version__
from edgecosts.cli import app
from tests.conftest import CONFIGS

runner = CliRunner()
SMALL = str(CONFIGS / "small.yaml")


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == __version__


def test_help_displays_project_name() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert PROJECT_NAME in result.output


def test_validate() -> None:
    result = runner.invoke(app, ["validate", "--config", SMALL])
    assert result.exit_code == 0, result.output
    assert "fingerprint" in result.output


def test_generate_writes_parquet(tmp_path: Path) -> None:
    out = tmp_path / "market"
    result = runner.invoke(app, ["generate", "--config", SMALL, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "bars.parquet").exists()
    assert (out / "manifest.json").exists()
    assert "15 sessions" in result.output


def test_generate_seed_override_changes_data(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(a)])
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(b), "--seed", "99"])
    assert (a / "bars.parquet").read_bytes() != (b / "bars.parquet").read_bytes()


def test_backtest_runs_every_model(tmp_path: Path) -> None:
    out = tmp_path / "market"
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(out)])
    result = runner.invoke(
        app,
        [
            "backtest",
            "--config",
            SMALL,
            "--data",
            str(out),
            "--strategy",
            "ofi_momentum",
            "--param",
            "entry_z=1.0",
        ],
    )
    assert result.exit_code == 0, result.output
    for label in ("naive", "taker", "taker+latency", "maker", "maker+latency"):
        assert label in result.output
    assert "entry_z=1" in result.output


def test_backtest_rejects_bad_input(tmp_path: Path) -> None:
    out = tmp_path / "market"
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(out)])
    bad_strategy = runner.invoke(
        app, ["backtest", "--config", SMALL, "--data", str(out), "--strategy", "nope"]
    )
    assert bad_strategy.exit_code != 0
    bad_param = runner.invoke(
        app, ["backtest", "--config", SMALL, "--data", str(out), "--param", "entry_z"]
    )
    assert bad_param.exit_code != 0


def test_walkforward_writes_summary(tmp_path: Path) -> None:
    data, results = tmp_path / "market", tmp_path / "results"
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(data)])
    result = runner.invoke(
        app, ["walkforward", "--config", SMALL, "--data", str(data), "--out", str(results)]
    )
    assert result.exit_code == 0, result.output
    assert (results / "summary.json").exists()
    assert "ofi_momentum" in result.output
    dev = runner.invoke(
        app,
        [
            "walkforward",
            "--config",
            SMALL,
            "--data",
            str(data),
            "--out",
            str(results),
            "--seed",
            "8",
        ],
    )
    assert dev.exit_code != 0  # data was generated with seed 7: refuse to mix them


def test_report_command(tmp_path: Path) -> None:
    data, results, docs = tmp_path / "market", tmp_path / "results", tmp_path / "docs"
    runner.invoke(app, ["generate", "--config", SMALL, "--out", str(data)])
    runner.invoke(
        app, ["walkforward", "--config", SMALL, "--data", str(data), "--out", str(results)]
    )
    result = runner.invoke(
        app,
        [
            "report",
            "--config",
            SMALL,
            "--results",
            str(results),
            "--docs",
            str(docs),
            "--readme",
            str(tmp_path / "README.md"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (docs / "report.md").exists()
    assert "ofi_momentum" in result.output
