"""Turn saved study results into docs/report.md, figures and the README results block."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from edgecosts.config import Settings
from edgecosts.decision import Decision, DecisionRule, StrategyEvidence, decide
from edgecosts.report import figures, tables
from edgecosts.research.study import load_summary

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"

DEVIATIONS = """\
Thresholds, grids, seed, fill-model labels and the validation protocol are exactly as
registered. One code change landed after the rule was committed and before the registered
seed was run (original study commit `85e9e9f`, "fix: maker latency timing and size-aware passive fills"):

- with latency, a resting order could be filled by prints from its own arrival bar that
  happened before it joined the queue; latency now delays the target path for resting
  orders, so only later bars can fill them;
- a print through the order's price filled any size at once; a large order now needs that
  much aggressive volume to reach it.

Both were found on the development seed (1234) because the maker cost curves moved the
wrong way, which is what the curves are for. All development and debugging used that seed;
the registered seed was run once, end to end, for this report. Interpretation note: the
embargo is vacuous in forward-only walk-forward folds (training never follows the test
block) and only bites in the CSCV splits."""

LIMITATIONS = """\
- **The market is synthetic.** Every number here is a property of the generator in
  `docs/data.md`. The point is the method: the same pipeline on real data would need a
  real queue model calibrated to the exchange's book.
- **The maker model is the softest assumption.** Fills come from bar data: queue depletion
  uses a share of the bar's aggressive volume, and a fill is assumed whenever prices trade
  through the order. Results under `maker` move with `touch_volume_share` and
  `queue_cancel_rate`; nothing short of order-book data settles them.
- **Latency below the bar length is approximated** by mixing the quotes of two bars.
  Sub-second effects such as queue races or quote fading are not modelled.
- **No partial fills, a single contract, no funding or margin costs.** Capacity is only
  explored through the order-size curve.
- **The DSR pools all 81 configurations.** Their Sharpe ratios differ for structural
  reasons (trade frequency, costs), which inflates `V[SR]` and so `SR0`. That makes the
  test conservative; it was the registered choice and is kept.
- **PBO measures rank persistence, not profitability.** A family whose configurations all
  lose, in a stable order, scores a low PBO. Read it next to the out-of-sample loss rate."""


@dataclass(frozen=True)
class ReportInputs:
    summary: dict[str, Any]
    selections: pd.DataFrame
    oos: pd.DataFrame
    pbo: pd.DataFrame
    curves: pd.DataFrame
    fill_stats: pd.DataFrame

    @classmethod
    def load(cls, results: Path) -> ReportInputs:
        return cls(
            summary=dict(load_summary(results)),
            selections=pd.read_parquet(results / "walkforward_selections.parquet"),
            oos=pd.read_parquet(results / "oos_session_pnl.parquet"),
            pbo=pd.read_parquet(results / "pbo_splits.parquet"),
            curves=pd.read_parquet(results / "sensitivity.parquet"),
            fill_stats=pd.read_parquet(results / "grid_fill_stats.parquet"),
        )


def rule_provenance(rule_path: Path) -> str:
    """Commit and date that first added the rule file, from git (best effort)."""
    cmd = ["git", "log", "--diff-filter=A", "--format=%h (%ad)", "--date=iso", "--", rule_path.name]
    try:
        out = subprocess.run(
            cmd, cwd=rule_path.parent, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown (git unavailable)"
    return out.splitlines()[-1] if out else "not committed yet"


def decisions_for(summary: dict[str, Any], rule: DecisionRule) -> dict[str, Decision]:
    return {
        name: decide(StrategyEvidence(**st["evidence"]), rule)
        for name, st in summary["strategies"].items()
    }


def write_figures(inputs: ReportInputs, settings: Settings, fig_dir: Path) -> list[Path]:
    s = inputs.summary["strategies"]
    pbo = {name: st["pbo"]["pbo"] for name, st in s.items()}
    return [
        figures.save(
            figures.gross_vs_net({n: st["model_cis"] for n, st in s.items()}),
            fig_dir / "gross_vs_net.png",
        ),
        figures.save(
            figures.oos_equity(inputs.oos, settings.contract.tick_value), fig_dir / "oos_equity.png"
        ),
        figures.save(figures.pbo_logits(inputs.pbo, pbo), fig_dir / "pbo_logits.png"),
        figures.save(figures.cost_sensitivity(inputs.curves), fig_dir / "cost_sensitivity.png"),
    ]


def _header(meta: dict[str, Any], rule: DecisionRule, provenance: str) -> str:
    official = meta["seed"] == rule.seed
    note = (
        ""
        if official
        else (
            f"\n> **Development run**: seed {meta['seed']} is not the pre-registered seed "
            f"{rule.seed}. The verdicts below are not the registered result.\n"
        )
    )
    return (
        "# Results report\n\n"
        f"Generated by `edgecosts report` (seed {meta['seed']}, config "
        f"`{meta['config_fingerprint']}`, {meta['n_sessions']} sessions, "
        f"{meta['n_trials']} configurations, study run in {meta['seconds']} s).\n\n"
        f"This report uses version {meta['rule_version']} of the decision rule in "
        "`docs/decision-rule.md`. The thresholds come directly from that file.\n\n"
        f"First appearance in this checkout's Git history: `{provenance}`. "
        "For an archive import, this identifies the snapshot only.\n" + note
    )


def render_report(inputs: ReportInputs, rule: DecisionRule, provenance: str) -> str:
    s = inputs.summary
    dec = decisions_for(s, rule)
    parts = [
        _header(s["meta"], rule, provenance),
        "## Decision\n\n" + tables.decision_table(s, dec) + "\n\n" + tables.rule_summary(rule),
        "## Gross vs net edge by fill model\n\nOut-of-sample trades of the walk-forward "
        "choices (selected under each strategy's primary model), edge per trade in ticks "
        "per contract with 95% session-bootstrap intervals. One tick is one index point, "
        "about 2 bp. The `naive` column re-prices these same trades at the mid with no "
        "costs; the rule's gross evidence comes from a separate walk-forward that also "
        "*selects* under the naive model, which is why its numbers differ.\n\n"
        + tables.gross_net_table(s)
        + "\n\n![Gross vs net edge](figures/gross_vs_net.png)",
        "## Walk-forward\n\nSix expanding folds; in each, the configuration with the best "
        "training Sharpe under the primary model is judged on the next block only.\n\n"
        + tables.walkforward_table(s, inputs.selections)
        + "\n\n![Out-of-sample equity](figures/oos_equity.png)",
        "## Deflated Sharpe and overfitting\n\nSharpe ratios are per session. `SR0` is the "
        "Sharpe the best of the 81 configurations would reach by luck alone; the DSR is the "
        "probability that the true Sharpe beats it. PBO comes from CSCV over each "
        "strategy's 27 configurations.\n\n"
        + tables.overfitting_table(s)
        + "\n\n![CSCV logits](figures/pbo_logits.png)",
        "## Stress and cost sensitivity\n\nNet edge per trade (ticks) of the walk-forward "
        "choices; the stressed column re-runs them with fees x1.5 and latency x2. "
        "Breakevens come from the cost curves of each strategy's most-chosen configuration "
        "on out-of-sample sessions.\n\n"
        + tables.stress_table(s, inputs.curves)
        + "\n\n![Cost sensitivity](figures/cost_sensitivity.png)",
        "## Maker execution diagnostics\n\nHow the queue model treated the most-chosen "
        "configurations under `maker+latency`. Orders re-join the touch when it moves away, "
        "so almost all of them fill eventually: the cost of passive execution shows up as "
        "adverse selection and drift while chasing, not as missed trades. Compare the "
        "`maker` and `naive` columns above to see how much of the saved spread it eats.\n\n"
        + tables.maker_table(inputs.fill_stats, s),
        "## Rule checks\n\n" + tables.checks_table(dec),
        "## Limitations\n\n" + LIMITATIONS,
        "## Deviations from the pre-registration\n\n" + DEVIATIONS,
    ]
    return "\n\n".join(parts) + "\n"


def render_readme_block(inputs: ReportInputs, rule: DecisionRule) -> str:
    s = inputs.summary
    dec = decisions_for(s, rule)
    return (
        f"{README_START}\n"
        f"_Seed {s['meta']['seed']}, {s['meta']['n_sessions']} sessions, "
        f"{s['meta']['n_trials']} configurations. Generated by `make report`; full detail "
        "in [docs/report.md](docs/report.md)._\n\n"
        + tables.decision_table(s, dec)
        + "\n\nOut-of-sample edge per trade in ticks (95% CI), by fill model:\n\n"
        + tables.gross_net_table(s)
        + "\n\n![Gross vs net edge](docs/figures/gross_vs_net.png)\n"
        f"{README_END}"
    )


def update_readme(readme: Path, block: str) -> bool:
    """Replace the results block between the markers; returns False if markers are missing."""
    if not readme.exists():
        return False
    text = readme.read_text()
    pattern = re.compile(re.escape(README_START) + ".*?" + re.escape(README_END), re.DOTALL)
    if not pattern.search(text):
        return False
    readme.write_text(pattern.sub(lambda _: block, text))
    return True


def build_report(
    results: Path,
    settings: Settings,
    rule: DecisionRule,
    rule_path: Path,
    docs: Path,
    readme: Path | None,
) -> dict[str, Decision]:
    inputs = ReportInputs.load(results)
    write_figures(inputs, settings, docs / "figures")
    (docs / "report.md").write_text(render_report(inputs, rule, rule_provenance(rule_path)))
    if readme is not None:
        update_readme(readme, render_readme_block(inputs, rule))
    return decisions_for(inputs.summary, rule)
