"""The full pre-registered study: grid, walk-forward, DSR, PBO, bootstrap, stress, sensitivity."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from edgecosts.backtest.data import ResearchData
from edgecosts.backtest.engine import run_backtest
from edgecosts.decision import DecisionRule, StrategyEvidence
from edgecosts.execution.factory import STANDARD_MODELS, ModelKind, build_fill_model
from edgecosts.research.bootstrap import BootstrapCI, session_bootstrap_mean
from edgecosts.research.dsr import DeflatedSharpe, deflated_sharpe
from edgecosts.research.grid import GridResult, run_grid
from edgecosts.research.pbo import PBOResult, column_sharpe, cscv_pbo
from edgecosts.research.sensitivity import cost_curves
from edgecosts.research.splits import walk_forward_splits
from edgecosts.research.walkforward import WalkForwardResult, walk_forward
from edgecosts.strategies import get_strategy

GROSS = "naive"
Log = Callable[[str], None]


@dataclass(frozen=True)
class StrategyStudy:
    strategy: str
    execution: str
    primary: str
    wf_net: WalkForwardResult
    wf_gross: WalkForwardResult
    dsr_net: DeflatedSharpe
    dsr_gross: DeflatedSharpe
    best_net: str
    best_gross: str
    pbo: PBOResult
    net_ci: BootstrapCI
    gross_ci: BootstrapCI
    stressed_ci: BootstrapCI
    model_cis: dict[str, BootstrapCI]

    def evidence(self) -> StrategyEvidence:
        return StrategyEvidence(
            strategy=self.strategy,
            dsr=self.dsr_net.dsr,
            net_edge_ticks=self.net_ci.mean,
            net_edge_ci_low=self.net_ci.low,
            pbo=self.pbo.pbo,
            fold_hit_rate=self.wf_net.fold_hit_rate,
            stressed_net_edge_ticks=self.stressed_ci.mean,
            gross_edge_ticks=self.gross_ci.mean,
            gross_edge_ci_low=self.gross_ci.low,
            gross_dsr=self.dsr_gross.dsr,
        )


@dataclass(frozen=True)
class Study:
    grid: GridResult
    strategies: dict[str, StrategyStudy]
    sensitivity: pd.DataFrame
    meta: dict[str, object]


def primary_label(execution: str) -> str:
    return f"{execution}+latency"


def _ci(rd: ResearchData, trades: pd.DataFrame, sessions: np.ndarray) -> BootstrapCI:
    b = rd.settings.research.bootstrap
    return session_bootstrap_mean(
        trades, "pnl_ticks", sessions, b.n_resamples, b.confidence, b.seed
    )


def _blocks(wf: WalkForwardResult) -> list[tuple[str, int, int]]:
    """(config_id, first test session, last test session) per fold."""
    sel = wf.selections
    cols = (sel["config_id"].tolist(), sel["test_first"].tolist(), sel["test_last"].tolist())
    return [(str(c), int(a), int(b)) for c, a, b in zip(*cols, strict=True)]


def _oos_trades(grid: GridResult, wf: WalkForwardResult, model: str) -> pd.DataFrame:
    """Trades of the walk-forward choices, under ``model``, inside their test blocks."""
    parts = []
    for cid, first, last in _blocks(wf):
        t = grid.trades_for(model, cid)
        parts.append(t[t["session"].between(first, last)])
    return pd.concat(parts, ignore_index=True)


def _stressed_trades(
    rd: ResearchData,
    wf: WalkForwardResult,
    model_kind: ModelKind,
    rule: DecisionRule,
    params: dict[str, str],
) -> pd.DataFrame:
    k = rule.keep
    model = build_fill_model(
        rd.settings,
        model_kind,
        latency_ms=rule.primary_latency_ms * k.stress_latency_multiplier,
        fee_multiplier=k.stress_fee_multiplier,
    )
    fn = get_strategy(wf.strategy)
    parts = []
    for cid, first, last in _blocks(wf):
        target = fn(rd.bars, json.loads(params[cid]), rd.ctx)
        trades = run_backtest(rd.view, target, model, rd.settings.contract).trades
        parts.append(trades[trades["session"].between(first, last)])
    return pd.concat(parts, ignore_index=True)


def all_trial_sharpes(grid: GridResult, rd: ResearchData, gross: bool) -> np.ndarray:
    """Per-session Sharpe of every configuration in the study (the DSR's N trials)."""
    out = []
    for name, spec in rd.settings.strategies.items():
        model = GROSS if gross else primary_label(spec.execution)
        out.append(column_sharpe(grid.pnl_matrix(model, name).to_numpy()))
    return np.concatenate(out)


def _best(pnl: pd.DataFrame) -> str:
    return str(pnl.columns[int(np.argmax(column_sharpe(pnl.to_numpy())))])


def study_strategy(
    rd: ResearchData,
    grid: GridResult,
    name: str,
    rule: DecisionRule,
    trials: tuple[np.ndarray, np.ndarray],
) -> StrategyStudy:
    s = rd.settings
    wfs = s.research.walkforward
    execution = s.strategies[name].execution
    primary = primary_label(execution)
    net_pnl, gross_pnl = grid.pnl_matrix(primary, name), grid.pnl_matrix(GROSS, name)
    folds = walk_forward_splits(
        len(net_pnl),
        wfs.n_folds,
        wfs.min_train_sessions,
        wfs.purge_sessions,
        wfs.embargo_sessions,
        wfs.scheme,
    )
    trades = grid.trades
    wf_net = walk_forward(name, primary, net_pnl, trades[trades["model"] == primary], folds)
    wf_gross = walk_forward(name, GROSS, gross_pnl, trades[trades["model"] == GROSS], folds)
    sessions = wf_net.oos_sessions
    params = dict(zip(grid.configs["config_id"], grid.configs["params"], strict=True))
    best_net, best_gross = _best(net_pnl), _best(gross_pnl)
    return StrategyStudy(
        strategy=name,
        execution=execution,
        primary=primary,
        wf_net=wf_net,
        wf_gross=wf_gross,
        dsr_net=deflated_sharpe(net_pnl[best_net].to_numpy(), trials[0]),
        dsr_gross=deflated_sharpe(gross_pnl[best_gross].to_numpy(), trials[1]),
        best_net=best_net,
        best_gross=best_gross,
        pbo=cscv_pbo(
            net_pnl.to_numpy(), s.research.pbo_blocks, wfs.purge_sessions, wfs.embargo_sessions
        ),
        net_ci=_ci(rd, wf_net.oos_trades, sessions),
        gross_ci=_ci(rd, wf_gross.oos_trades, sessions),
        stressed_ci=_ci(rd, _stressed_trades(rd, wf_net, execution, rule, params), sessions),
        model_cis={
            label: _ci(rd, _oos_trades(grid, wf_net, label), sessions)
            for label, _, _ in STANDARD_MODELS
        },
    )


def _check_alignment(rd: ResearchData, rule: DecisionRule) -> None:
    if rd.settings.execution.latency_ms != rule.primary_latency_ms:
        raise ValueError("config latency differs from the pre-registered primary latency")


def run_study(rd: ResearchData, rule: DecisionRule, log: Log = print) -> Study:
    _check_alignment(rd, rule)
    t0 = time.perf_counter()
    log(f"grid: {len(rd.settings.strategies)} strategies x 27 configs x 5 fill models")
    grid = run_grid(rd, log=log)
    trials = (all_trial_sharpes(grid, rd, gross=False), all_trial_sharpes(grid, rd, gross=True))
    log("walk-forward, DSR, PBO, bootstrap, stress")
    studies = {n: study_strategy(rd, grid, n, rule, trials) for n in rd.settings.strategies}
    log("cost-sensitivity curves on out-of-sample sessions")
    curves = []
    for name, st in studies.items():
        cid = st.wf_net.modal_config
        params = grid.configs.set_index("config_id").loc[cid, "params"]
        curves.append(
            cost_curves(rd, name, str(params), sessions=st.wf_net.oos_sessions).assign(
                config_id=cid
            )
        )
    meta: dict[str, object] = {
        "seed": rd.settings.seed,
        "config_fingerprint": rd.settings.fingerprint(),
        "rule_version": rule.rule_version,
        "n_sessions": rd.n_sessions,
        "n_trials": int(trials[0].shape[0]),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return Study(grid, studies, pd.concat(curves, ignore_index=True), meta)


def _summary(study: Study) -> dict[str, object]:
    out: dict[str, object] = {"meta": study.meta, "strategies": {}}
    for name, st in study.strategies.items():
        out["strategies"][name] = {  # type: ignore[index]
            "execution": st.execution,
            "primary_model": st.primary,
            "evidence": asdict(st.evidence()),
            "best_config_net": st.best_net,
            "best_config_gross": st.best_gross,
            "modal_config": st.wf_net.modal_config,
            "dsr_net": asdict(st.dsr_net),
            "dsr_gross": asdict(st.dsr_gross),
            "pbo": {
                "pbo": st.pbo.pbo,
                "prob_oos_loss": st.pbo.prob_oos_loss,
                "degradation_slope": st.pbo.degradation_slope,
                "splits": st.pbo.n_splits,
            },
            "net_ci": asdict(st.net_ci),
            "gross_ci": asdict(st.gross_ci),
            "stressed_ci": asdict(st.stressed_ci),
            "model_cis": {k: asdict(v) for k, v in st.model_cis.items()},
            "oos_sharpe_ann_net": float(
                st.wf_net.oos_pnl.mean() / st.wf_net.oos_pnl.std() * np.sqrt(252)
            )
            if st.wf_net.oos_pnl.std() > 0
            else 0.0,
        }
    return out


def save_study(study: Study, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    study.grid.save(out)
    sel, oos, pbo = [], [], []
    for name, st in study.strategies.items():
        for kind, wf in (("net", st.wf_net), ("gross", st.wf_gross)):
            sel.append(wf.selections.assign(strategy=name, kind=kind))
            oos.append(
                wf.oos_pnl.rename_axis("session").reset_index().assign(strategy=name, kind=kind)
            )
        pbo.append(
            pd.DataFrame(
                {
                    "strategy": name,
                    "logit": st.pbo.logits,
                    "is_sharpe": st.pbo.is_sharpe,
                    "oos_sharpe": st.pbo.oos_sharpe,
                }
            )
        )
    pd.concat(sel, ignore_index=True).to_parquet(out / "walkforward_selections.parquet")
    pd.concat(oos, ignore_index=True).to_parquet(out / "oos_session_pnl.parquet")
    pd.concat(pbo, ignore_index=True).to_parquet(out / "pbo_splits.parquet")
    study.sensitivity.to_parquet(out / "sensitivity.parquet")
    path = out / "summary.json"
    path.write_text(json.dumps(_summary(study), indent=2, default=float))
    return path


def load_summary(out_dir: str | Path) -> dict[str, object]:
    path = Path(out_dir) / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"no summary.json in {out_dir}; run `edgecosts walkforward`")
    loaded: dict[str, object] = json.loads(path.read_text())
    return loaded
