"""Markdown tables built from the saved study summary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from edgecosts.decision import Decision, DecisionRule
from edgecosts.report.figures import MODEL_ORDER, STRATEGY_LABEL
from edgecosts.research.sensitivity import breakeven

Summary = Mapping[str, Any]


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def label(name: str) -> str:
    return STRATEGY_LABEL.get(name, name)


def ci_cell(ci: Mapping[str, float]) -> str:
    return f"{ci['mean']:+.2f} [{ci['low']:+.2f}, {ci['high']:+.2f}]"


def why(st: Summary, decision: Decision) -> str:
    ev = st["evidence"]
    if decision.verdict == "KEEP":
        return "passes every pre-registered check"
    keep_failed = [
        k.split(": ", 1)[1] for k, ok in decision.checks.items() if k.startswith("keep") and not ok
    ]
    if decision.verdict == "REWORK":
        return (
            f"real signal before costs (gross edge {ev['gross_edge_ticks']:+.2f} t, CI low "
            f"{ev['gross_edge_ci_low']:+.2f}, gross DSR {ev['gross_dsr']:.2f}), but "
            f"{st['primary_model']} nets {ev['net_edge_ticks']:+.2f} t per trade; "
            f"fails {'; '.join(keep_failed)}"
        )
    rework_failed = [
        k.split(": ", 1)[1]
        for k, ok in decision.checks.items()
        if k.startswith("rework") and not ok
    ]
    return (
        f"no convincing edge before costs: gross edge {ev['gross_edge_ticks']:+.2f} t "
        f"(CI low {ev['gross_edge_ci_low']:+.2f}), gross DSR {ev['gross_dsr']:.2f}; "
        f"fails {'; '.join(rework_failed)}"
    )


def decision_table(summary: Summary, decisions: Mapping[str, Decision]) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        d = decisions[name]
        rows.append([label(name), st["primary_model"], f"**{d.verdict}**", why(st, d)])
    return md_table(["Strategy", "Primary model", "Verdict", "Why"], rows)


def gross_net_table(summary: Summary) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        cis = st["model_cis"]
        rows.append([label(name)] + [ci_cell(cis[m]) for m in MODEL_ORDER])
    return md_table(["Strategy", *MODEL_ORDER], rows)


def walkforward_table(summary: Summary, selections: pd.DataFrame) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        sel = selections[(selections["strategy"] == name) & (selections["kind"] == "net")]
        won = int((sel["test_pnl"] > 0).sum())
        rows.append(
            [
                label(name),
                f"`{st['modal_config'].split('[', 1)[1].rstrip(']')}`",
                f"{sel['config_id'].nunique()}",
                f"{won} / {len(sel)}",
                f"{st['oos_sharpe_ann_net']:+.2f}",
                ci_cell(st["net_ci"]),
                f"{st['net_ci']['n_trades']:,}",
            ]
        )
    header = [
        "Strategy",
        "Most-chosen config",
        "Distinct choices",
        "Folds won",
        "OOS Sharpe (ann.)",
        "OOS net edge, ticks",
        "OOS trades",
    ]
    return md_table(header, rows)


def overfitting_table(summary: Summary) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        dn, dg, pbo = st["dsr_net"], st["dsr_gross"], st["pbo"]
        rows.append(
            [
                label(name),
                f"{dn['sr']:+.3f}",
                f"{dn['sr0']:.3f}",
                f"{dn['dsr']:.3f}",
                f"{dg['sr']:+.3f} / {dg['sr0']:.3f}",
                f"{dg['dsr']:.3f}",
                f"{pbo['pbo']:.2f}",
                f"{pbo['prob_oos_loss']:.2f}",
            ]
        )
    header = [
        "Strategy",
        "Net SR",
        "SR0",
        "DSR",
        "Gross SR / SR0",
        "Gross DSR",
        "PBO",
        "P(OOS loss)",
    ]
    return md_table(header, rows)


def _breakeven_cell(curve: pd.DataFrame, execution: str, dim: str, unit: str) -> str:
    c = curve[(curve["execution"] == execution) & (curve["dimension"] == dim)]
    c = c.sort_values("value")
    if c.empty:
        return "n/a"
    if c["edge_ticks"].iloc[0] <= 0:
        return "already negative"
    value = breakeven(curve, execution, dim)
    return "never (within grid)" if value is None else f"{value:.3g}{unit}"


def stress_table(summary: Summary, curves: pd.DataFrame) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        c = curves[curves["strategy"] == name]
        rows.append(
            [
                label(name),
                f"{st['net_ci']['mean']:+.2f}",
                f"{st['stressed_ci']['mean']:+.2f}",
                _breakeven_cell(c, "taker", "fee_multiplier", "x"),
                _breakeven_cell(c, "maker", "fee_multiplier", "x"),
                _breakeven_cell(c, "maker", "latency_ms", " ms"),
                _breakeven_cell(c, "maker", "order_size", " lots"),
            ]
        )
    header = [
        "Strategy",
        "Net edge",
        "Stressed edge",
        "Taker fee breakeven",
        "Maker fee breakeven",
        "Maker latency breakeven",
        "Maker size breakeven",
    ]
    return md_table(header, rows)


def maker_table(fill_stats: pd.DataFrame, summary: Summary) -> str:
    rows = []
    for name, st in summary["strategies"].items():
        f = fill_stats[
            (fill_stats["config_id"] == st["modal_config"])
            & (fill_stats["model"] == "maker+latency")
        ]
        if f.empty:
            continue
        r = f.iloc[0]
        orders = max(int(r["orders"]), 1)
        rows.append(
            [
                label(name),
                f"{int(r['orders']):,}",
                f"{int(r['passive_fills']) / orders:.0%}",
                f"{int(r['timeouts']):,}",
                f"{int(r['crossed']):,}",
                f"{int(r['cancels']):,}",
                f"{int(r['forced_flatten']):,}",
            ]
        )
    header = [
        "Strategy (most-chosen config)",
        "Passive orders",
        "Filled passively",
        "Timeouts",
        "Exits crossed",
        "Cancels and reprices",
        "Forced flatten",
    ]
    return md_table(header, rows)


def checks_table(decisions: Mapping[str, Decision]) -> str:
    names = list(decisions)
    checks = list(next(iter(decisions.values())).checks)
    rows = [[c] + ["pass" if decisions[n].checks[c] else "fail" for n in names] for c in checks]
    return md_table(["Check", *[label(n) for n in names]], rows)


def rule_summary(rule: DecisionRule) -> str:
    k, r = rule.keep, rule.rework
    return (
        f"KEEP needs DSR >= {k.min_dsr}, OOS net edge CI low > {k.min_net_edge_ci_low_ticks}, "
        f"PBO <= {k.max_pbo}, fold hit rate >= {k.min_fold_hit_rate} and a positive edge with "
        f"fees x{k.stress_fee_multiplier} and latency x{k.stress_latency_multiplier}. "
        f"REWORK needs gross CI low > {r.min_gross_edge_ci_low_ticks} and gross DSR >= "
        f"{r.min_gross_dsr}. Anything else is RETIRE."
    )
