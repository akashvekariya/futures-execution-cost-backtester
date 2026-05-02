"""Static matplotlib figures for the README and the report.

One quiet style: thin marks, hairline recessive grid, text in neutral inks,
categorical hues in a fixed, colour-vision-checked order. Every figure with
two or more series has a legend or axis labels, so colour never carries
identity alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_ORDER = ("naive", "taker", "taker+latency", "maker", "maker+latency")
STRATEGY_LABEL = {
    "ofi_momentum": "OFI momentum",
    "opening_range_breakout": "Opening-range breakout",
    "vwap_reversion": "VWAP reversion",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
        }
    )


def save(fig: Figure, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _zero_line(ax: Axes, vertical: bool = False) -> None:
    (ax.axvline if vertical else ax.axhline)(0.0, color=TEXT_2, linewidth=0.9, zorder=1)


def gross_vs_net(model_cis: dict[str, dict[str, dict[str, float]]]) -> Figure:
    """Out-of-sample edge per trade by fill model, one panel per strategy, 95% CIs."""
    apply_style()
    names = list(model_cis)
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.2), sharex=False)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        cis = model_cis[name]
        y = np.arange(len(MODEL_ORDER))[::-1]
        for yi, label, color in zip(y, MODEL_ORDER, SERIES, strict=True):
            c = cis[label]
            ax.barh(yi, c["mean"], height=0.55, color=color, zorder=2)
            ax.plot([c["low"], c["high"]], [yi, yi], color=TEXT, linewidth=1.2, zorder=3)
        ax.set_yticks(y, MODEL_ORDER)
        ax.grid(axis="y", visible=False)
        _zero_line(ax, vertical=True)
        ax.set_title(STRATEGY_LABEL.get(name, name), loc="left")
        ax.set_xlabel("edge per trade, ticks (OOS, 95% CI)")
    fig.suptitle(
        "Gross edge vs net edge by fill model", x=0.01, ha="left", color=TEXT, fontweight="bold"
    )
    fig.tight_layout()
    return fig


def _sensitivity_axis(ax: Axes, dim: str, values: np.ndarray) -> None:
    """Log axes with readable ticks; latency 0 is drawn at 1 ms and labelled 0."""
    if dim == "fee_multiplier":
        ax.set_xlabel("fee multiplier (x base)")
        return
    ax.set_xscale("log")
    ticks = np.unique(values)
    ax.set_xticks(np.where(ticks <= 0, 1.0, ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("latency, ms" if dim == "latency_ms" else "order size, contracts")


def cost_sensitivity(curves: pd.DataFrame) -> Figure:
    """Net edge per trade against fees, latency and order size, for each strategy."""
    apply_style()
    dims = ("fee_multiplier", "latency_ms", "order_size")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4))
    strategies = list(dict.fromkeys(curves["strategy"]))
    for ax, dim in zip(axes, dims, strict=True):
        sub = curves[curves["dimension"] == dim]
        for color, name in zip(SERIES, strategies, strict=False):
            for execution, style in (("taker", "-"), ("maker", "--")):
                c = sub[(sub["strategy"] == name) & (sub["execution"] == execution)]
                c = c.sort_values("value")
                x = c["value"].to_numpy(dtype=float)
                x = np.where(x <= 0, 1.0, x) if dim != "fee_multiplier" else x
                ax.plot(
                    x,
                    c["edge_ticks"],
                    style,
                    color=color,
                    label=f"{STRATEGY_LABEL.get(name, name)} ({execution})",
                )
        _sensitivity_axis(ax, dim, sub["value"].to_numpy(dtype=float))
        _zero_line(ax)
    axes[0].set_ylabel("net edge per trade, ticks")
    axes[0].set_title("Net edge as costs rise", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig


def oos_equity(oos: pd.DataFrame, tick_value: float) -> Figure:
    """Cumulative out-of-sample P&L in ticks per contract: gross vs net, per strategy."""
    apply_style()
    names = list(dict.fromkeys(oos["strategy"]))
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.0), sharey=False)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        for color, kind, label in (
            (SERIES[0], "gross", "gross (naive fills)"),
            (SERIES[1], "net", "net (primary model)"),
        ):
            s = oos[(oos["strategy"] == name) & (oos["kind"] == kind)].sort_values("session")
            ax.plot(s["session"], s["pnl"].cumsum() / tick_value, color=color, label=label)
        _zero_line(ax)
        ax.set_title(STRATEGY_LABEL.get(name, name), loc="left")
        ax.set_xlabel("session")
    np.atleast_1d(axes)[0].set_ylabel("cumulative P&L, ticks per contract")
    np.atleast_1d(axes)[0].legend(loc="upper left")
    fig.tight_layout()
    return fig


def pbo_logits(splits: pd.DataFrame, pbo: dict[str, float]) -> Figure:
    """CSCV logits of the in-sample winner's out-of-sample rank, per strategy."""
    apply_style()
    names = list(dict.fromkeys(splits["strategy"]))
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 2.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        lam = splits.loc[splits["strategy"] == name, "logit"].to_numpy()
        ax.hist(lam, bins=25, color=SERIES[0], rwidth=0.9, zorder=2)
        ax.axvline(0.0, color=TEXT_2, linewidth=0.9)
        ax.set_title(f"{STRATEGY_LABEL.get(name, name)}: PBO {pbo[name]:.2f}", loc="left")
        ax.set_xlabel("logit of OOS rank (left of 0 = overfit)")
    np.atleast_1d(axes)[0].set_ylabel("CSCV splits")
    fig.tight_layout()
    return fig


def intraday_profile(active: pd.DataFrame, tick: float) -> Figure:
    """U-shapes: mean absolute 10 s move, volume and spread by half hour."""
    apply_style()
    a = active.assign(ret=active.groupby("session")["mid"].diff().abs() / tick)
    bucket = a["bar"] // 180
    panels = (
        ("ret", "mean |mid change|, ticks"),
        ("volume", "volume per bar"),
        ("spread", "spread, ticks"),
    )
    a = a.assign(spread=(a["ask"] - a["bid"]) / tick)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 2.9))
    hours = 9.5 + (np.arange(bucket.max() + 1) + 0.5) / 2
    for ax, (col, label) in zip(axes, panels, strict=True):
        ax.plot(
            hours,
            a[col].groupby(bucket).mean().to_numpy(),
            color=SERIES[0],
            marker="o",
            markersize=4,
            markeredgecolor="white",
        )
        ax.set_title(label, loc="left")
        ax.set_xlabel("time of day (hours)")
    fig.tight_layout()
    return fig


def roll_adjustment(
    unadjusted: pd.Series, adjusted: pd.Series, roll_ts: Sequence[object]
) -> Figure:
    """Unadjusted vs back-adjusted continuous mid, with the roll dates marked."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.0, 3.0))
    ax.plot(
        unadjusted.index,
        unadjusted.to_numpy(),
        color=SERIES[1],
        linewidth=1.2,
        label="unadjusted (fake jump at each roll)",
    )
    ax.plot(
        adjusted.index,
        adjusted.to_numpy(),
        color=SERIES[0],
        linewidth=1.2,
        label="back-adjusted (continuous, level is fictional)",
    )
    for ts in roll_ts:
        ax.axvline(ts, color=TEXT_2, linewidth=0.8)  # type: ignore[arg-type]
    ax.set_ylabel("index points")
    ax.set_title("Continuous series across rolls (vertical lines: roll dates)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    return fig


def markout_curves(curves: dict[str, np.ndarray], horizons: np.ndarray) -> Figure:
    """Average markout after a fill, in ticks, by fill type."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for color, (label, values) in zip(SERIES, curves.items(), strict=False):
        ax.plot(
            horizons,
            values,
            color=color,
            label=label,
            marker="o",
            markersize=4,
            markeredgecolor="white",
        )
    _zero_line(ax)
    ax.set_xlabel("bars after the fill (10 s each)")
    ax.set_ylabel("side x (mid - fill price), ticks")
    ax.set_title("Markouts: what a fill is worth afterwards", loc="left")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
