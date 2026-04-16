"""
Full tear sheet: multi-panel performance report saved as PNG/PDF.
"""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from .metrics import compute_metrics


def generate_tearsheet(
    result_df: pd.DataFrame, title: str = "QuantFast Tearsheet", save_path: str = "tearsheet.png"
):
    """
    Generates a multi-panel tear sheet:
    Row 1: Equity curve + rolling Sharpe
    Row 2: Drawdown + monthly returns heatmap
    Row 3: Return distribution histogram
    """
    strat = result_df["strategy_return"].fillna(0)
    bnh = result_df["bnh_return"].fillna(0)
    cum = result_df["cumulative"]
    bnh_cum = result_df["bnh_cumulative"]
    m = compute_metrics(result_df)

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

    # ── Panel 1: Equity curve ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(cum.index, cum.values, label="Strategy", linewidth=1.5, color="steelblue")
    ax1.plot(
        bnh_cum.index,
        bnh_cum.values,
        label="Buy & Hold",
        linewidth=1.5,
        linestyle="--",
        color="gray",
        alpha=0.7,
    )
    ax1.set_title("Cumulative Returns")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.set_ylabel("Portfolio Value")

    # Key stats annotation
    stats_text = (
        f"Sharpe: {m['sharpe']:.2f} | CAGR: {m['cagr']*100:.1f}% | "
        f"MaxDD: {m['max_drawdown']*100:.1f}% | Hit: {m['hit_rate']*100:.1f}%"
    )
    ax1.set_xlabel(stats_text, fontsize=9)

    # ── Panel 2: Drawdown ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max.replace(0, np.nan)
    ax2.fill_between(dd.index, dd.values, 0, alpha=0.4, color="red")
    ax2.plot(dd.index, dd.values, color="red", linewidth=0.8)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.3)

    # ── Panel 3: Rolling Sharpe (252-day) ────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    roll_sharpe = strat.rolling(63).mean() / strat.rolling(63).std() * np.sqrt(252)
    ax3.plot(roll_sharpe.index, roll_sharpe.values, color="purple", linewidth=1.0)
    ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax3.set_title("Rolling 63-day Sharpe")
    ax3.grid(alpha=0.3)

    # ── Panel 4: Monthly returns heatmap ─────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    monthly = strat.resample("ME").sum()
    monthly_df = monthly.to_frame("ret")
    monthly_df["year"] = monthly_df.index.year
    monthly_df["month"] = monthly_df.index.month
    if len(monthly_df) > 0:
        pivot = monthly_df.pivot_table(values="ret", index="year", columns="month", aggfunc="sum")
        pivot.columns = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ][: len(pivot.columns)]
        im = ax4.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=-0.1, vmax=0.1)
        ax4.set_xticks(range(len(pivot.columns)))
        ax4.set_xticklabels(pivot.columns, fontsize=7, rotation=45)
        ax4.set_yticks(range(len(pivot.index)))
        ax4.set_yticklabels(pivot.index, fontsize=7)
        ax4.set_title("Monthly Returns")
        plt.colorbar(im, ax=ax4, shrink=0.8)

    # ── Panel 5: Return distribution ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    valid_strat = strat.dropna()
    valid_bnh = bnh.dropna()
    ax5.hist(
        valid_strat.values * 100,
        bins=50,
        alpha=0.6,
        label="Strategy",
        color="steelblue",
        density=True,
    )
    ax5.hist(
        valid_bnh.values * 100, bins=50, alpha=0.4, label="Buy & Hold", color="gray", density=True
    )
    ax5.axvline(0, color="black", linewidth=1)
    ax5.set_title("Daily Return Distribution (%)")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
