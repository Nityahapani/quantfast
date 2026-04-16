import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # non-interactive backend for servers


def plot_equity_curve(result_df, title="Equity Curve", save_path=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(result_df.index, result_df["cumulative"], label="Strategy", linewidth=1.5)
    ax.plot(
        result_df.index,
        result_df["bnh_cumulative"],
        label="Buy & Hold",
        linewidth=1.5,
        linestyle="--",
        alpha=0.7,
    )
    ax.set_title(title)
    ax.set_ylabel("Portfolio Value (starting at 1)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_drawdown(result_df, title="Drawdown", save_path=None):
    strat = result_df["strategy_return"].dropna()
    cum = (1 + strat).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max.replace(0, np.nan)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dd.index, dd.values, 0, alpha=0.4, color="red")
    ax.plot(dd.index, dd.values, color="red", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_feature_importance(importance_dict, top_n=20, title="Feature Importance", save_path=None):
    if not importance_dict:
        return None
    sorted_items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names, values = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.35)))
    ax.barh(range(len(names)), values, align="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
