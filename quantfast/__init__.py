"""
QuantFast — Rapid ML backtesting for single stocks using free data.

Quick start (manual):
    from quantfast import Pipeline
    p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01")
    p.add_features(["rsi", "macd", "atr", "volume_zscore", "lagged_returns"])
    p.train(model="xgboost")
    results = p.backtest()
    results.report()

Quick start (one line):
    from quantfast import AutoPilot
    result = AutoPilot("AAPL").run()
    result.report()
"""

from .autopilot import AutoPilot, AutoPilotConfig
from .backtest.overlay import (
    apply_overlay,
    build_overlay_positions,
    compute_baseline_exposure,
)
from .features.crossasset import (
    add_credit_spread,
    add_dollar_index,
    add_market_breadth,
    add_sector_relative_strength,
    add_vix_term_structure,
)
from .features.metalabeling import (
    build_meta_labels,
    get_primary_signal,
    momentum_breakout_signal,
    trend_filter_signal,
    volatility_breakout_signal,
)
from .features.multiframe import (
    add_monthly_momentum,
    add_timeframe_divergence,
    add_weekly_macd,
    add_weekly_momentum,
    add_weekly_rsi,
    add_weekly_volatility,
)
from .features.stock_profile import classify_stock, get_tier_feature_list
from .models import MODEL_REGISTRY
from .pipeline import Pipeline
from .reporting.validation_stats import (
    autopilot_confidence_score,
    block_permutation_test,
    deflated_sharpe_ratio,
    monte_carlo_permutation_test,
)
from .results import BacktestResult
from .utils import drop_correlated_features, feature_correlation_report

__version__ = "0.6.0"
__all__ = [
    "AutoPilot",
    "AutoPilotConfig",
    "Pipeline",
    "BacktestResult",
    "MODEL_REGISTRY",
    "feature_correlation_report",
    "drop_correlated_features",
    "compare",
    "deflated_sharpe_ratio",
    "monte_carlo_permutation_test",
    "autopilot_confidence_score",
    "add_sector_relative_strength",
    "add_weekly_rsi",
    "add_weekly_macd",
]


def compare(pipeline, models, metric="sharpe"):
    """Run the same pipeline across multiple models and return a leaderboard."""
    import pandas as pd

    results = []
    for model_name in models:
        print(f"\n[compare] Running {model_name}...")
        pipeline.train(model=model_name)
        res = pipeline.backtest()
        row = {"model": model_name}
        row.update(res.metrics)
        results.append(row)

    df = pd.DataFrame(results).sort_values(metric, ascending=False).reset_index(drop=True)
    df.index += 1
    print(
        "\n\u2500\u2500 Model Comparison \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
    )
    print(f"  {'Rank':<5} {'Model':<18} {'Sharpe':>8} " f"{'CAGR':>8} {'MaxDD':>9}")
    for i, row in df.iterrows():
        print(
            f"  {i:<5} {row['model']:<18} {row['sharpe']:>8.3f} "
            f"{row['cagr']*100:>7.1f}% {row['max_drawdown']*100:>8.1f}%"
        )
    print(
        "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
        "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
        "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
        "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
        "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
    )
    return df
