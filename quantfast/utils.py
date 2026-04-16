"""
Utility functions: formatting, validation, feature correlation analysis.
"""

import numpy as np
import pandas as pd


def feature_correlation_report(X: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    """
    Returns pairs of highly correlated features (above threshold).
    Useful for pruning redundant features before training.
    """
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = []
    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and val >= threshold:
                pairs.append({"feature_a": row, "feature_b": col, "correlation": val})
    return pd.DataFrame(pairs).sort_values("correlation", ascending=False).reset_index(drop=True)


def drop_correlated_features(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Remove one of each pair of highly correlated features."""
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return X.drop(columns=to_drop)


def format_pct(val: float, decimals: int = 2) -> str:
    return f"{val*100:+.{decimals}f}%"


def format_ratio(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}"


def validate_date_range(start: str, end: str, min_days: int = 252):
    """Raise if date range is too short for meaningful backtesting."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    if (e - s).days < min_days:
        raise ValueError(
            f"Date range {start}→{end} is only {(e-s).days} days. "
            f"Minimum recommended: {min_days} days (1 year)."
        )


def annualise(daily_return_series: pd.Series, periods: int = 252) -> float:
    """Annualise a daily return series."""
    cum = (1 + daily_return_series.fillna(0)).prod()
    n_years = len(daily_return_series) / periods
    return float(cum ** (1 / n_years) - 1) if n_years > 0 else 0.0


def rolling_metric(
    returns: pd.Series, metric: str = "sharpe", window: int = 63, periods: int = 252
) -> pd.Series:
    """Compute rolling metric over a returns series."""
    if metric == "sharpe":
        return returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(periods)
    elif metric == "volatility":
        return returns.rolling(window).std() * np.sqrt(periods)
    elif metric == "cagr":
        return returns.rolling(window).apply(
            lambda r: (1 + r).prod() ** (periods / len(r)) - 1, raw=True
        )
    else:
        raise ValueError(f"Unknown metric: {metric}")
