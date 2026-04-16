"""
Accuracy-improvement utilities for feature engineering:
- Information Coefficient (IC) calculation
- IC-based feature selection
- Winsorisation (outlier clipping)
- Feature importance stability
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_information_coefficient(
    X: pd.DataFrame, y: pd.Series, method: str = "spearman"
) -> pd.Series:
    """
    Compute Information Coefficient between each feature and the target.

    IC = rank correlation between feature values and forward returns/labels.
    Higher |IC| = more predictive feature.
    Rule of thumb: |IC| > 0.05 is useful, > 0.10 is strong.

    Parameters
    ----------
    X      : Feature DataFrame
    y      : Target series (returns or labels), same index as X
    method : "spearman" (rank-based, robust) or "pearson"

    Returns
    -------
    pd.Series of IC values indexed by feature name
    """
    aligned = X.join(y.rename("__target__")).dropna()
    if len(aligned) < 30:
        return pd.Series(0.0, index=X.columns)

    target = aligned["__target__"]
    features = aligned.drop(columns=["__target__"])
    ics = {}

    for col in features.columns:
        feat = features[col]
        if feat.std() == 0:
            ics[col] = 0.0
            continue
        try:
            if method == "spearman":
                corr, _ = spearmanr(feat, target)
            else:
                corr = feat.corr(target)
            ics[col] = float(corr) if np.isfinite(corr) else 0.0
        except Exception:
            ics[col] = 0.0

    return pd.Series(ics)


def rolling_ic(
    X: pd.DataFrame,
    y: pd.Series,
    window: int = 63,
) -> pd.DataFrame:
    """
    Rolling IC for each feature over a time window.
    Returns a DataFrame (time x features) of rolling IC values.
    Useful for detecting when features become stale or regime-dependent.
    """
    aligned = X.join(y.rename("__target__")).dropna()
    result = pd.DataFrame(index=aligned.index, columns=X.columns, dtype=float)

    for i in range(window, len(aligned)):
        window_data = aligned.iloc[i - window : i]
        target_w = window_data["__target__"]
        for col in X.columns:
            feat_w = window_data[col]
            if feat_w.std() == 0:
                result.loc[aligned.index[i], col] = 0.0
                continue
            try:
                corr, _ = spearmanr(feat_w, target_w)
                result.loc[aligned.index[i], col] = float(corr) if np.isfinite(corr) else 0.0
            except Exception:
                result.loc[aligned.index[i], col] = 0.0

    return result.fillna(0.0)


def select_features_by_ic(
    ic_series: pd.Series,
    threshold: float = 0.02,
) -> list:
    """
    Return feature names where |IC| >= threshold.

    Parameters
    ----------
    ic_series : pd.Series of IC values (from compute_information_coefficient)
    threshold : Minimum |IC| to keep feature

    Returns
    -------
    List of feature names that pass the filter
    """
    return list(ic_series[ic_series.abs() >= threshold].index)


def winsorise(
    X: pd.DataFrame,
    lower_pct: float = 0.01,
    upper_pct: float = 0.99,
) -> pd.DataFrame:
    """
    Clip feature values at lower_pct and upper_pct quantiles.
    Computed column-by-column to handle different feature scales.
    Prevents extreme outliers from dominating tree splits.
    """
    X = X.copy()
    for col in X.columns:
        lo = X[col].quantile(lower_pct)
        hi = X[col].quantile(upper_pct)
        if lo < hi:
            X[col] = X[col].clip(lower=lo, upper=hi)
    return X


def ic_decay(
    X: pd.DataFrame,
    y: pd.Series,
    lags: tuple = (1, 5, 10, 21),
) -> pd.DataFrame:
    """
    Compute IC at different forward lags to assess signal decay.
    A good feature has IC that decays slowly (persistent signal).
    Returns DataFrame with index=lags, columns=features.
    """
    results = {}
    for lag in lags:
        y_shifted = y.shift(-lag + 1) if lag > 1 else y
        ic = compute_information_coefficient(X, y_shifted)
        results[lag] = ic
    return pd.DataFrame(results).T


def backtest_overfitting_probability(fold_sharpes: list) -> float:
    """
    Estimate the Probability of Backtest Overfitting (PBO) from fold Sharpes.
    Simple heuristic: fraction of folds with Sharpe <= 0.
    True PBO requires combinatorial CV (Lopez de Prado 2015).

    Returns float in [0, 1]: higher = more likely overfit.
    """
    if not fold_sharpes:
        return float("nan")
    n_negative = sum(s <= 0 for s in fold_sharpes)
    return n_negative / len(fold_sharpes)
