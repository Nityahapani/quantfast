"""
Advanced validation statistics:
- Deflated Sharpe Ratio (DSR) — adjusts for multiple testing
- Monte Carlo permutation test — tests if edge is real vs noise
- AutoPilot confidence score — single 0-100 score for result quality
"""

import warnings

import numpy as np
import pandas as pd


def deflated_sharpe_ratio(
    sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Deflated Sharpe Ratio (Lopez de Prado & Lewis, 2019).
    Adjusts observed Sharpe for the number of strategy variations tested.

    Parameters
    ----------
    sharpe    : Observed annualised Sharpe ratio
    n_trials  : Number of strategy/model/feature combinations tested
    n_obs     : Number of observations (trading days)
    skewness  : Return distribution skewness (default 0 = normal)
    kurtosis  : Return distribution kurtosis (default 3 = normal)

    Returns
    -------
    float : Probability that the observed Sharpe is genuinely positive
            (0-1, higher = more confident the edge is real)
    """
    from scipy.stats import norm

    if n_trials <= 1 or n_obs <= 1:
        return float("nan")

    # Expected maximum Sharpe from n_trials independent trials
    euler_gamma = 0.5772156649
    e_max_sharpe = (1 - euler_gamma) * norm.ppf(1 - 1 / n_trials) + euler_gamma * norm.ppf(
        1 - 1 / (n_trials * np.e)
    )

    # Adjusted Sharpe accounting for non-normality
    sharpe_adj = (
        sharpe
        * (1 - skewness * sharpe / np.sqrt(n_obs) + (kurtosis - 1) / 4 * sharpe**2 / n_obs) ** 0.5
    )

    # DSR = probability that adjusted Sharpe > expected max from noise
    dsr = norm.cdf(
        (sharpe_adj - e_max_sharpe)
        * np.sqrt(n_obs - 1)
        / np.sqrt(1 - skewness * sharpe_adj + (kurtosis - 1) / 4 * sharpe_adj**2)
    )

    return float(np.clip(dsr, 0.0, 1.0))


def block_permutation_test(
    strategy_returns: pd.Series,
    n_permutations: int = 1000,
    block_size: int = 5,
    metric: str = "sharpe",
    seed: int = 42,
) -> dict:
    """
    Block permutation test — shuffles blocks of consecutive days.
    Preserves short-term autocorrelation structure in financial returns.
    More statistically correct than individual-day permutation for time series.

    Parameters
    ----------
    block_size : Number of consecutive days per block (default 5 = 1 trading week)
    """
    rng = np.random.default_rng(seed)
    returns = strategy_returns.dropna().values
    n = len(returns)
    blocks = [returns[i : i + block_size] for i in range(0, n, block_size)]

    def compute_metric(r):
        if len(r) == 0 or r.std() == 0:
            return 0.0
        if metric == "sharpe":
            return float(r.mean() / r.std() * np.sqrt(252))
        elif metric == "cagr":
            return float((1 + r).prod() ** (252 / len(r)) - 1)
        elif metric == "sortino":
            down = r[r < 0]
            return float(r.mean() / down.std() * np.sqrt(252)) if len(down) > 0 else 0.0
        return 0.0

    observed = compute_metric(returns)
    null_distribution = []

    for _ in range(n_permutations):
        shuffled_blocks = rng.permutation(len(blocks))
        shuffled = np.concatenate([blocks[i] for i in shuffled_blocks])[:n]
        null_distribution.append(compute_metric(shuffled))

    null_distribution = np.array(null_distribution)
    p_value = float((null_distribution >= observed).mean())
    percentile = float((observed > null_distribution).mean() * 100)

    return {
        "observed": round(observed, 4),
        "p_value": round(p_value, 4),
        "percentile": round(percentile, 1),
        "significant": p_value < 0.05,
        "null_mean": round(float(null_distribution.mean()), 4),
        "null_std": round(float(null_distribution.std()), 4),
        "block_size": block_size,
        "test_type": "block_permutation",
    }


def monte_carlo_permutation_test(
    strategy_returns: pd.Series,
    n_permutations: int = 1000,
    metric: str = "sharpe",
    seed: int = 42,
) -> dict:
    """
    Monte Carlo permutation test: randomly shuffle returns and recompute metric.
    Tests whether the strategy's metric is statistically above noise.

    Parameters
    ----------
    strategy_returns : pd.Series of daily strategy returns
    n_permutations   : Number of random shuffles to test against
    metric           : "sharpe" | "cagr" | "sortino"
    seed             : Random seed for reproducibility

    Returns
    -------
    dict with keys:
        observed      : Observed metric value
        p_value       : Fraction of permutations that beat observed (lower = better)
        percentile    : Percentile rank of observed vs permutation distribution
        significant   : True if p_value < 0.05
        null_mean     : Mean of permutation distribution
        null_std      : Std of permutation distribution
    """
    rng = np.random.default_rng(seed)
    returns = strategy_returns.dropna().values

    def compute_metric(r):
        if len(r) == 0 or r.std() == 0:
            return 0.0
        if metric == "sharpe":
            return float(r.mean() / r.std() * np.sqrt(252))
        elif metric == "cagr":
            return float((1 + r).prod() ** (252 / len(r)) - 1)
        elif metric == "sortino":
            down = r[r < 0]
            if len(down) == 0 or down.std() == 0:
                return 0.0
            return float(r.mean() / down.std() * np.sqrt(252))
        return 0.0

    observed = compute_metric(returns)
    null_distribution = []

    for _ in range(n_permutations):
        shuffled = rng.permutation(returns)
        null_distribution.append(compute_metric(shuffled))

    null_distribution = np.array(null_distribution)
    p_value = float((null_distribution >= observed).mean())
    percentile = float((observed > null_distribution).mean() * 100)

    return {
        "observed": round(observed, 4),
        "p_value": round(p_value, 4),
        "percentile": round(percentile, 1),
        "significant": p_value < 0.05,
        "null_mean": round(float(null_distribution.mean()), 4),
        "null_std": round(float(null_distribution.std()), 4),
    }


def autopilot_confidence_score(
    sharpe: float,
    pbo: float,
    mean_ic: float,
    fold_sharpe_std: float,
    n_obs: int,
    n_trials: int = 4,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    mc_pvalue: float = None,
) -> dict:
    """
    Single 0-100 confidence score for an AutoPilot result.

    Components:
    - Sharpe quality (0-30 pts): higher and more stable Sharpe = more points
    - IC quality (0-20 pts): higher mean |IC| = more points
    - PBO penalty (0-20 pts): lower overfit probability = more points
    - Sample size (0-15 pts): more observations = more points
    - MC significance (0-15 pts): lower p-value = more points

    Returns
    -------
    dict with score (0-100), grade (A-F), and component breakdown
    """
    # Sharpe quality (0-30)
    sharpe_score = min(30, max(0, sharpe * 15))

    # Fold stability penalty: subtract for high variance across folds
    stability_penalty = min(10, fold_sharpe_std * 5)
    sharpe_score = max(0, sharpe_score - stability_penalty)

    # IC quality (0-20)
    ic_score = min(20, mean_ic * 200)  # IC of 0.10 = 20 pts

    # PBO penalty (0-20): 0% PBO = 20 pts, 100% PBO = 0 pts
    pbo_score = max(0, 20 * (1 - pbo))

    # Sample size (0-15)
    size_score = min(15, n_obs / 100)

    # MC significance (0-15): p_value=0 → 15pts, p_value=0.5 → 0pts
    if mc_pvalue is not None:
        mc_score = max(0, 15 * (1 - 2 * mc_pvalue))
    else:
        mc_score = 7.5  # unknown = half credit

    total = sharpe_score + ic_score + pbo_score + size_score + mc_score
    total = float(np.clip(total, 0, 100))

    if total >= 75:
        grade = "A"
    elif total >= 60:
        grade = "B"
    elif total >= 45:
        grade = "C"
    elif total >= 30:
        grade = "D"
    else:
        grade = "F"

    return {
        "score": round(total, 1),
        "grade": grade,
        "components": {
            "sharpe_quality": round(sharpe_score, 1),
            "ic_quality": round(ic_score, 1),
            "pbo_score": round(pbo_score, 1),
            "sample_size": round(size_score, 1),
            "mc_significance": round(mc_score, 1),
        },
        "interpretation": {
            "A": "High confidence — strong, consistent edge across folds",
            "B": "Good — positive edge, some fold variance",
            "C": "Moderate — edge exists but regime-dependent",
            "D": "Weak — marginal edge, high uncertainty",
            "F": "No evidence of edge — do not trade",
        }[grade],
    }
