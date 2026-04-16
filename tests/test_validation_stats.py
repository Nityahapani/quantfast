"""Tests for deflated Sharpe, Monte Carlo permutation test, confidence score."""

import numpy as np
import pandas as pd
import pytest

from quantfast.reporting.validation_stats import (
    autopilot_confidence_score,
    deflated_sharpe_ratio,
    monte_carlo_permutation_test,
)


@pytest.fixture
def good_returns():
    np.random.seed(42)
    return pd.Series(np.random.randn(500) * 0.01 + 0.0005)


@pytest.fixture
def bad_returns():
    np.random.seed(0)
    return pd.Series(np.random.randn(300) * 0.01 - 0.001)


# ── Deflated Sharpe Ratio ────────────────────────────────────────────────


def test_dsr_returns_float():
    dsr = deflated_sharpe_ratio(sharpe=1.0, n_trials=10, n_obs=252)
    assert isinstance(dsr, float)


def test_dsr_higher_sharpe_higher_dsr():
    dsr_low = deflated_sharpe_ratio(sharpe=0.3, n_trials=10, n_obs=252)
    dsr_high = deflated_sharpe_ratio(sharpe=1.5, n_trials=10, n_obs=252)
    assert dsr_high > dsr_low


def test_dsr_more_trials_lower_confidence():
    dsr_few = deflated_sharpe_ratio(sharpe=1.0, n_trials=2, n_obs=252)
    dsr_many = deflated_sharpe_ratio(sharpe=1.0, n_trials=100, n_obs=252)
    assert dsr_few > dsr_many


def test_dsr_in_range():
    dsr = deflated_sharpe_ratio(sharpe=0.8, n_trials=5, n_obs=500)
    assert 0.0 <= dsr <= 1.0


def test_dsr_trivial_case():
    dsr = deflated_sharpe_ratio(sharpe=1.0, n_trials=1, n_obs=252)
    assert np.isnan(dsr)


# ── Monte Carlo Permutation Test ──────────────────────────────────────────


def test_mc_returns_dict(good_returns):
    result = monte_carlo_permutation_test(good_returns, n_permutations=100)
    assert isinstance(result, dict)
    required = ["observed", "p_value", "percentile", "significant", "null_mean", "null_std"]
    for k in required:
        assert k in result


def test_mc_pvalue_in_range(good_returns):
    result = monte_carlo_permutation_test(good_returns, n_permutations=200)
    assert 0.0 <= result["p_value"] <= 1.0


def test_mc_percentile_in_range(good_returns):
    result = monte_carlo_permutation_test(good_returns, n_permutations=200)
    assert 0.0 <= result["percentile"] <= 100.0


def test_mc_good_returns_low_pvalue(good_returns):
    """Positive-drift returns should rank above most shuffles."""
    result = monte_carlo_permutation_test(good_returns, n_permutations=500)
    # Positive drift series should beat at least 60% of shuffled permutations
    assert result["percentile"] > 60.0


def test_mc_bad_returns_high_pvalue(bad_returns):
    """Negative returns should have high p-value."""
    result = monte_carlo_permutation_test(bad_returns, n_permutations=500)
    assert result["p_value"] > 0.5


def test_mc_cagr_metric(good_returns):
    result = monte_carlo_permutation_test(good_returns, n_permutations=100, metric="cagr")
    assert np.isfinite(result["observed"])


def test_mc_deterministic(good_returns):
    r1 = monte_carlo_permutation_test(good_returns, n_permutations=100, seed=0)
    r2 = monte_carlo_permutation_test(good_returns, n_permutations=100, seed=0)
    assert r1["p_value"] == r2["p_value"]


# ── AutoPilot Confidence Score ────────────────────────────────────────────


def test_confidence_score_returns_dict():
    result = autopilot_confidence_score(
        sharpe=0.8, pbo=0.2, mean_ic=0.08, fold_sharpe_std=0.3, n_obs=500, n_trials=4
    )
    assert isinstance(result, dict)
    assert "score" in result
    assert "grade" in result
    assert "interpretation" in result
    assert "components" in result


def test_confidence_score_range():
    result = autopilot_confidence_score(
        sharpe=0.8, pbo=0.2, mean_ic=0.08, fold_sharpe_std=0.3, n_obs=500, n_trials=4
    )
    assert 0.0 <= result["score"] <= 100.0


def test_confidence_grade_a_for_strong_result():
    result = autopilot_confidence_score(
        sharpe=2.0,
        pbo=0.0,
        mean_ic=0.15,
        fold_sharpe_std=0.1,
        n_obs=1000,
        n_trials=4,
        mc_pvalue=0.01,
    )
    assert result["grade"] in ("A", "B")


def test_confidence_grade_f_for_weak_result():
    result = autopilot_confidence_score(
        sharpe=-0.5, pbo=1.0, mean_ic=0.0, fold_sharpe_std=2.0, n_obs=100, n_trials=4, mc_pvalue=0.8
    )
    assert result["grade"] in ("D", "F")


def test_confidence_higher_sharpe_higher_score():
    low = autopilot_confidence_score(
        sharpe=0.2, pbo=0.5, mean_ic=0.03, fold_sharpe_std=0.5, n_obs=300, n_trials=4
    )
    high = autopilot_confidence_score(
        sharpe=1.5, pbo=0.1, mean_ic=0.12, fold_sharpe_std=0.2, n_obs=800, n_trials=4
    )
    assert high["score"] > low["score"]
