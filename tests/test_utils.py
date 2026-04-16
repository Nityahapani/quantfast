"""Tests for utility functions."""

import numpy as np
import pandas as pd
import pytest

from quantfast.utils import (
    annualise,
    drop_correlated_features,
    feature_correlation_report,
    rolling_metric,
    validate_date_range,
)


@pytest.fixture(scope="module")
def corr_df():
    np.random.seed(42)
    base = np.random.randn(300)
    return pd.DataFrame(
        {
            "a": base,
            "b": base * 0.99 + np.random.randn(300) * 0.01,  # highly correlated with a
            "c": np.random.randn(300),  # uncorrelated
            "d": np.random.randn(300),
        }
    )


def test_correlation_report_finds_high_corr(corr_df):
    report = feature_correlation_report(corr_df, threshold=0.90)
    assert len(report) > 0
    assert "a" in report["feature_a"].values or "a" in report["feature_b"].values


def test_correlation_report_columns(corr_df):
    report = feature_correlation_report(corr_df, threshold=0.50)
    assert set(["feature_a", "feature_b", "correlation"]).issubset(report.columns)


def test_correlation_report_sorted_descending(corr_df):
    report = feature_correlation_report(corr_df, threshold=0.0)
    if len(report) > 1:
        assert report["correlation"].iloc[0] >= report["correlation"].iloc[-1]


def test_drop_correlated_removes_redundant(corr_df):
    reduced = drop_correlated_features(corr_df, threshold=0.90)
    assert "a" in reduced.columns or "b" in reduced.columns
    assert not ("a" in reduced.columns and "b" in reduced.columns)


def test_drop_correlated_keeps_uncorrelated(corr_df):
    reduced = drop_correlated_features(corr_df, threshold=0.90)
    assert "c" in reduced.columns
    assert "d" in reduced.columns


def test_validate_date_range_ok():
    validate_date_range("2019-01-01", "2022-01-01")  # Should not raise


def test_validate_date_range_too_short():
    with pytest.raises(ValueError):
        validate_date_range("2022-01-01", "2022-06-01", min_days=365)


def test_annualise_positive_drift():
    np.random.seed(0)
    returns = pd.Series(np.random.randn(252) * 0.01 + 0.001)
    ann = annualise(returns)
    assert np.isfinite(ann)


def test_rolling_metric_sharpe_length():
    np.random.seed(0)
    returns = pd.Series(np.random.randn(500) * 0.01)
    roll = rolling_metric(returns, metric="sharpe", window=63)
    assert len(roll) == len(returns)


def test_rolling_metric_volatility_nonnegative():
    np.random.seed(0)
    returns = pd.Series(np.random.randn(500) * 0.01)
    roll = rolling_metric(returns, metric="volatility", window=21)
    assert (roll.dropna() >= 0).all()


def test_rolling_metric_unknown_raises():
    returns = pd.Series(np.random.randn(100) * 0.01)
    with pytest.raises(ValueError):
        rolling_metric(returns, metric="not_a_metric")
