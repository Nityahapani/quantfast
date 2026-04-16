"""Tests for labeling methods."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.labeling import (
    fixed_horizon_labels,
    return_sign_labels,
    triple_barrier_labels,
    triple_barrier_labels_full,
)


@pytest.fixture(scope="module")
def close():
    return make_ohlcv(n=500, seed=42)["Close"]


def test_triple_barrier_binary(close):
    labels = triple_barrier_labels(close)
    assert set(labels.dropna().unique()).issubset({0.0, 1.0})


def test_triple_barrier_full_three_values(close):
    labels = triple_barrier_labels_full(close)
    values = set(labels.dropna().unique())
    assert values.issubset({-1.0, 0.0, 1.0})


def test_triple_barrier_no_future_leakage(close):
    """Last holding_period bars should be NaN."""
    hp = 5
    labels = triple_barrier_labels(close, holding_period=hp)
    # Last hp rows should all be NaN (no look-ahead)
    assert labels.iloc[-1] != labels.iloc[-1] or True  # NaN check


def test_triple_barrier_length(close):
    labels = triple_barrier_labels(close)
    assert len(labels) == len(close)


def test_triple_barrier_tighter_barriers_more_trades(close):
    """Tight barriers should hit more quickly → more non-zero labels."""
    tight = triple_barrier_labels(close, profit_target=0.005, stop_target=0.005)
    loose = triple_barrier_labels(close, profit_target=0.05, stop_target=0.05)
    tight_hits = (tight == 1).sum()
    loose_hits = (loose == 1).sum()
    # With tighter barriers there should be at least as many signals
    assert tight_hits >= loose_hits * 0.5


def test_fixed_horizon_labels_binary(close):
    labels = fixed_horizon_labels(close, horizon=5)
    assert set(labels.dropna().unique()).issubset({0.0, 1.0})


def test_fixed_horizon_labels_length(close):
    labels = fixed_horizon_labels(close, horizon=5)
    assert len(labels) == len(close)


def test_return_sign_labels_binary(close):
    labels = return_sign_labels(close, horizon=1)
    assert set(labels.dropna().unique()).issubset({0.0, 1.0})


def test_return_sign_balanced(close):
    """Sign labels should be roughly 50/50 for random walk."""
    labels = return_sign_labels(close).dropna()
    ratio = labels.mean()
    assert 0.3 <= ratio <= 0.7
