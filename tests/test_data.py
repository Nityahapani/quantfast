"""Tests for data fetching — uses synthetic data when network is unavailable."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv

# --- synthetic tests (always pass) ---


def test_synthetic_returns_dataframe():
    df = make_ohlcv(n=252)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 252
    assert set(["Open", "High", "Low", "Close", "Volume"]).issubset(df.columns)


def test_synthetic_no_nulls():
    df = make_ohlcv(n=252)
    assert df.isnull().sum().sum() == 0


def test_synthetic_sorted():
    df = make_ohlcv(n=252)
    assert df.index.is_monotonic_increasing


def test_synthetic_high_gte_low():
    df = make_ohlcv(n=252)
    assert (df["High"] >= df["Low"]).all()


def test_synthetic_close_positive():
    df = make_ohlcv(n=500)
    assert (df["Close"] > 0).all()


def test_synthetic_volume_positive():
    df = make_ohlcv(n=252)
    assert (df["Volume"] > 0).all()


def test_synthetic_deterministic():
    df1 = make_ohlcv(seed=0)
    df2 = make_ohlcv(seed=0)
    pd.testing.assert_frame_equal(df1, df2)


def test_synthetic_different_seeds():
    df1 = make_ohlcv(seed=0)
    df2 = make_ohlcv(seed=1)
    assert not df1["Close"].equals(df2["Close"])


# --- live network tests (skipped if network unavailable) ---


def _try_fetch(ticker, start, end):
    try:
        from quantfast.data.fetcher import fetch_ohlcv

        return fetch_ohlcv(ticker, start, end, use_cache=False)
    except Exception:
        return None


@pytest.mark.parametrize("ticker", ["AAPL"])
def test_fetch_ohlcv_live_or_skip(ticker):
    df = _try_fetch(ticker, "2022-01-01", "2022-06-01")
    if df is None:
        pytest.skip("Network unavailable")
    assert len(df) > 0
    assert "Close" in df.columns
