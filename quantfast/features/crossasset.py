"""
Cross-asset signals — all sourced from yfinance (free).

Signals:
- Sector ETF relative strength (ticker vs XLK/XLY/XLF etc.)
- Credit spread proxy (HYG vs LQD ratio)
- Dollar index (^DX-Y.NYB)
- Market breadth (SPY vs equal-weight RSP)
- VIX term structure (^VIX vs ^VIX3M)
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Sector ETF map
SECTOR_MAP = {
    "AAPL": "XLK",
    "MSFT": "XLK",
    "GOOGL": "XLK",
    "META": "XLK",
    "AMZN": "XLY",
    "TSLA": "XLY",
    "JPM": "XLF",
    "GS": "XLF",
    "JNJ": "XLV",
    "PFE": "XLV",
    "XOM": "XLE",
    "CVX": "XLE",
}
DEFAULT_SECTOR_ETF = "SPY"


def _safe_fetch(ticker: str, start: str, end: str) -> pd.Series:
    """Fetch close prices safely, return empty Series on failure."""
    try:
        import yfinance as yf

        obj = yf.Ticker(ticker)
        df = obj.history(start=start, end=end, auto_adjust=True)
        if df.empty:
            return pd.Series(dtype=float)
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df["Close"].sort_index()
    except Exception:
        return pd.Series(dtype=float)


def add_sector_relative_strength(
    df: pd.DataFrame,
    ticker: str,
    start: str,
    end: str,
    period: int = 20,
) -> pd.DataFrame:
    """
    Relative strength of ticker vs its sector ETF.
    RS > 0 = outperforming sector (bullish)
    RS < 0 = underperforming sector (bearish)
    """
    sector_etf = SECTOR_MAP.get(ticker.upper(), DEFAULT_SECTOR_ETF)
    sector_close = _safe_fetch(sector_etf, start, end)
    if sector_close.empty:
        df["sector_rs"] = 0.0
        return df

    sector_close = sector_close.reindex(df.index, method="ffill")
    ticker_ret = df["Close"].pct_change(period)
    sector_ret = sector_close.pct_change(period)
    df["sector_rs"] = ticker_ret - sector_ret
    df["sector_etf"] = sector_etf  # metadata only
    return df


def add_credit_spread(
    df: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Credit spread proxy: HYG (high yield) vs LQD (investment grade) ratio.
    Falling ratio = credit stress = bearish for equities.
    """
    hyg = _safe_fetch("HYG", start, end)
    lqd = _safe_fetch("LQD", start, end)

    if hyg.empty or lqd.empty:
        df["credit_spread"] = 0.0
        return df

    ratio = (hyg / lqd).reindex(df.index, method="ffill")
    df["credit_spread"] = ratio.pct_change(20)  # 20-day change in ratio
    return df


def add_dollar_index(
    df: pd.DataFrame,
    start: str,
    end: str,
    period: int = 10,
) -> pd.DataFrame:
    """
    Dollar index momentum (^DX-Y.NYB via yfinance).
    Strong dollar historically hurts large-cap US tech earnings.
    """
    dxy = _safe_fetch("^DX-Y.NYB", start, end)
    if dxy.empty:
        df["dxy_momentum"] = 0.0
        return df

    dxy = dxy.reindex(df.index, method="ffill")
    df["dxy_momentum"] = dxy.pct_change(period)
    return df


def add_vix_term_structure(
    df: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    VIX term structure: VIX vs VIX3M ratio.
    VIX/VIX3M > 1 = inverted = near-term fear spike (contrarian buy signal).
    VIX/VIX3M < 1 = normal = calm market.
    """
    vix = _safe_fetch("^VIX", start, end)
    vix3m = _safe_fetch("^VIX3M", start, end)

    if vix.empty or vix3m.empty:
        df["vix_term_structure"] = 0.0
        return df

    vix = vix.reindex(df.index, method="ffill")
    vix3m = vix3m.reindex(df.index, method="ffill")
    df["vix_term_structure"] = vix / vix3m.replace(0, np.nan)
    return df


def add_market_breadth(
    df: pd.DataFrame,
    start: str,
    end: str,
    period: int = 20,
) -> pd.DataFrame:
    """
    Market breadth: SPY (cap-weighted) vs RSP (equal-weighted S&P 500).
    SPY > RSP = mega-caps leading = narrow rally = fragile.
    RSP > SPY = broad participation = healthy rally.
    """
    spy = _safe_fetch("SPY", start, end)
    rsp = _safe_fetch("RSP", start, end)

    if spy.empty or rsp.empty:
        df["market_breadth"] = 0.0
        return df

    spy = spy.reindex(df.index, method="ffill")
    rsp = rsp.reindex(df.index, method="ffill")
    spy_ret = spy.pct_change(period)
    rsp_ret = rsp.pct_change(period)
    df["market_breadth"] = rsp_ret - spy_ret  # positive = broad rally
    return df
