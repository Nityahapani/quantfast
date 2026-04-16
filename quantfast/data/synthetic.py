"""
Synthetic OHLCV data generator for testing without network access.
Produces realistic price series using geometric Brownian motion.
"""

import numpy as np
import pandas as pd


def make_ohlcv(
    n: int = 500,
    start: str = "2020-01-01",
    mu: float = 0.08,
    sigma: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic OHLCV data using Geometric Brownian Motion.
    Parameters match typical US equity behaviour.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)

    dt = 1 / 252
    daily_ret = rng.normal(mu * dt, sigma * np.sqrt(dt), n)
    close = 100 * np.cumprod(1 + daily_ret)

    # Intraday spread: High/Low ±0.5–1.5% of close
    spread = rng.uniform(0.005, 0.015, n)
    high = close * (1 + spread)
    low = close * (1 - spread)

    # Open: close[-1] ± gap
    gap = rng.normal(0, 0.003, n)
    open_ = np.roll(close, 1) * (1 + gap)
    open_[0] = close[0]

    volume = rng.integers(1_000_000, 10_000_000, n).astype(float)

    df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )

    return df
