"""
Baseline + Overlay position framework.

Instead of the ML model making binary trade/no-trade decisions,
this framework:

1. Computes a BASELINE exposure (e.g. trend-following, always 0.5 long)
2. Uses the ML model to SCALE that exposure (between min_scale and max_scale)
3. Result: position = baseline × model_scale

Key properties:
- Never goes to zero exposure during strong trends (prevents buy-and-hold gap)
- ML model acts as a refinement layer, not a gatekeeper
- Prevents premature exits that cause underperformance vs passive strategies
- Model uncertainty → reduce to baseline, not to zero
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_baseline_exposure(
    close: pd.Series,
    method: str = "trend",
    trend_window: int = 200,
    min_exposure: float = 0.3,
    max_exposure: float = 1.0,
) -> pd.Series:
    """
    Compute a persistent baseline exposure.

    Parameters
    ----------
    method       : "trend" (MA filter) | "constant" | "momentum" | "risk_parity"
    min_exposure : Floor — never below this even when bearish
    max_exposure : Ceiling — never above this

    Returns
    -------
    pd.Series in [min_exposure, max_exposure]
    """
    if method == "constant":
        return pd.Series(0.5, index=close.index)

    elif method == "trend":
        ma = close.rolling(trend_window, min_periods=trend_window // 2).mean()
        # Smooth transition: use distance from MA as exposure signal
        dist = (close - ma) / ma.replace(0, np.nan)
        # Sigmoid-like mapping: strong uptrend → max, strong downtrend → min
        raw = 0.5 + 0.5 * np.tanh(dist * 10)  # tanh keeps it smooth
        return raw.clip(min_exposure, max_exposure).fillna(0.5)

    elif method == "momentum":
        mom = close.pct_change(63)  # quarterly momentum
        # Positive momentum → higher baseline
        raw = 0.5 + 0.5 * np.tanh(mom * 5)
        return raw.clip(min_exposure, max_exposure).fillna(0.5)

    elif method == "risk_parity":
        # Baseline inversely proportional to recent volatility
        log_ret = np.log(close / close.shift(1))
        vol = log_ret.rolling(21).std() * np.sqrt(252)
        target_vol = 0.15
        raw = (target_vol / vol.replace(0, np.nan)).clip(min_exposure, max_exposure)
        return raw.fillna(0.5)

    else:
        raise ValueError(f"Unknown baseline method: {method}")


def apply_overlay(
    baseline: pd.Series,
    model_signal: pd.Series,
    min_scale: float = 0.0,
    max_scale: float = 2.0,
    signal_threshold: float = 0.5,
) -> pd.Series:
    """
    Scale baseline exposure by ML model signal.

    model_signal is the raw model probability (0-1).
    When signal > signal_threshold: scale up (bullish confirmation)
    When signal < signal_threshold: scale down (bearish warning)
    At exactly 0.5: return baseline unchanged

    Mapping:
        signal=1.0  → position = baseline × max_scale (fully bullish)
        signal=0.5  → position = baseline × 1.0 (neutral, no change)
        signal=0.0  → position = baseline × min_scale (fully bearish, reduce)

    Parameters
    ----------
    min_scale : Minimum scale factor (0 = can fully exit during strong bear signal)
    max_scale : Maximum scale factor (2.0 = can double up during strong bull)
    """
    # Linear interpolation: signal 0→1 maps to scale min_scale→max_scale
    scale = min_scale + (max_scale - min_scale) * model_signal
    position = baseline * scale

    # Reindex model_signal to match baseline (fill with 1.0 = no change)
    scale_aligned = scale.reindex(baseline.index).ffill().fillna(1.0)
    position = baseline * scale_aligned

    return position.clip(0, max_scale)


def build_overlay_positions(
    close: pd.Series,
    model_probabilities: pd.Series,
    baseline_method: str = "trend",
    trend_window: int = 200,
    min_exposure: float = 0.3,
    max_scale: float = 1.5,
    signal_threshold: float = 0.52,
) -> pd.DataFrame:
    """
    Full baseline + overlay position construction.

    Returns DataFrame with:
        baseline  : raw baseline exposure
        scale     : ML model scale factor
        position  : final position (baseline × scale), shifted for execution
        signal    : raw model probabilities
    """
    baseline = compute_baseline_exposure(
        close,
        method=baseline_method,
        trend_window=trend_window,
        min_exposure=min_exposure,
    )

    # Model scale mapping:
    # signal=0.0 → scale=0.0 (fully bearish: reduce to 0)
    # signal=0.5 → scale=1.0 (neutral: keep baseline unchanged)
    # signal=1.0 → scale=max_scale (fully bullish: amplify)
    # Linear interpolation through (0, 0), (0.5, 1.0), (1.0, max_scale)
    model_aligned = model_probabilities.reindex(close.index).ffill().fillna(0.5)
    scale = 2.0 * model_aligned * (max_scale - 0.0) / max_scale
    # Clamp: neutral at 0.5 → exactly 1.0
    scale = (model_aligned * 2.0).clip(0.0, max_scale)

    position = (baseline * scale).clip(0, max_scale)

    # Shift 1 bar: signal on day T → trade on day T+1 open
    return pd.DataFrame(
        {
            "baseline": baseline,
            "scale": scale,
            "position": position.shift(1).fillna(min_exposure),
            "signal": model_aligned,
        }
    )
