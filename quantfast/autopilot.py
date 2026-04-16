"""
AutoPilot — one-line backtesting with automatic configuration.

The user writes:
    from quantfast import AutoPilot
    result = AutoPilot("AAPL").run()
    result.report()

AutoPilot internally:
1. Fetches data via yfinance
2. Detects market regime (Hurst exponent)
3. Selects label method based on regime
4. Builds all 38 features, runs IC filter to pick the best
5. Tries multiple models with walk-forward CV
6. Selects the best model+config by mean fold Sharpe
7. Chooses position sizing based on detected volatility regime
8. Returns the best BacktestResult

The Pipeline class and all manual usage remain fully unchanged.
AutoPilot is purely additive.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .backtest.engine import run_backtest
from .backtest.overlay import build_overlay_positions, compute_baseline_exposure
from .data.fetcher import fetch_macro, fetch_ohlcv
from .features.accuracy import (
    backtest_overfitting_probability,
    compute_information_coefficient,
    select_features_by_ic,
    winsorise,
)
from .features.labeling import (
    fixed_horizon_labels,
    return_sign_labels,
    triple_barrier_labels,
)
from .features.metalabeling import build_meta_labels, get_primary_signal
from .features.registry import REGISTRY, build_features
from .features.stock_profile import classify_stock, get_tier_feature_list
from .models import MODEL_REGISTRY, get_model
from .reporting.metrics import compute_metrics
from .results import BacktestResult
from .validation.walkforward import walk_forward_splits


def _get_feature_columns(df, registry_key, non_feat):
    """Return the column names a registry key would create in df."""

    if registry_key not in REGISTRY:
        return []
    try:
        test_df = df.copy()
        before = set(test_df.columns)
        test_df = REGISTRY[registry_key](test_df)
        return list(set(test_df.columns) - before)
    except Exception:
        return []


# ── Configuration dataclass ───────────────────────────────────────────────────


@dataclass
class AutoPilotConfig:
    """
    Full configuration chosen by AutoPilot after analysing the ticker.
    Exposed on AutoPilot.config after .run() so users can inspect every
    decision and replay it manually with Pipeline if they want.
    """

    ticker: str = ""
    start: str = ""
    end: str = ""
    label_method: str = "next_day"
    profit_target: float = 0.02
    stop_target: float = 0.01
    holding_period: int = 5
    confidence_threshold: float = 0.50
    ic_threshold: float = 0.02
    n_folds: int = 3
    cv_method: str = "expanding"
    best_model: str = "xgboost"
    position_sizing: str = "vol_scaled"
    target_vol: float = 0.15
    stop_loss: Optional[float] = None
    features_used: List[str] = field(default_factory=list)
    hurst_estimate: float = 0.5
    detected_regime: str = "unknown"
    regime_gate_active: bool = False
    use_vol_adjusted_labels: bool = False
    use_overlay: bool = True
    cost_per_trade: float = 0.001
    slippage: float = 0.0005


# ── AutoPilot class ───────────────────────────────────────────────────────────


class AutoPilot:
    """
    One-line ML backtesting with fully automatic configuration.

    Basic usage (one line):
        result = AutoPilot("AAPL").run()

    With date range:
        result = AutoPilot("AAPL", start="2018-01-01", end="2024-01-01").run()

    With cost overrides:
        result = AutoPilot("AAPL", cost_per_trade=0.002).run()

    Inspect every decision AutoPilot made:
        ap = AutoPilot("AAPL")
        result = ap.run()
        print(ap.config)         # full config chosen
        print(ap.search_log)     # model comparison table

    Replay manually with Pipeline using the same config:
        from quantfast import Pipeline
        p = Pipeline(
            ticker=ap.config.ticker,
            label_method=ap.config.label_method,
            confidence_threshold=ap.config.confidence_threshold,
        )
        p.add_features(ap.config.features_used)
        p.train(model=ap.config.best_model, n_folds=ap.config.n_folds)
        result = p.backtest(position_sizing=ap.config.position_sizing)
    """

    # Models tried in order during search (best performers first)
    _CANDIDATE_MODELS = [
        "dart_lightgbm",
        "catboost",
        "constrained_xgboost",
        "random_forest",
        "xgboost",
        "lightgbm",
        "regime_conditional",
        "ridge",
    ]

    # Feature groups to try — starts broad, IC filter narrows them
    _ALL_FEATURES = [
        "rsi",
        "macd",
        "atr",
        "bollinger",
        "realized_vol",
        "volume_zscore",
        "obv",
        "lagged_returns",
        "zscore",
        "log_returns",
        "hl_spread",
        "gap",
        "pv_divergence",
        "overnight_gap",
        "momentum_divergence",
        "trend_strength",
        "vol_regime",
        "drawdown_state",
        "support_resistance",
        "hurst",
        "autocorrelation",
        "zscore_of_zscore",
        "efficiency_ratio",
        "candle_patterns",
        "clv",
        "volume_clock",
        # Multi-timeframe
        "weekly_rsi",
        "weekly_macd",
        "weekly_momentum",
        "monthly_momentum",
        "timeframe_divergence",
    ]

    def __init__(
        self,
        ticker: str,
        start: str = "2018-01-01",
        end: Optional[str] = None,
        cost_per_trade: float = 0.001,
        slippage: float = 0.0005,
        verbose: bool = True,
        use_cache: bool = True,
    ):
        self.ticker = ticker.upper()
        self.start = start
        self.end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        self.cost_per_trade = cost_per_trade
        self.slippage = slippage
        self.verbose = verbose
        self.use_cache = use_cache
        warnings.filterwarnings("ignore")

        self.config = AutoPilotConfig(
            ticker=self.ticker,
            start=self.start,
            end=self.end,
            cost_per_trade=cost_per_trade,
            slippage=slippage,
        )
        self.search_log: List[dict] = []
        self._best_result: Optional[BacktestResult] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self) -> BacktestResult:
        """
        Run the full AutoPilot pipeline and return the best BacktestResult.
        """
        self._log("=" * 56)
        self._log(f"  AutoPilot — {self.ticker}  ({self.start} → {self.end})")
        self._log("=" * 56)

        # Step 1: fetch data
        self._log("[1/6] Fetching data...")
        ohlcv = fetch_ohlcv(self.ticker, self.start, self.end, self.use_cache)
        try:
            macro = fetch_macro(self.start, self.end, self.use_cache)
        except Exception:
            macro = pd.DataFrame()
        self._log(f"      {len(ohlcv)} trading days loaded.")

        # Step 2: detect regime
        # Adaptive n_folds based on data length
        n_days = len(ohlcv)
        if n_days < 500:
            self.config.n_folds = 2
        elif n_days < 1000:
            self.config.n_folds = 3
        elif n_days < 2000:
            self.config.n_folds = 4
        else:
            self.config.n_folds = 5
        self._log(f"      n_folds={self.config.n_folds} (adaptive, {n_days} days)")

        self._log("[2/6] Detecting stock profile and market regime...")
        try:
            import quantfast.data.fetcher as _f

            spy_data = _f.fetch_ohlcv("SPY", self.start, self.end, self.use_cache)
            spy_close = spy_data["Close"]
        except Exception:
            spy_close = None
        self.stock_profile = classify_stock(self.ticker, ohlcv["Close"], spy_close)
        tier_features = get_tier_feature_list(self.stock_profile["tier"])
        self._log(
            f"      Tier={self.stock_profile['tier']}  "
            f"Beta={self.stock_profile['beta']:.2f}  "
            f"Vol={self.stock_profile['daily_vol']*100:.1f}%/yr"
        )
        hurst, regime = self._detect_regime(ohlcv["Close"])
        self.config.hurst_estimate = hurst
        self.config.detected_regime = regime
        self._log(f"      Hurst={hurst:.3f}  Regime={regime}")

        # Step 3: select label method
        self._log("[3/6] Selecting label method...")
        label_cfg = self._select_label_method(ohlcv["Close"], hurst)
        self.config.label_method = label_cfg["method"]
        self.config.profit_target = label_cfg["profit_target"]
        self.config.stop_target = label_cfg["stop_target"]
        self.config.holding_period = label_cfg["holding_period"]
        self.config.confidence_threshold = label_cfg["confidence_threshold"]
        # Vol-adjusted labels help mean-reverting stocks (less noise in flat markets)
        # For trending stocks, fixed_horizon gives better class balance
        use_vol_labels = hurst < 0.50  # mean-reverting regime only
        self.config.use_vol_adjusted_labels = use_vol_labels
        self._log(
            f"      method={self.config.label_method}  "
            f"confidence_threshold={self.config.confidence_threshold}  "
            f"vol_adjusted_labels={use_vol_labels}"
        )

        # Step 4: build features and select by IC
        combined_features = list(dict.fromkeys(tier_features + self._ALL_FEATURES))
        self._log("[4/6] Building features and selecting by IC...")
        df, selected_features, y = self._build_features_and_labels(
            ohlcv, macro, feature_list=combined_features
        )
        self.config.features_used = getattr(self, "_selected_registry_keys", selected_features)
        self._log(
            f"      {len(selected_features)} features selected "
            f"from {len(self._ALL_FEATURES)} candidates  "
            f"({len(df)} samples)"
        )

        # Step 5: model search
        self._log("[5/6] Searching for best model...")
        best_model_name, best_result, best_sharpe = self._model_search(
            df, selected_features, y, ohlcv
        )
        self.config.best_model = best_model_name
        self._log(f"      Best: {best_model_name}  Sharpe={best_sharpe:.3f}")

        # Step 6: finalize with optimal config
        self._log("[6/6] Running final backtest with optimal config and confidence scoring...")
        self._best_result = best_result

        # Compute confidence score
        from .reporting.validation_stats import (
            autopilot_confidence_score,
            block_permutation_test,
        )

        try:
            mc = block_permutation_test(
                best_result.result_df["strategy_return"],
                n_permutations=500,
                block_size=5,
            )
            fold_sharpes = [f["sharpe"] for f in best_result.fold_metrics]
            self.confidence = autopilot_confidence_score(
                sharpe=best_result.metrics["sharpe"],
                pbo=backtest_overfitting_probability(fold_sharpes),
                mean_ic=float(np.mean([abs(ic) for ic in (best_result.fold_ics or [0])])),
                fold_sharpe_std=float(np.std(fold_sharpes)) if fold_sharpes else 1.0,
                n_obs=best_result.metrics["n_days"],
                n_trials=len(self._CANDIDATE_MODELS),
                skewness=best_result.metrics.get("skewness", 0.0),
                kurtosis=best_result.metrics.get("kurtosis", 3.0) + 3,
                mc_pvalue=mc["p_value"],
            )
            self.mc_test = mc
            self._log(
                f"      Confidence Score: {self.confidence['score']}/100"
                f"  Grade: {self.confidence['grade']}"
            )
            self._log(
                f"      MC p-value: {mc['p_value']:.3f}" f"  Significant: {mc['significant']}"
            )
        except Exception:
            self.confidence = {"score": 0, "grade": "?", "interpretation": "Could not compute"}
            self.mc_test = {}

        self._log("=" * 56)
        self._log("  AutoPilot complete.")
        self._log("=" * 56)

        return self._best_result

    def summary(self) -> pd.DataFrame:
        """Return model search log as a DataFrame."""
        if not self.search_log:
            raise RuntimeError("Call .run() first.")
        return (
            pd.DataFrame(self.search_log)
            .sort_values("mean_fold_sharpe", ascending=False)
            .reset_index(drop=True)
        )

    # ── Internal methods ──────────────────────────────────────────────────────

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def _detect_regime(self, close: pd.Series) -> tuple:
        """
        Estimate Hurst exponent and classify regime.
        H > 0.55 → trending
        H < 0.45 → mean-reverting
        else     → random / mixed
        """
        hurst = self._hurst_rs(close)
        if hurst > 0.55:
            regime = "trending"
        elif hurst < 0.45:
            regime = "mean_reverting"
        else:
            regime = "mixed"
        return hurst, regime

    def _hurst_rs(self, close: pd.Series, lags: tuple = (8, 16, 32, 64, 128)) -> float:
        """R/S analysis Hurst exponent estimate."""
        log_ret = np.diff(np.log(close.values))
        rs_list = []
        for lag in lags:
            if lag >= len(log_ret):
                continue
            chunks = [log_ret[i : i + lag] for i in range(0, len(log_ret) - lag, lag)]
            rs_vals = []
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                mean_adj = chunk - chunk.mean()
                cum = np.cumsum(mean_adj)
                R = cum.max() - cum.min()
                S = chunk.std(ddof=1)
                if S > 0:
                    rs_vals.append(R / S)
            if rs_vals:
                rs_list.append((lag, np.mean(rs_vals)))
        if len(rs_list) < 2:
            return 0.5
        x = np.log([r[0] for r in rs_list])
        y = np.log([r[1] for r in rs_list])
        return float(np.polyfit(x, y, 1)[0])

    def _select_label_method(self, close: pd.Series, hurst: float) -> dict:
        """
        Choose the best label method based on detected regime and data length.

        Trending (H > 0.55):
            fixed_horizon_labels with horizon=5 — captures sustained moves
        Mean-reverting (H < 0.45):
            triple_barrier with balanced barriers — captures snap-back moves
        Mixed:
            next_day — simplest, most robust, no barrier calibration needed
        """
        n = len(close)

        # Volatility-scale barriers using ATR
        log_ret = np.log(close / close.shift(1)).dropna()
        daily_vol = float(log_ret.std())
        atr_pct = daily_vol * np.sqrt(5)  # ~5-day ATR

        if hurst > 0.55:
            method = "fixed_horizon"
            profit_target = max(atr_pct, 0.01)
            stop_target = profit_target * 0.5
            holding_period = 5
            confidence_threshold = 0.52
        elif hurst < 0.45:
            method = "triple_barrier"
            profit_target = max(atr_pct * 0.8, 0.008)
            stop_target = max(atr_pct * 0.8, 0.008)  # balanced barriers
            holding_period = 3
            confidence_threshold = 0.50
        else:
            method = "next_day"
            profit_target = 0.02
            stop_target = 0.01
            holding_period = 1
            confidence_threshold = 0.50

        # Fallback: if < 500 bars, always use next_day (not enough for barriers)
        if n < 500:
            method = "next_day"
            confidence_threshold = 0.50

        return {
            "method": method,
            "profit_target": profit_target,
            "stop_target": stop_target,
            "holding_period": holding_period,
            "confidence_threshold": confidence_threshold,
        }

    def _build_labels(self, close: pd.Series) -> pd.Series:
        """Build target labels using the configured method."""
        from .features.labeling import (
            asymmetric_triple_barrier,
            volatility_adjusted_labels,
        )

        method = self.config.label_method

        # Volatility-adjusted labels: use simple vol-adjusted labels
        # (NOT asymmetric barriers - they create severe class imbalance)
        if getattr(self.config, "use_vol_adjusted_labels", False):
            from .features.labeling import volatility_adjusted_labels

            labels = volatility_adjusted_labels(
                close,
                vol_window=20,
                vol_multiplier=0.5,  # 0.5 gives ~45% coverage, balanced classes
                holding_period=self.config.holding_period,
            )
            # If fewer than 200 labeled samples, fall back to fixed_horizon
            if labels.notna().sum() < 200:
                return fixed_horizon_labels(close, horizon=self.config.holding_period)
            return labels

        if method == "triple_barrier":
            return triple_barrier_labels(
                close,
                profit_target=self.config.profit_target,
                stop_target=self.config.stop_target,
                holding_period=self.config.holding_period,
            )
        elif method == "fixed_horizon":
            return fixed_horizon_labels(close, horizon=self.config.holding_period)
        else:
            return return_sign_labels(close, horizon=1)

    def _build_features_and_labels(self, ohlcv, macro, feature_list=None):
        """Build all features, run IC filter, return clean df + selected cols + target."""
        fl = feature_list if feature_list else self._ALL_FEATURES
        df = build_features(ohlcv.copy(), fl, macro_df=macro)

        # Labels
        df["target"] = self._build_labels(df["Close"])
        df = df.dropna(subset=["target"])

        # Feature cols
        non_feat = {"Open", "High", "Low", "Close", "Volume", "target"}
        fc = [c for c in df.columns if c not in non_feat]

        # Winsorise
        df[fc] = winsorise(df[fc])
        df = df.dropna(subset=fc[:5])  # require core cols present
        df = df.dropna(subset=["target"])

        # Impute remaining NaNs with column median before IC calculation
        # (sparse features like Hurst/half_life have NaN in early rows)
        X_raw = df[fc].copy()
        X_raw = X_raw.fillna(X_raw.median())
        df[fc] = X_raw

        X = df[fc]
        y = df["target"]

        # IC filter
        ic = compute_information_coefficient(X, y)
        effective_ic = min(
            self.config.ic_threshold,
            self.stock_profile.get("recommended_ic", self.config.ic_threshold),
        )
        selected = select_features_by_ic(ic, threshold=effective_ic)
        if len(selected) < 5:
            selected = list(ic.abs().nlargest(5).index)

        # Build a mapping from column name → registry key by checking what
        # columns each registry key produces on this dataframe.
        # This ensures Pipeline.add_features() can replay the config.
        from .features.registry import REGISTRY as _REG

        col_to_key = {}
        all_candidate_keys = list(dict.fromkeys((feature_list or []) + self._ALL_FEATURES))
        for key in all_candidate_keys:
            if key not in _REG:
                continue
            try:
                test = df.copy()
                before = set(test.columns)
                test = _REG[key](test)
                for col in set(test.columns) - before:
                    col_to_key[col] = key
            except Exception:
                pass

        # Map selected columns back to registry keys (deduped, ordered)
        seen_keys: set = set()
        selected_registry_keys = []
        for col in selected:
            key = col_to_key.get(col)
            if key and key not in seen_keys:
                selected_registry_keys.append(key)
                seen_keys.add(key)

        # Fallback: just use the candidate list if mapping yielded too few
        if len(selected_registry_keys) < 3:
            selected_registry_keys = all_candidate_keys[: max(5, len(selected))]

        # Return: df, column_names_for_training, registry_keys_for_config, y
        # _model_search uses column names; config.features_used stores registry keys
        self._selected_registry_keys = selected_registry_keys
        return df, selected, y.reindex(df.index)

    def _model_search(self, df, features, y, ohlcv):
        """
        Try each candidate model with walk-forward CV.
        Return (best_model_name, best_result, best_mean_sharpe).
        """
        best_model_name = self._CANDIDATE_MODELS[0]
        best_sharpe = -999.0
        best_result = None

        n_folds = self.config.n_folds

        for model_name in self._CANDIDATE_MODELS:
            try:
                result, mean_sharpe, fold_sharpes, fold_ics = self._run_model(
                    df, features, y, ohlcv, model_name, n_folds
                )
                pbo = backtest_overfitting_probability(fold_sharpes)
                self.search_log.append(
                    {
                        "model": model_name,
                        "mean_fold_sharpe": round(mean_sharpe, 3),
                        "fold_sharpes": fold_sharpes,
                        "mean_ic": round(float(np.mean([abs(i) for i in fold_ics])), 3),
                        "pbo": round(pbo, 2),
                        "sharpe": round(result.metrics["sharpe"], 3),
                        "cagr": round(result.metrics["cagr"] * 100, 2),
                        "max_drawdown": round(result.metrics["max_drawdown"] * 100, 2),
                    }
                )
                self._log(
                    f"      {model_name:<18} Sharpe={mean_sharpe:+.3f}  "
                    f"PBO={pbo*100:.0f}%  folds={fold_sharpes}"
                )
                if mean_sharpe > best_sharpe:
                    best_sharpe = mean_sharpe
                    best_model_name = model_name
                    best_result = result
            except Exception as e:
                self._log(f"      {model_name:<18} FAILED: {e}")

        if best_result is None:
            raise RuntimeError("All models failed during AutoPilot search.")

        # Blend top-2 if gap < 0.15 and both positive
        if len(self.search_log) >= 2:
            slog = sorted(self.search_log, key=lambda x: x["mean_fold_sharpe"], reverse=True)
            t1, t2 = slog[0], slog[1]
            gap = t1["mean_fold_sharpe"] - t2["mean_fold_sharpe"]
            if gap < 0.15 and t2["mean_fold_sharpe"] > 0:
                try:
                    self._log(f"      Blending {t1['model']} + {t2['model']} (gap={gap:.3f})")
                    r2, _, _, _ = self._run_model(df, features, y, ohlcv, t2["model"], n_folds)
                    pos1 = best_result.result_df["position"]
                    pos2 = r2.result_df["position"].reindex(pos1.index).fillna(0)
                    blended = (pos1 * 0.6 + pos2 * 0.4).clip(0, 1)
                    from .backtest.engine import run_backtest as _rb
                    from .reporting.metrics import compute_metrics as _cm

                    prices_b = ohlcv["Close"].reindex(blended.index)
                    bd = _rb(
                        prices=prices_b,
                        signals=blended,
                        mode="long_only",
                        cost_per_trade=self.cost_per_trade,
                        slippage=self.slippage,
                        position_sizing=self.config.position_sizing,
                        target_vol=self.config.target_vol,
                    )
                    bm = _cm(bd)
                    if bm["sharpe"] > best_result.metrics["sharpe"]:
                        best_result.result_df = bd
                        best_result.metrics = bm
                        best_model_name = f"{t1['model']}+{t2['model']}"
                        self._log(f"      Blend improved Sharpe: {bm['sharpe']:.3f}")
                except Exception:
                    pass

        return best_model_name, best_result, best_sharpe

    def _run_model(self, df, features, y, ohlcv, model_name, n_folds):
        """Run one model through walk-forward CV and return result + metrics."""
        X = df[features].values
        y_arr = y.values
        idx = df.index

        splits = walk_forward_splits(len(X), n_folds=n_folds, expanding=True)
        all_signals = pd.Series(np.nan, index=idx)
        fold_metrics_list = []
        fold_ics = []
        feature_importance = {}

        for train_idx, test_idx in splits:
            X_tr_raw = X[train_idx]
            X_te_raw = X[test_idx]
            y_tr = y_arr[train_idx]
            test_dates = idx[test_idx]

            # Per-fold winsorise + scale
            X_tr_df = pd.DataFrame(X_tr_raw, columns=features)
            X_te_df = pd.DataFrame(X_te_raw, columns=features)
            lo = X_tr_df.quantile(0.01)
            hi = X_tr_df.quantile(0.99)
            X_tr_df = X_tr_df.clip(lower=lo, upper=hi, axis=1)
            X_te_df = X_te_df.clip(lower=lo, upper=hi, axis=1)

            # Impute remaining NaNs with column median from train fold
            # (prevents Ridge/linear models from failing on sparse features)
            col_medians = X_tr_df.median()
            X_tr_df = X_tr_df.fillna(col_medians)
            X_te_df = X_te_df.fillna(col_medians)

            scaler = StandardScaler()
            X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr_df), columns=features)
            X_te_s = pd.DataFrame(scaler.transform(X_te_df), columns=features)

            mdl = get_model(model_name, task="classification")
            mdl.fit(X_tr_s, y_tr)
            preds = mdl.predict_proba(X_te_s)

            # Adaptive confidence threshold — always 0.50 (no filtering)
            # High threshold kills all trades when IC is low; 0.50 means
            # every prediction contributes to the signal direction
            thr = 0.50
            fold_ic_val = abs(fold_ics[-1]) if fold_ics else 0.05
            if fold_ic_val >= 0.12:
                thr = 0.51  # only very slight filtering when IC is strong
            confident = (preds >= thr) | (preds <= 1 - thr)
            preds = np.where(confident, preds, 0.5)

            all_signals.loc[test_dates] = preds

            fold_ret = run_backtest(
                df["Close"].loc[test_dates],
                pd.Series(preds, index=test_dates),
                mode="long_only",
            )
            fold_metrics_list.append(compute_metrics(fold_ret))

            y_test_series = pd.Series(y_arr[test_idx].astype(float), index=test_dates)
            ic = float(pd.Series(preds, index=test_dates).corr(y_test_series))
            fold_ics.append(round(ic if np.isfinite(ic) else 0.0, 3))
            feature_importance = mdl.get_feature_importance() or feature_importance

        # Final backtest — impute before final retrain too
        signals = all_signals.dropna()
        prices = ohlcv["Close"].reindex(signals.index)

        # Regime gate: reduce to 50% size in bear regime
        if self.config.detected_regime == "mixed":
            regime_mask = self._compute_regime_gate(ohlcv["Close"], signals.index)
            signals = signals * regime_mask

        # Dynamic slippage: scales with volatility (high-vol = wider spreads)
        log_ret = np.log(prices / prices.shift(1)).dropna()
        current_vol = float(log_ret.rolling(21).std().iloc[-1]) if len(log_ret) > 21 else 0.01
        avg_vol = float(log_ret.std())
        vol_ratio = current_vol / avg_vol if avg_vol > 0 else 1.0
        dynamic_slip = self.slippage * max(1.0, min(3.0, vol_ratio))

        # Baseline + overlay: only activate when model shows real IC
        mean_ic = float(__import__("numpy").mean([abs(ic) for ic in fold_ics])) if fold_ics else 0.0
        use_overlay_now = self.config.use_overlay and mean_ic > 0.04

        if use_overlay_now:
            overlay_df = build_overlay_positions(
                close=prices,
                model_probabilities=signals,
                baseline_method="trend",
                min_exposure=0.25,
                max_scale=1.5,
            )
            effective_signals = overlay_df["position"]
        else:
            # Low IC: use signals directly, no overlay amplification
            effective_signals = signals

        result_df = run_backtest(
            prices=prices,
            signals=effective_signals,
            mode="long_only",
            cost_per_trade=self.cost_per_trade,
            slippage=dynamic_slip,
            position_sizing=self.config.position_sizing,
            target_vol=self.config.target_vol,
            stop_loss=self.config.stop_loss,
        )
        metrics = compute_metrics(result_df)
        fold_sharpes = [round(f["sharpe"], 2) for f in fold_metrics_list]
        mean_sharpe = float(np.mean(fold_sharpes))

        result = BacktestResult(
            result_df=result_df,
            metrics=metrics,
            ticker=self.ticker,
            model_name=f"AutoPilot/{model_name}",
            feature_list=features,
            fold_metrics=fold_metrics_list,
            feature_importance=feature_importance,
            fold_ics=fold_ics,
        )
        return result, mean_sharpe, fold_sharpes, fold_ics

    def _compute_regime_gate(self, close: pd.Series, signal_index: pd.Index) -> pd.Series:
        """
        Regime gate: 1.0 in bull market (price > 200-day MA),
        0.5 in bear market (price < 200-day MA).
        Reduces position size in bear regime rather than eliminating entirely.
        """
        ma200 = close.rolling(200, min_periods=50).mean()
        bull = (close >= ma200).astype(float)
        gate = bull.reindex(signal_index).ffill().fillna(1.0)
        gate = gate.replace(0.0, 0.5)  # 50% size in bear, not zero
        return gate
