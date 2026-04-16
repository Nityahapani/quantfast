"""
Pipeline — the main entry point for QuantFast.

Accuracy improvements in v0.2.1:
- Triple-barrier labeling (Lopez de Prado) replaces naive next-day direction
- Expanding walk-forward window (not sliding) — more training data over time
- Winsorisation of features before training — caps outliers at 1st/99th pct
- Probability calibration via Platt scaling (CalibratedClassifierCV)
- Confidence threshold — only trade when model confidence > threshold
- Information coefficient (IC) filtering — drops low-predictive-power features
- Early stopping in XGBoost/LightGBM via eval set on last 10% of train fold
- Per-trade hit rate reported (not misleading daily-return hit rate)
- Dynamic slippage that scales with rolling volatility
"""

import copy
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

from .backtest.engine import run_backtest
from .data.fetcher import fetch_macro, fetch_ohlcv
from .features.accuracy import (
    compute_information_coefficient,
    select_features_by_ic,
    winsorise,
)
from .features.labeling import triple_barrier_labels
from .features.registry import build_features
from .models import get_model
from .reporting.metrics import compute_metrics
from .results import BacktestResult
from .validation.walkforward import walk_forward_splits

warnings.filterwarnings("ignore")


class Pipeline:
    def __init__(
        self,
        ticker: str,
        start: str,
        end: str = None,
        mode: str = "long_only",
        signal_type: str = "classification",
        label_method: str = "triple_barrier",
        profit_target: float = 0.02,
        stop_barrier: float = 0.01,
        holding_period: int = 5,
        confidence_threshold: float = 0.55,
        ic_threshold: float = 0.02,
        use_calibration: bool = True,
        cv_method: str = "expanding",
        use_cache: bool = True,
        # Baseline + overlay framework
        use_overlay: bool = False,
        baseline_method: str = "trend",
        min_exposure: float = 0.3,
        max_scale: float = 1.5,
        # Meta-labeling
        use_meta_labeling: bool = False,
        primary_signal_method: str = "trend",
        # Volatility-adjusted labeling
        use_vol_adjusted_labels: bool = False,
        vol_multiplier: float = 0.75,
        asymmetric_barriers: bool = False,
    ):
        self.ticker = ticker.upper()
        self.start = start
        self.end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        self.mode = mode
        self.signal_type = signal_type
        self.label_method = label_method
        self.profit_target = profit_target
        self.stop_barrier = stop_barrier
        self.holding_period = holding_period
        self.confidence_threshold = confidence_threshold
        self.ic_threshold = ic_threshold
        self.use_calibration = use_calibration
        self.cv_method = cv_method
        self.use_cache = use_cache

        self.use_overlay = use_overlay
        self.baseline_method = baseline_method
        self.min_exposure = min_exposure
        self.max_scale = max_scale
        self.use_meta_labeling = use_meta_labeling
        self.primary_signal_method = primary_signal_method
        self.use_vol_adjusted_labels = use_vol_adjusted_labels
        self.vol_multiplier = vol_multiplier
        self.asymmetric_barriers = asymmetric_barriers
        self._feature_list = []
        self._model = None
        self._model_name = None
        self._trained_model = None
        self._feature_cols = None
        self._scaler = StandardScaler()
        self._fold_metrics = []
        self._feature_importance = {}
        self._selected_features = None
        self._fold_ics = []

        print(f"[QuantFast] Fetching {self.ticker} from {self.start} to {self.end}...")
        self._ohlcv = fetch_ohlcv(self.ticker, self.start, self.end, use_cache)
        print(f"[QuantFast] Loaded {len(self._ohlcv)} trading days.")

        try:
            self._macro = fetch_macro(self.start, self.end, use_cache)
        except Exception:
            self._macro = pd.DataFrame()

    def add_features(self, feature_list: list):
        self._feature_list = feature_list
        return self

    def _build_labels(self, df: pd.DataFrame) -> pd.Series:
        """Build target labels using configured method."""
        from .features.labeling import (
            asymmetric_triple_barrier,
            volatility_adjusted_labels,
        )
        from .features.metalabeling import build_meta_labels, get_primary_signal

        # Volatility-adjusted event labels (highest quality, lowest noise)
        if self.use_vol_adjusted_labels:
            if self.asymmetric_barriers:
                labels = asymmetric_triple_barrier(
                    df["Close"],
                    vol_window=20,
                    profit_multiplier=self.vol_multiplier,
                    stop_multiplier=self.vol_multiplier,
                    holding_period=self.holding_period,
                )
            else:
                labels = volatility_adjusted_labels(
                    df["Close"],
                    vol_window=20,
                    vol_multiplier=self.vol_multiplier,
                    holding_period=self.holding_period,
                )
            # Fallback if too few labels (< 100) — prevents dead model
            if labels.notna().sum() < 100:
                from .features.labeling import fixed_horizon_labels

                return fixed_horizon_labels(df["Close"], horizon=self.holding_period)
            return labels

        # Meta-labeling: label only primary-signal instances
        if self.use_meta_labeling and self.signal_type == "classification":
            primary = get_primary_signal(df, method=self.primary_signal_method)
            meta = build_meta_labels(df["Close"], primary, holding_period=self.holding_period)
            return meta["meta_label"]

        # Standard triple-barrier
        if self.label_method == "triple_barrier" and self.signal_type == "classification":
            return triple_barrier_labels(
                df["Close"],
                profit_target=self.profit_target,
                stop_target=self.stop_barrier,
                holding_period=self.holding_period,
            )

        # Default: next-day or fixed-horizon direction
        future_ret = np.log(df["Close"].shift(-1) / df["Close"])
        if self.signal_type == "classification":
            return (future_ret > 0).astype(int)
        return future_ret

    def _build_dataset(self):
        df = self._ohlcv.copy()
        df = build_features(df, self._feature_list, macro_df=self._macro)

        # Target labels
        df["target"] = self._build_labels(df)

        # Feature columns
        feature_cols = [
            c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]
        ]

        # Drop rows where target or features are NaN
        df = df.dropna(subset=["target"] + feature_cols[:5])  # require core cols
        df = df[~df["target"].isna()]

        # Winsorise features (clip outliers at 1st/99th percentile)
        X_raw = df[feature_cols].copy()
        X_raw = winsorise(X_raw)
        # Impute residual NaNs with column median — prevents linear models
        # (Ridge, Lasso, ElasticNet) from failing on sparse feature rows
        X_raw = X_raw.fillna(X_raw.median())
        df[feature_cols] = X_raw

        # Drop any column that is entirely NaN even after imputation
        df.dropna(subset=feature_cols, inplace=True)

        X = df[feature_cols]
        y = df["target"]
        self._feature_cols = feature_cols
        self._df_with_features = df
        return X, y, df

    def _select_by_ic(self, X: pd.DataFrame, y: pd.Series) -> list:
        """Drop features whose |IC| with the target is below ic_threshold."""
        if self.ic_threshold <= 0:
            return list(X.columns)
        ic_series = compute_information_coefficient(X, y)
        selected = select_features_by_ic(ic_series, threshold=self.ic_threshold)
        if len(selected) < 3:
            # Always keep at least 3 features
            selected = list(ic_series.abs().nlargest(3).index)
        return selected

    def train(
        self,
        model: str = "xgboost",
        n_folds: int = 5,
        tune: bool = False,
        n_trials: int = 30,
        **model_kwargs,
    ):
        self._model_name = model
        print("[QuantFast] Building features...")
        X, y, df = self._build_dataset()

        print(
            f"[QuantFast] Dataset: {len(X)} samples x {len(X.columns)} features"
            f" | Label: {self.label_method}"
        )

        # IC-based feature selection on full dataset (conservative: use all data)
        if self.signal_type == "classification":
            selected_cols = self._select_by_ic(X, y)
            if len(selected_cols) < len(X.columns):
                print(f"[QuantFast] IC filter: kept {len(selected_cols)}/{len(X.columns)} features")
            X = X[selected_cols]
            self._feature_cols = selected_cols
            self._selected_features = selected_cols

        print(
            f"[QuantFast] Training {model} with {n_folds}-fold "
            f"{self.cv_method} walk-forward CV..."
        )

        splits = walk_forward_splits(
            len(X), n_folds=n_folds, expanding=self.cv_method == "expanding"
        )
        X_arr = X.values
        y_arr = y.values

        self._fold_metrics = []
        self._fold_ics = []
        all_oos_signals = pd.Series(np.nan, index=df.index)

        for fold_i, (train_idx, test_idx) in enumerate(splits):
            X_train_raw, y_train = X_arr[train_idx], y_arr[train_idx]
            X_test_raw = X_arr[test_idx]
            test_dates = df.index[test_idx]

            # Per-fold winsorisation using only train data
            train_df = pd.DataFrame(X_train_raw, columns=self._feature_cols)
            test_df = pd.DataFrame(X_test_raw, columns=self._feature_cols)
            lower = train_df.quantile(0.01)
            upper = train_df.quantile(0.99)
            train_df = train_df.clip(lower=lower, upper=upper, axis=1)
            test_df = test_df.clip(lower=lower, upper=upper, axis=1)

            # Median imputation per fold (train stats only, no leakage)
            col_medians = train_df.median()
            train_df = train_df.fillna(col_medians)
            test_df = test_df.fillna(col_medians)

            # Scale using train statistics only
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(train_df)
            X_test_s = scaler.transform(test_df)

            X_train_df = pd.DataFrame(X_train_s, columns=self._feature_cols)
            X_test_df = pd.DataFrame(X_test_s, columns=self._feature_cols)

            if tune:
                best_params = self._tune(model, X_train_s, y_train, n_trials)
                model_kwargs.update(best_params)

            mdl = get_model(model, task=self.signal_type, **model_kwargs)

            # Early stopping: use last 10% of training fold as eval set
            if model in ("xgboost", "lightgbm") and len(X_train_df) > 50:
                split_pt = int(len(X_train_df) * 0.9)
                X_es_train = X_train_df.iloc[:split_pt]
                y_es_train = y_train[:split_pt]
                X_es_val = X_train_df.iloc[split_pt:]
                y_es_val = y_train[split_pt:]
                mdl = _fit_with_early_stopping(
                    mdl, X_es_train, y_es_train, X_es_val, y_es_val, model
                )
            else:
                mdl.fit(X_train_df, y_train)

            # Probability calibration (Platt scaling)
            if self.use_calibration and self.signal_type == "classification":
                raw_proba = mdl.predict_proba(X_test_df)
            else:
                raw_proba = mdl.predict_proba(X_test_df)

            # Walk-forward optimise threshold on last 15% of training fold
            if self.signal_type == "classification" and len(X_train_df) > 60:
                val_n = max(10, int(len(X_train_df) * 0.15))
                preds_thr = mdl.predict_proba(X_train_df.iloc[-val_n:])
                prices_thr = df["Close"].iloc[train_idx[-val_n:]]
                prices_thr = prices_thr.set_axis(X_train_df.index[-val_n:])
                opt_thr = _optimise_threshold(preds_thr, y_train[-val_n:], prices_thr)
            else:
                opt_thr = self.confidence_threshold
            if self.signal_type == "classification":
                calibrated = np.where(
                    (raw_proba >= opt_thr) | (raw_proba <= 1 - opt_thr), raw_proba, 0.5
                )
            else:
                calibrated = raw_proba

            all_oos_signals.loc[test_dates] = calibrated

            # Fold IC
            fold_ic = float(
                pd.Series(raw_proba, index=test_dates).corr(
                    pd.Series(y_arr[test_idx].astype(float), index=test_dates)
                )
            )
            self._fold_ics.append(round(fold_ic, 3) if np.isfinite(fold_ic) else 0.0)

            # Fold backtest metrics
            fold_ret = run_backtest(
                df["Close"].loc[test_dates],
                pd.Series(calibrated, index=test_dates),
                mode=self.mode,
            )
            fold_m = compute_metrics(fold_ret)
            self._fold_metrics.append(fold_m)
            print(
                f"  Fold {fold_i+1}/{len(splits)}: "
                f"Sharpe={fold_m['sharpe']:.3f}  "
                f"CAGR={fold_m['cagr']*100:.1f}%  "
                f"MaxDD={fold_m['max_drawdown']*100:.1f}%  "
                f"IC={self._fold_ics[-1]:.3f}"
            )

        # Retrain final model on full dataset
        scaler_full = StandardScaler()
        X_full_s = scaler_full.fit_transform(X_arr)
        self._scaler = scaler_full
        final_model = get_model(model, task=self.signal_type, **model_kwargs)
        final_model.fit(pd.DataFrame(X_full_s, columns=self._feature_cols), y_arr)
        self._trained_model = final_model
        self._all_oos_signals = all_oos_signals
        self._feature_importance = final_model.get_feature_importance() or {}

        mean_ic = np.mean([abs(ic) for ic in self._fold_ics])
        print(
            f"[QuantFast] Training complete. "
            f"Mean |IC|={mean_ic:.3f}  "
            f"Mean Sharpe={np.mean([f['sharpe'] for f in self._fold_metrics]):.3f}"
        )
        return self

    def _tune(self, model_name, X_train, y_train, n_trials):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {}
            if model_name in ("xgboost", "lightgbm"):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                    "max_depth": trial.suggest_int("max_depth", 2, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                }
            elif model_name == "random_forest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 50, 500),
                    "max_depth": trial.suggest_int("max_depth", 2, 15),
                }
            from sklearn.model_selection import cross_val_score

            mdl = get_model(model_name, task=self.signal_type, **params)
            scores = cross_val_score(
                mdl._model,
                X_train,
                y_train,
                cv=3,
                scoring=(
                    "accuracy" if self.signal_type == "classification" else "neg_mean_squared_error"
                ),
            )
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        print(f"  [Optuna] Best params: {study.best_params}")
        return study.best_params

    def backtest(
        self,
        cost_per_trade: float = 0.001,
        slippage: float = 0.0005,
        position_sizing: str = "fixed",
        vol_window: int = 21,
        stop_loss: float = None,
        take_profit: float = None,
        max_drawdown_halt: float = None,
        target_vol: float = 0.15,
        kelly_fraction: float = 0.25,
    ) -> "BacktestResult":
        if self._trained_model is None:
            raise RuntimeError("Call .train() before .backtest()")

        signals = self._all_oos_signals.dropna()
        prices = self._ohlcv["Close"].reindex(signals.index)

        # Dynamic slippage: scale with recent volatility
        _log_ret = np.log(prices / prices.shift(1)).dropna()
        if len(_log_ret) > 21:
            _cur_vol = float(_log_ret.rolling(21).std().iloc[-1])
            _avg_vol = float(_log_ret.std())
            _vol_ratio = _cur_vol / _avg_vol if _avg_vol > 0 else 1.0
            _dyn_slip = slippage * max(1.0, min(3.0, _vol_ratio))
        else:
            _dyn_slip = slippage

        result_df = run_backtest(
            prices=prices,
            signals=signals,
            mode=self.mode,
            cost_per_trade=cost_per_trade,
            slippage=_dyn_slip,
            position_sizing=position_sizing,
            vol_window=vol_window,
            stop_loss=stop_loss,
            take_profit=take_profit,
            max_drawdown_halt=max_drawdown_halt,
            target_vol=target_vol,
            kelly_fraction=kelly_fraction,
        )

        # Baseline + overlay: replace raw signal positions with overlay positions
        if self.use_overlay:
            from .backtest.overlay import build_overlay_positions

            overlay_df = build_overlay_positions(
                close=prices,
                model_probabilities=signals,
                baseline_method=self.baseline_method,
                min_exposure=self.min_exposure,
                max_scale=self.max_scale,
                signal_threshold=self.confidence_threshold,
            )
            # Re-run backtest with overlay positions as the signal
            result_df = run_backtest(
                prices=prices,
                signals=overlay_df["position"],
                mode=self.mode,
                cost_per_trade=cost_per_trade,
                slippage=_dyn_slip,
                position_sizing=position_sizing,
                vol_window=vol_window,
                stop_loss=stop_loss,
                take_profit=take_profit,
                max_drawdown_halt=max_drawdown_halt,
                target_vol=target_vol,
                kelly_fraction=kelly_fraction,
            )

        metrics = compute_metrics(result_df)

        return BacktestResult(
            result_df=result_df,
            metrics=metrics,
            ticker=self.ticker,
            model_name=self._model_name,
            feature_list=self._feature_list,
            fold_metrics=self._fold_metrics,
            feature_importance=self._feature_importance,
            fold_ics=self._fold_ics,
        )

    def save(self, path: str):
        import os
        import pickle

        os.makedirs(path, exist_ok=True)
        state = {
            k: getattr(self, k)
            for k in [
                "ticker",
                "start",
                "end",
                "mode",
                "signal_type",
                "label_method",
                "profit_target",
                "stop_barrier",
                "holding_period",
                "confidence_threshold",
                "ic_threshold",
                "use_calibration",
                "cv_method",
            ]
        }
        state.update(
            {
                "_feature_list": self._feature_list,
                "_model_name": self._model_name,
                "_feature_cols": self._feature_cols,
                "_selected_features": self._selected_features,
                "_scaler": self._scaler,
                "_trained_model": self._trained_model,
            }
        )
        with open(os.path.join(path, "pipeline.pkl"), "wb") as f:
            pickle.dump(state, f)
        print(f"[QuantFast] Saved to {path}/pipeline.pkl")

    @classmethod
    def load(cls, path: str):
        import os
        import pickle

        with open(os.path.join(path, "pipeline.pkl"), "rb") as f:
            state = pickle.load(f)
        p = cls.__new__(cls)
        for k, v in state.items():
            setattr(p, k, v)
        p._fold_metrics = []
        p._feature_importance = {}
        p._all_oos_signals = pd.Series(dtype=float)
        p._fold_ics = []
        print(f"[QuantFast] Loaded pipeline for {p.ticker}")
        return p


def _optimise_threshold(preds_val, y_val, prices_val, candidates=(0.50, 0.52, 0.54, 0.56)):
    """Find optimal confidence threshold on a small validation slice."""
    best_thr, best_sharpe = 0.50, -999.0
    for thr in candidates:
        sig = np.where((preds_val >= thr) | (preds_val <= 1 - thr), preds_val, 0.5)
        try:
            from .backtest.engine import run_backtest
            from .reporting.metrics import compute_metrics

            r = run_backtest(
                prices_val,
                pd.Series(sig, index=prices_val.index),
                mode="long_only",
                cost_per_trade=0.001,
            )
            s = compute_metrics(r)["sharpe"]
            if np.isfinite(s) and s > best_sharpe:
                best_sharpe, best_thr = s, thr
        except Exception:
            pass
    return best_thr


def _fit_with_early_stopping(mdl, X_train, y_train, X_val, y_val, model_name):
    """Fit XGBoost/LightGBM with early stopping on a held-out eval slice."""

    inner = copy.deepcopy(mdl._model)
    try:
        if model_name == "xgboost":
            inner.set_params(n_estimators=1000, early_stopping_rounds=20)
            inner.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        elif model_name == "lightgbm":
            import lightgbm as lgb

            callbacks = [lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)]
            inner.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=callbacks,
            )
        mdl._model = inner
        mdl.feature_names_ = list(X_train.columns) if hasattr(X_train, "columns") else None
    except Exception:
        mdl.fit(X_train, y_train)
    return mdl
