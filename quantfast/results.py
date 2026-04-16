"""
BacktestResult — holds all backtest output and exposes report/plot methods.
"""

import numpy as np
import pandas as pd

from .reporting.metrics import compute_metrics
from .reporting.plots import plot_drawdown, plot_equity_curve, plot_feature_importance


class BacktestResult:
    def __init__(
        self,
        result_df,
        metrics,
        ticker,
        model_name,
        feature_list,
        fold_metrics=None,
        feature_importance=None,
        fold_ics=None,
    ):
        self.result_df = result_df
        self.metrics = metrics
        self.ticker = ticker
        self.model_name = model_name
        self.feature_list = feature_list
        self.fold_metrics = fold_metrics or []
        self.feature_importance = feature_importance or {}
        self.fold_ics = fold_ics or []
        self.fold_importances: list = []

    def feature_importance_stability(self):
        """Return mean/std of feature importance across folds. High CV = regime-dependent."""

        if not self.fold_importances:
            return pd.DataFrame()
        df = pd.DataFrame(self.fold_importances).fillna(0)
        result = pd.DataFrame(
            {
                "mean": df.mean(),
                "std": df.std(),
                "cv": df.std() / df.mean().replace(0, float("nan")),
            }
        ).sort_values("mean", ascending=False)
        result["stable"] = result["cv"] < 1.0
        return result

    def report(self):
        m = self.metrics
        feat_names = [f if isinstance(f, str) else f.__name__ for f in self.feature_list]
        print()
        print("─" * 52)
        print("  QuantFast Backtest Report")
        print("─" * 52)
        print(f"  Ticker        : {self.ticker}")
        print(f"  Model         : {self.model_name}")
        print(
            f"  Features      : {len(feat_names)}"
            f" ({', '.join(feat_names[:5])}"
            f"{'...' if len(feat_names) > 5 else ''})"
        )
        print(f"  Days tested   : {m['n_days']}")
        print()
        print(
            f"  Annualized Return  : {m['cagr']*100:+.2f}%"
            f"   (Buy & Hold: {m['bnh_cagr']*100:+.2f}%)"
        )
        print(
            f"  Total Return       : {m['total_return']*100:+.2f}%"
            f"   (Buy & Hold: {m['bnh_total_return']*100:+.2f}%)"
        )
        print(f"  Sharpe Ratio       : {m['sharpe']:.3f}")
        print(f"  Sortino Ratio      : {m['sortino']:.3f}")
        print(f"  Calmar Ratio       : {m['calmar']:.3f}")
        print(f"  Max Drawdown       : {m['max_drawdown']*100:.2f}%")
        print(f"  Max DD Duration    : {m['max_drawdown_duration']} days")
        print(f"  Hit Rate (trade)   : {m['hit_rate']*100:.1f}%")
        print(f"  Profit Factor      : {m['profit_factor']:.2f}")
        print(f"  Turnover           : {m['turnover']:.1f}x/yr")
        print(f"  Volatility (ann.)  : {m['volatility']*100:.1f}%")
        print(f"  VaR 95%            : {m['var_95']*100:.2f}%")
        print(f"  CVaR 95%           : {m['cvar_95']*100:.2f}%")
        print()
        if self.fold_metrics:
            print(f"  Walk-forward folds : {len(self.fold_metrics)}")
            fold_sharpes = [round(f.get("sharpe", 0), 2) for f in self.fold_metrics]
            print(f"  Fold Sharpes       : {fold_sharpes}")
            print(f"  Mean Fold Sharpe   : {np.mean(fold_sharpes):.3f}")
        if self.fold_ics:
            mean_ic = np.mean([abs(ic) for ic in self.fold_ics])
            print(f"  Fold ICs           : {self.fold_ics}")
            print(f"  Mean |IC|          : {mean_ic:.3f}")
            from .features.accuracy import backtest_overfitting_probability

            pbo = backtest_overfitting_probability([f.get("sharpe", 0) for f in self.fold_metrics])
            print(f"  Overfit Prob (PBO) : {pbo*100:.0f}%")
        print("─" * 52)
        print()

    def plot_equity_curve(self, save_path=None):
        return plot_equity_curve(
            self.result_df,
            title=f"{self.ticker} — {self.model_name} Equity Curve",
            save_path=save_path,
        )

    def plot_drawdown(self, save_path=None):
        return plot_drawdown(
            self.result_df,
            title=f"{self.ticker} — {self.model_name} Drawdown",
            save_path=save_path,
        )

    def plot_feature_importance(self, save_path=None):
        return plot_feature_importance(
            self.feature_importance,
            title=f"{self.model_name} Feature Importance",
            save_path=save_path,
        )

    def to_dict(self):
        return self.metrics
