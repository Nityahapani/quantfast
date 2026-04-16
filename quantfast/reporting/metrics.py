"""
Comprehensive performance metrics for backtest results.
Includes per-trade hit rate (not misleading daily-return hit rate).
"""

import numpy as np
import pandas as pd


def compute_metrics(result_df: pd.DataFrame, periods_per_year: int = 252) -> dict:
    strat = result_df["strategy_return"].dropna()
    bnh = result_df["bnh_return"].dropna()
    pos = result_df["position"].dropna()

    def sharpe(returns):
        std = returns.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return float((returns.mean() / std) * np.sqrt(periods_per_year))

    def sortino(returns):
        downside = returns[returns < 0]
        if len(downside) == 0 or downside.std() == 0:
            return 0.0
        return float((returns.mean() / downside.std()) * np.sqrt(periods_per_year))

    def calmar(returns):
        ann = cagr(returns)
        mdd = abs(max_drawdown(returns))
        return ann / mdd if mdd > 0 else 0.0

    def max_drawdown(returns):
        cum = (1 + returns).cumprod()
        roll_max = cum.cummax()
        dd = (cum - roll_max) / roll_max.replace(0, np.nan)
        return float(dd.min()) if len(dd) > 0 else 0.0

    def max_drawdown_duration(returns):
        cum = (1 + returns).cumprod()
        roll_max = cum.cummax()
        in_dd = (cum < roll_max).astype(int)
        durations, count = [], 0
        for v in in_dd:
            if v:
                count += 1
            else:
                if count > 0:
                    durations.append(count)
                count = 0
        return int(max(durations)) if durations else 0

    def cagr(returns):
        cum = (1 + returns).prod()
        n_years = len(returns) / periods_per_year
        if n_years <= 0 or cum <= 0:
            return 0.0
        return float(cum ** (1 / n_years) - 1)

    def per_trade_hit_rate(positions, returns):
        """
        Hit rate computed per trade (entry to exit), not per daily return.
        A trade is a block of consecutive non-zero positions.
        """
        trades = []
        in_trade = False
        trade_ret = 0.0
        for p, r in zip(positions, returns):
            if p != 0 and not in_trade:
                in_trade = True
                trade_ret = 0.0
            if in_trade:
                trade_ret += float(r) if np.isfinite(r) else 0.0
            if p == 0 and in_trade:
                trades.append(trade_ret)
                in_trade = False
                trade_ret = 0.0
        if in_trade and trade_ret != 0:
            trades.append(trade_ret)
        if not trades:
            return float((returns > 0).mean())  # fallback
        return float(sum(t > 0 for t in trades) / len(trades))

    def profit_factor(returns):
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        return float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    def avg_win_loss_ratio(returns):
        wins = returns[returns > 0].mean() if (returns > 0).any() else 0
        losses = abs(returns[returns < 0].mean()) if (returns < 0).any() else 1e-6
        return float(wins / losses) if losses > 0 else 0.0

    def turnover(positions):
        return float(positions.diff().abs().mean() * periods_per_year)

    def volatility(returns):
        return float(returns.std() * np.sqrt(periods_per_year))

    def var_95(returns):
        return float(np.percentile(returns.dropna(), 5))

    def cvar_95(returns):
        v = var_95(returns)
        tail = returns[returns <= v]
        return float(tail.mean()) if len(tail) > 0 else v

    def omega_ratio(returns, threshold: float = 0.0):
        excess = returns - threshold / periods_per_year
        gains = excess[excess > 0].sum()
        losses = abs(excess[excess < 0].sum())
        return float(gains / losses) if losses > 0 else float("inf")

    return {
        "cagr": cagr(strat),
        "bnh_cagr": cagr(bnh),
        "total_return": float((1 + strat).prod() - 1),
        "bnh_total_return": float((1 + bnh).prod() - 1),
        "sharpe": sharpe(strat),
        "sortino": sortino(strat),
        "calmar": calmar(strat),
        "omega_ratio": omega_ratio(strat),
        "volatility": volatility(strat),
        "max_drawdown": max_drawdown(strat),
        "max_drawdown_duration": max_drawdown_duration(strat),
        "var_95": var_95(strat),
        "cvar_95": cvar_95(strat),
        "hit_rate": per_trade_hit_rate(pos, strat),
        "profit_factor": profit_factor(strat),
        "avg_win_loss_ratio": avg_win_loss_ratio(strat),
        "turnover": turnover(pos),
        "skewness": float(strat.skew()),
        "kurtosis": float(strat.kurtosis()),
        "n_days": len(strat),
    }
