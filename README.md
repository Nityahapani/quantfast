# QuantFast

**Rapid ML backtesting for single stocks using free data.**
**v0.6.0** — Baseline+Overlay | Meta-labeling | Volatility-adjusted labels

## Install

```bash
pip install quantfast
pip install "ta>=0.10.1" catboost river  # optional enhanced deps
```

> Install from source: download zip, then `pip install -e ".[dev]"`

## One-line AutoPilot

```python
from quantfast import AutoPilot

result = AutoPilot("AAPL").run()
result.report()
```

AutoPilot automatically detects stock tier (mega-cap vs high-beta),
selects label method, searches 8 models, applies overlay framework,
and blends top-2 models when performance is close.

## Manual Pipeline

```python
from quantfast import Pipeline

# Standard usage
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             label_method="next_day", confidence_threshold=0.50)
p.add_features(["rsi", "macd", "atr", "volume_zscore", "lagged_returns",
                "bollinger", "weekly_rsi", "trend_strength"])
p.train(model="constrained_xgboost", n_folds=3)
results = p.backtest(position_sizing="vol_scaled", stop_loss=0.05)
results.report()
```

## New in v0.6.0 — Three structural frameworks

### 1. Baseline + Overlay

```python
# ML scales a persistent trend baseline instead of binary trade/no-trade
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             use_overlay=True,           # enable framework
             baseline_method="trend",    # "trend"|"momentum"|"risk_parity"|"constant"
             min_exposure=0.3,           # never below 30% long
             max_scale=1.5)             # up to 150% when bullish
p.add_features(["rsi", "macd", "atr", "vol_regime"])
p.train(model="dart_lightgbm", n_folds=3)
results = p.backtest(position_sizing="vol_scaled")
results.report()
```

### 2. Meta-labeling

```python
# Model learns to filter a primary signal — not predict direction
p = Pipeline(ticker="TSLA", start="2019-01-01", end="2024-01-01",
             use_meta_labeling=True,
             primary_signal_method="trend")  # "trend"|"momentum"|"mean_reversion"
p.add_features(["rsi", "macd", "atr", "volume_zscore", "realized_vol"])
p.train(model="catboost", n_folds=3)
results = p.backtest()
results.report()
```

### 3. Volatility-adjusted event labels

```python
# Only labels economically significant price moves — removes flat-market noise
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             use_vol_adjusted_labels=True,   # |return| > N * vol * sqrt(horizon)
             vol_multiplier=0.75,
             asymmetric_barriers=True,       # wider profit, tighter stop
             holding_period=5)
p.add_features(["rsi", "macd", "atr", "bollinger", "weekly_rsi"])
p.train(model="constrained_xgboost", n_folds=3)
results = p.backtest(position_sizing="vol_scaled")
results.report()
```

## All 14 Models

`xgboost`, `lightgbm`, `random_forest`, `extra_trees`, `gradient_boosting`,
`catboost`, `dart_lightgbm`, `constrained_xgboost`,
`ridge`, `lasso`, `elasticnet`, `logistic`,
`regime_conditional`, `online_adaptive_rf`

## All 44 Features

**Momentum:** rsi, macd, roc, adx, stochastic, lagged_returns
**Volatility:** bollinger, atr, realized_vol, parkinson_vol
**Volume:** volume_zscore, obv, vwap_deviation, vpt
**Price:** log_returns, zscore, hl_spread, gap
**Calendar/Regime:** calendar, regime, vol_regime, trend_strength, drawdown_state, support_resistance
**Sentiment:** pv_divergence, overnight_gap, momentum_divergence, candle_patterns, efficiency_ratio
**Microstructure:** amihud, roll_spread, kyle_lambda, volume_clock, clv
**Statistical:** autocorrelation, hurst, zscore_of_zscore, half_life
**Multi-timeframe:** weekly_rsi, weekly_macd, weekly_momentum, monthly_momentum, timeframe_divergence

## Validation

```python
from quantfast import block_permutation_test, deflated_sharpe_ratio, autopilot_confidence_score

# Block permutation test (preserves autocorrelation structure)
mc = block_permutation_test(results.result_df["strategy_return"], n_permutations=1000)
print(f"p-value: {mc['p_value']:.3f}  Significant: {mc['significant']}")

# Deflated Sharpe (adjusts for multiple testing)
dsr = deflated_sharpe_ratio(sharpe=results.metrics["sharpe"], n_trials=8, n_obs=600)
print(f"DSR: {dsr:.3f}")
```

## License

MIT
