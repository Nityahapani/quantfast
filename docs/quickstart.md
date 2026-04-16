# QuantFast v0.6.0 Quickstart

## Install

```bash
pip install quantfast
pip install "ta>=0.10.1" catboost river
```

## AutoPilot (one line)

```python
from quantfast import AutoPilot
result = AutoPilot("AAPL").run()
result.report()
```

## Manual Pipeline — standard

```python
from quantfast import Pipeline
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             label_method="next_day", confidence_threshold=0.50)
p.add_features(["rsi","macd","atr","volume_zscore","lagged_returns",
                "bollinger","weekly_rsi","trend_strength"])
p.train(model="constrained_xgboost", n_folds=3)
results = p.backtest(position_sizing="vol_scaled", stop_loss=0.05)
results.report()
```

## Overlay framework

```python
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             use_overlay=True, baseline_method="trend",
             min_exposure=0.3, max_scale=1.5)
p.add_features(["rsi","macd","atr","vol_regime","weekly_rsi"])
p.train(model="dart_lightgbm", n_folds=3)
results = p.backtest(position_sizing="vol_scaled")
results.report()
```

## Meta-labeling

```python
from quantfast import Pipeline, get_primary_signal, build_meta_labels
p = Pipeline(ticker="TSLA", start="2019-01-01", end="2024-01-01",
             use_meta_labeling=True, primary_signal_method="momentum")
p.add_features(["rsi","macd","atr","volume_zscore","realized_vol"])
p.train(model="catboost", n_folds=3)
results = p.backtest()
results.report()
```

## Volatility-adjusted labels

```python
p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01",
             use_vol_adjusted_labels=True, vol_multiplier=0.75,
             asymmetric_barriers=True, holding_period=5)
p.add_features(["rsi","macd","atr","bollinger","weekly_rsi"])
p.train(model="constrained_xgboost", n_folds=3)
results = p.backtest(position_sizing="vol_scaled")
results.report()
```

## Primary signals for meta-labeling

```python
from quantfast.features.metalabeling import (
    trend_filter_signal, momentum_breakout_signal,
    mean_reversion_signal, volatility_breakout_signal
)
```

## Standalone overlay

```python
from quantfast import build_overlay_positions, compute_baseline_exposure
import pandas as pd

baseline = compute_baseline_exposure(close, method="trend", min_exposure=0.3)
overlay = build_overlay_positions(close, model_probs, baseline_method="trend")
```
