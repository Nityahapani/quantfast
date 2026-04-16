"""
Long-short strategy on TSLA using LightGBM.
"""
from quantfast import Pipeline

p = Pipeline(ticker="TSLA", start="2019-01-01", end="2024-01-01", mode="long_short")
p.add_features(["rsi", "macd", "bollinger", "realized_vol", "lagged_returns", "zscore"])
p.train(model="lightgbm", n_folds=5)
results = p.backtest(cost_per_trade=0.001)
results.report()
