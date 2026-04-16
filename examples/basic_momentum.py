"""
Basic momentum strategy on AAPL using XGBoost.
"""
from quantfast import Pipeline

p = Pipeline(ticker="AAPL", start="2019-01-01", end="2024-01-01")
p.add_features(["rsi", "macd", "atr", "volume_zscore", "lagged_returns"])
p.train(model="xgboost", n_folds=5)
results = p.backtest()
results.report()
