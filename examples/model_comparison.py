"""
Compare multiple models on MSFT.
"""
from quantfast import Pipeline, compare

p = Pipeline(ticker="MSFT", start="2019-01-01", end="2024-01-01")
p.add_features(["rsi", "macd", "atr", "lagged_returns", "volume_zscore"])

compare(p, models=["xgboost", "lightgbm", "random_forest", "ridge"])
