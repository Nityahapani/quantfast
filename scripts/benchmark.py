"""QuantFast benchmark script — called by GitHub Actions benchmark workflow."""

import time

import numpy as np
import pandas as pd

from quantfast.backtest.engine import run_backtest
from quantfast.data.synthetic import make_ohlcv
from quantfast.features.accuracy import compute_information_coefficient, winsorise
from quantfast.features.labeling import triple_barrier_labels
from quantfast.features.registry import REGISTRY, build_features
from quantfast.models import get_model

print("=== QuantFast Benchmark ===")
ohlcv = make_ohlcv(n=1000, seed=42)
feats = list(REGISTRY.keys())

t0 = time.perf_counter()
df = build_features(ohlcv.copy(), feats)
elapsed = time.perf_counter() - t0
print(f"Feature engineering ({len(feats)} features, 1000 days): {elapsed:.3f}s")

fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume"]]
df.dropna(inplace=True)
X = df[fc]
X_w = winsorise(X)

t0 = time.perf_counter()
labels = triple_barrier_labels(df["Close"], profit_target=0.02, stop_target=0.01)
elapsed = time.perf_counter() - t0
print(f"Triple-barrier labeling (1000 bars): {elapsed:.3f}s")

y = (df["Close"].pct_change() > 0).astype(int).reindex(X.index).fillna(0)

t0 = time.perf_counter()
ic = compute_information_coefficient(X_w, y)
elapsed = time.perf_counter() - t0
top5 = ic.abs().nlargest(5).round(3).to_dict()
print(f"IC calculation ({len(fc)} features): {elapsed:.3f}s  top-5={top5}")

for model_name in ["xgboost", "lightgbm", "ridge"]:
    t0 = time.perf_counter()
    get_model(model_name).fit(X_w, y)
    elapsed = time.perf_counter() - t0
    print(f"Train {model_name} ({len(X)} x {len(fc)}): {elapsed:.3f}s")

t0 = time.perf_counter()
run_backtest(df["Close"], pd.Series(np.random.rand(len(df)), index=df.index))
elapsed = time.perf_counter() - t0
print(f"Backtest (1000 days): {elapsed:.4f}s")
print("Benchmark: PASS")
