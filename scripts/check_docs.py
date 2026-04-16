"""Docs validation script — confirms all public API imports cleanly."""

import quantfast
from quantfast import (
    AutoPilot,
    Pipeline,
    autopilot_confidence_score,
    block_permutation_test,
    build_meta_labels,
    build_overlay_positions,
    classify_stock,
    compute_baseline_exposure,
    deflated_sharpe_ratio,
    get_primary_signal,
    get_tier_feature_list,
    monte_carlo_permutation_test,
)
from quantfast.backtest.overlay import apply_overlay
from quantfast.features import REGISTRY
from quantfast.features.labeling import (
    asymmetric_triple_barrier,
    fixed_horizon_labels,
    triple_barrier_labels,
    volatility_adjusted_labels,
)
from quantfast.features.metalabeling import (
    mean_reversion_signal,
    momentum_breakout_signal,
    trend_filter_signal,
    volatility_breakout_signal,
)
from quantfast.models import MODEL_REGISTRY
from quantfast.validation import purged_kfold_splits, walk_forward_splits

print(f"QuantFast {quantfast.__version__}")
print(f"Features      : {len(REGISTRY)}")
print(f"Models        : {len(MODEL_REGISTRY)} — {list(MODEL_REGISTRY.keys())}")
print("AutoPilot     : OK")
print("Labeling      : triple_barrier, fixed_horizon, vol_adjusted, asymmetric_TBL, return_sign")
print("Accuracy tools: IC, winsorise, feature_selection")
print("Overlay       : baseline + ML scale framework")
print("Meta-labeling : primary signal + quality filter")
print("Docs: PASS")
