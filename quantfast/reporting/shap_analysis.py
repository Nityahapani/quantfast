"""
SHAP-based feature analysis for model interpretability.
"""

import numpy as np
import pandas as pd


def compute_shap_values(model, X: pd.DataFrame, max_samples: int = 200):
    """
    Compute SHAP values for the given model and feature matrix.
    Returns a DataFrame of SHAP values with same columns as X.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("Install shap: pip install shap")

    X_sample = X.iloc[:max_samples] if len(X) > max_samples else X

    mdl = model._model if hasattr(model, "_model") else model

    try:
        explainer = shap.TreeExplainer(mdl)
        shap_vals = explainer.shap_values(X_sample)
        # For binary classification, TreeExplainer returns list [class0, class1]
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    except Exception:
        try:
            explainer = shap.LinearExplainer(mdl, X_sample)
            shap_vals = explainer.shap_values(X_sample)
        except Exception:
            explainer = shap.KernelExplainer(
                lambda x: (
                    mdl.predict_proba(x)[:, 1] if hasattr(mdl, "predict_proba") else mdl.predict(x)
                ),
                shap.sample(X_sample, 50),
            )
            shap_vals = explainer.shap_values(X_sample, nsamples=100)

    return pd.DataFrame(shap_vals, columns=X.columns)


def shap_importance(shap_df: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per feature — global importance."""
    return shap_df.abs().mean().sort_values(ascending=False)


def plot_shap_summary(
    shap_df: pd.DataFrame, X: pd.DataFrame, title: str = "SHAP Summary", save_path: str = None
):
    """Bar chart of mean |SHAP| per feature."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    importance = shap_importance(shap_df)
    top = importance.head(20)

    fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.35)))
    ax.barh(range(len(top)), top.values[::-1], align="center", color="steelblue")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index[::-1])
    ax.set_title(title)
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
