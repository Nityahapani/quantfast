"""
Purged K-Fold with embargo — correct cross-validation for financial time series.

Prevents leakage by:
1. Purging:  removing training samples that overlap in time with test samples
2. Embargo: skipping N days after each test period before training resumes
"""

from itertools import combinations
from typing import List, Tuple

import numpy as np


def purged_kfold_splits(
    n: int,
    n_folds: int = 5,
    purge_pct: float = 0.01,
    embargo_pct: float = 0.01,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate purged K-Fold splits for time series data.

    Parameters
    ----------
    n           : Total number of samples
    n_folds     : Number of folds
    purge_pct   : Fraction of n to purge around test boundaries
    embargo_pct : Fraction of n to embargo after each test fold

    Returns
    -------
    List of (train_indices, test_indices) tuples
    """
    purge = max(1, int(n * purge_pct))
    embargo = max(1, int(n * embargo_pct))
    fold_size = n // n_folds
    splits = []

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < n_folds - 1 else n

        # Purge: exclude samples immediately around test window from training
        purge_start = max(0, test_start - purge)
        embargo_end = min(n, test_end + embargo)

        train_idx = np.concatenate(
            [
                np.arange(0, purge_start),
                np.arange(embargo_end, n),
            ]
        ).astype(int)

        test_idx = np.arange(test_start, test_end).astype(int)

        if len(train_idx) > 10 and len(test_idx) > 5:
            splits.append((train_idx, test_idx))

    return splits


def combinatorial_purged_splits(
    n: int,
    n_folds: int = 6,
    n_test_folds: int = 2,
    embargo_pct: float = 0.01,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Combinatorial Purged Cross-Validation (Lopez de Prado, 2018).
    Tests on multiple non-contiguous fold combinations simultaneously.
    Generates more backtest paths, reducing overfitting risk.
    """
    embargo = max(1, int(n * embargo_pct))
    fold_size = n // n_folds
    fold_bounds = [
        (i * fold_size, (i + 1) * fold_size if i < n_folds - 1 else n) for i in range(n_folds)
    ]

    splits = []
    for test_folds in combinations(range(n_folds), n_test_folds):
        test_idx = np.concatenate(
            [np.arange(fold_bounds[f][0], fold_bounds[f][1]) for f in test_folds]
        ).astype(int)

        train_parts = []
        for f in range(n_folds):
            if f in test_folds:
                continue
            start, end = fold_bounds[f]
            adj = any(
                abs(start - fold_bounds[tf][1]) <= embargo
                or abs(end - fold_bounds[tf][0]) <= embargo
                for tf in test_folds
            )
            if not adj:
                train_parts.append(np.arange(start, end))

        if train_parts:
            train_idx = np.concatenate(train_parts).astype(int)
            if len(train_idx) > 10 and len(test_idx) > 5:
                splits.append((train_idx, test_idx))

    return splits
