"""
Walk-forward cross-validation with expanding and sliding window modes.
Embargo period prevents leakage from autocorrelation.
"""

from typing import List, Tuple

import numpy as np


def walk_forward_splits(
    n: int,
    n_folds: int = 5,
    min_train_size: float = 0.5,
    embargo_pct: float = 0.01,
    expanding: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate walk-forward train/test index splits.

    Parameters
    ----------
    n              : Total number of samples
    n_folds        : Number of folds
    min_train_size : Fraction of n for the initial training set
    embargo_pct    : Fraction of n to skip between train end and test start
    expanding      : If True, train window expands each fold (recommended).
                     If False, uses a fixed sliding window.

    Returns
    -------
    List of (train_indices, test_indices) tuples, test strictly after train.
    """
    embargo = max(1, int(n * embargo_pct))
    min_train = int(n * min_train_size)
    remaining = n - min_train

    if remaining <= 0 or n_folds <= 0:
        raise ValueError("Not enough data for walk-forward splitting.")

    fold_size = max(1, remaining // n_folds)
    splits = []

    for i in range(n_folds):
        test_start = min_train + i * fold_size + embargo
        test_end = min(min_train + (i + 1) * fold_size + embargo, n)

        if test_start >= n or test_start >= test_end:
            break

        if expanding:
            # Expanding: train on everything before test window
            train_end = test_start - embargo
            train_idx = np.arange(0, max(1, train_end))
        else:
            # Sliding: fixed-size window ending just before test
            train_end = test_start - embargo
            train_start = max(0, train_end - min_train)
            train_idx = np.arange(train_start, train_end)

        test_idx = np.arange(test_start, test_end)

        if len(train_idx) > 10 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))

    if not splits:
        raise ValueError(
            "Could not create any walk-forward splits. " "Try reducing n_folds or embargo_pct."
        )

    return splits
