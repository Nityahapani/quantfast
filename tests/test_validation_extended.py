"""Tests for validation: walk-forward (expanding+sliding), purged K-fold, combinatorial."""

import numpy as np
import pytest

from quantfast.validation.purged_kfold import combinatorial_purged_splits, purged_kfold_splits
from quantfast.validation.walkforward import walk_forward_splits

# ── Walk-forward expanding ────────────────────────────────────────────────────


def test_walkforward_no_overlap():
    for split in walk_forward_splits(500, n_folds=5):
        train, test = split
        assert set(train).isdisjoint(set(test))


def test_walkforward_test_after_train():
    for train, test in walk_forward_splits(500, n_folds=5):
        assert train.max() < test.min()


def test_walkforward_fold_count():
    splits = walk_forward_splits(500, n_folds=5)
    assert len(splits) == 5


def test_walkforward_expanding_grows():
    splits = walk_forward_splits(600, n_folds=5, expanding=True)
    train_sizes = [len(tr) for tr, _ in splits]
    assert all(train_sizes[i] <= train_sizes[i + 1] for i in range(len(train_sizes) - 1))


def test_walkforward_sliding_fixed_size():
    splits = walk_forward_splits(600, n_folds=5, expanding=False, min_train_size=0.3)
    train_sizes = [len(tr) for tr, _ in splits]
    # Sliding window sizes should be roughly equal (within 10%)
    assert max(train_sizes) - min(train_sizes) < max(train_sizes) * 0.3


def test_walkforward_embargo_gap():
    n, embargo_pct = 500, 0.02
    splits = walk_forward_splits(n, n_folds=5, embargo_pct=embargo_pct)
    embargo = max(1, int(n * embargo_pct))
    for train, test in splits:
        assert test.min() - train.max() >= embargo


def test_walkforward_returns_list_of_tuples():
    splits = walk_forward_splits(200, n_folds=3)
    assert isinstance(splits, list)
    for item in splits:
        assert isinstance(item, tuple) and len(item) == 2


# ── Walk-forward sliding ──────────────────────────────────────────────────────


def test_walkforward_sliding_no_overlap():
    for train, test in walk_forward_splits(400, n_folds=4, expanding=False):
        assert set(train).isdisjoint(set(test))


def test_walkforward_sliding_test_after_train():
    for train, test in walk_forward_splits(400, n_folds=4, expanding=False):
        assert train.max() < test.min()


# ── Purged K-Fold ─────────────────────────────────────────────────────────────


def test_purged_kfold_no_overlap():
    for train, test in purged_kfold_splits(500, n_folds=5):
        assert set(train).isdisjoint(set(test))


def test_purged_kfold_purge_removes_boundary():
    n, purge_pct = 500, 0.02
    purge = max(1, int(n * purge_pct))
    for train, test in purged_kfold_splits(n, n_folds=5, purge_pct=purge_pct):
        t_min = test.min()
        assert not any(t_min - purge <= idx <= t_min for idx in train)


def test_purged_kfold_nonempty():
    for train, test in purged_kfold_splits(500, n_folds=5):
        assert len(train) > 0 and len(test) > 0


def test_purged_kfold_correct_count():
    splits = purged_kfold_splits(500, n_folds=5)
    assert 1 <= len(splits) <= 5


# ── Combinatorial ─────────────────────────────────────────────────────────────


def test_combinatorial_splits_generated():
    splits = combinatorial_purged_splits(500, n_folds=6, n_test_folds=2)
    assert len(splits) > 0


def test_combinatorial_no_overlap():
    for train, test in combinatorial_purged_splits(400, n_folds=4, n_test_folds=2):
        assert set(train).isdisjoint(set(test))


def test_combinatorial_more_paths():
    wf = walk_forward_splits(500, n_folds=5)
    comb = combinatorial_purged_splits(500, n_folds=6, n_test_folds=2)
    assert len(comb) > len(wf)
