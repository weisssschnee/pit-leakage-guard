from __future__ import annotations

import numpy as np
import pytest

from pit_leakage_guard import (
    LeakageViolationError,
    PurgedWalkForwardSplitter,
    assert_prefix_invariance,
    assert_zero_future_leakage,
    audit_dual_timestamps,
)


def _causal_diff_zscore(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    csum = np.cumsum(x, axis=0)
    csum2 = np.cumsum(x * x, axis=0)
    counts = np.arange(1, len(x) + 1, dtype=np.float64).reshape(-1, *([1] * (x.ndim - 1)))
    mean = csum / counts
    var = np.maximum(csum2 / counts - mean * mean, 0.0)
    out[1:] = (x[1:] - mean[:-1]) / (np.sqrt(var[:-1]) + 1e-8)
    return out


def _leaky_full_sample_zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)


def test_causal_transform_passes_future_and_prefix_checks() -> None:
    rng = np.random.default_rng(7)
    panel = rng.standard_normal((120, 16))
    rep = assert_zero_future_leakage(_causal_diff_zscore, panel, check_indices=[25, 60, 95])
    assert rep.passed and rep.max_abs_future_diff == 0.0
    worst_prefix = assert_prefix_invariance(_causal_diff_zscore, panel, check_indices=[30, 80])
    assert worst_prefix <= 1e-12


def test_leaky_normalization_and_future_nan_survivorship_bias_are_caught() -> None:
    rng = np.random.default_rng(11)
    panel = rng.standard_normal((80, 8))
    with pytest.raises(LeakageViolationError):
        assert_zero_future_leakage(_leaky_full_sample_zscore, panel, check_indices=[40])
    with pytest.raises(LeakageViolationError):
        assert_prefix_invariance(_leaky_full_sample_zscore, panel, check_indices=[40])

    # Future NaN delisting survivorship-bias filter must be caught!
    panel_delist = panel.copy()
    panel_delist[55:, 0] = np.nan
    survivorship_leaky = lambda x: np.where(~np.isnan(x[-1:]), x, 0.0)
    with pytest.raises(LeakageViolationError):
        assert_zero_future_leakage(survivorship_leaky, panel_delist, check_indices=[30])


def test_purged_walk_forward_enforces_gap_and_contiguous_oos() -> None:
    splitter = PurgedWalkForwardSplitter(n_splits=4, min_train_size=50, purge_bars=6, embargo_bars=2)
    folds = list(splitter.split(180))
    assert len(folds) == 4
    for fold in folds:
        assert int(fold.val_indices[0]) - (int(fold.train_indices[-1]) + 1) == 8
    all_val = np.concatenate([f.val_indices for f in folds])
    assert np.array_equal(all_val, np.arange(58, 180))

    with pytest.raises(ValueError):
        PurgedWalkForwardSplitter(max_train_size=0)
    with pytest.raises(ValueError):
        assert_prefix_invariance(_leaky_full_sample_zscore, np.ones((10, 2)), check_indices=[9])


def test_dual_timestamp_backfill_audit_and_validation() -> None:
    pub = np.array([1000.0, 2000.0, 3000.0, 4000.0])
    mod = np.array([1000.5, 1990.0, 3000.0 + 86400.0 * 10, 4000.0 + 3600.0])
    ing = np.array([1001.0, 1985.0, 3005.0, 4002.0])
    rep = audit_dual_timestamps(pub, mod, ingested_epoch_s=ing, edit_tolerance_s=2.0)
    assert rep.n_retroactive_edits == 2
    assert rep.n_clock_inversions == 1  # Record 1 has both mod<pub and ing<pub, counted once
    with pytest.raises(ValueError):
        audit_dual_timestamps(pub, mod, ingested_epoch_s=np.ones((4, 4)))
