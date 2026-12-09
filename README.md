# pit-leakage-guard

[![CI](https://github.com/weisssschnee/pit-leakage-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/weisssschnee/pit-leakage-guard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

Point-in-time (PIT) verification primitives for quantitative time-series and cross-sectional panels.

Backtest inflation rarely comes from intentional cheating; it usually enters through subtle engineering leaks: centered rolling windows, full-sample normalization, retroactive entity-tag backfills in news/fundamental feeds, or overlapping multi-period labels across validation folds. `pit-leakage-guard` turns these failure modes into fast, deterministic unit-test assertions.

## Core Capabilities

1. **Future-Perturbation Zero-Leakage Assertion (`assert_zero_future_leakage`)**: Perturbs panel observations strictly after decision index $t$ (`X[t+1:]`) with adversarial shocks and verifies bitwise/numerical invariance (`future_diff <= atol`) of all historical signals up to $t$.
2. **Causal Prefix Streaming Equivalence (`assert_prefix_invariance`)**: Verifies that batch evaluation over `[0..T]` matches step-by-step causal prefix evaluation over `[0..t]` for tested checkpoints.
3. **Purged & Embargoed Walk-Forward Splitter (`PurgedWalkForwardSplitter`)**: Expanding or rolling walk-forward cross-validation that strips training observations whose forward return horizon overlaps validation start (`purge_bars`) and enforces serial-correlation cooldown (`purge_bars + embargo_bars`) while preserving contiguous OOS validation folds.
4. **Dual-Timestamp Retroactive Backfill Auditor (`audit_dual_timestamps`)**: Detects lookahead contamination in news wire, filing, and fundamental records where `modified_ts > published_ts` (retroactive edits) or `ingested_ts < published_ts` (clock inversions).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
```

```python
import numpy as np
from pit_leakage_guard import (
    PurgedWalkForwardSplitter,
    assert_zero_future_leakage,
)

def causal_ewm_zscore(panel: np.ndarray, halflife: float = 10.0) -> np.ndarray:
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    out = np.zeros_like(panel, dtype=np.float64)
    mean = panel[0].copy()
    var = np.ones_like(mean)
    for t in range(1, len(panel)):
        diff = panel[t] - mean
        mean = mean + alpha * diff
        var = (1.0 - alpha) * (var + alpha * diff * diff)
        out[t] = (panel[t] - mean) / (np.sqrt(var) + 1e-8)
    return out

rng = np.random.default_rng(42)
X = rng.standard_normal((240, 32))

# Raises LeakageViolationError immediately if any future row leaks into t <= 120
report = assert_zero_future_leakage(causal_ewm_zscore, X, check_indices=[60, 120, 180])
assert report.max_abs_future_diff == 0.0

splitter = PurgedWalkForwardSplitter(n_splits=4, min_train_size=80, purge_bars=5, embargo_bars=3)
for fold in splitter.split(n_samples=240):
    assert fold.train_indices[-1] + 5 < fold.val_indices[0]
```
