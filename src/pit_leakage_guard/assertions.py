from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np


class LeakageViolationError(AssertionError):
    """Raised when a signal or feature transform violates causal point-in-time invariance."""


@dataclass(frozen=True)
class LeakageReport:
    checked_indices: tuple[int, ...]
    max_abs_future_diff: float
    passed: bool


def _max_causal_diff(a: np.ndarray, b: np.ndarray, label: str, t: int) -> float:
    if a.shape != b.shape:
        raise LeakageViolationError(f"{label} shape mismatch at t={t}: {a.shape} vs {b.shape}.")
    if np.any(np.isnan(a) ^ np.isnan(b)):
        raise LeakageViolationError(f"{label} NaN-mask leakage detected at t={t}.")
    inf_a = np.isinf(a)
    inf_b = np.isinf(b)
    if np.any(inf_a ^ inf_b) or np.any(np.sign(a[inf_a]) != np.sign(b[inf_a])):
        raise LeakageViolationError(f"{label} Inf-mask leakage detected at t={t}.")
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.any(finite):
        return 0.0
    return float(np.max(np.abs(a[finite] - b[finite])))


def assert_zero_future_leakage(
    transform_fn: Callable[[np.ndarray], np.ndarray],
    panel: np.ndarray,
    check_indices: Sequence[int] | None = None,
    n_trials: int = 3,
    atol: float = 0.0,
    seed: int = 17,
) -> LeakageReport:
    """Verify that perturbing values and missingness masks in `panel[t+1:]` has zero effect on `output[:t+1]`."""
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim < 1 or len(arr) < 4:
        raise ValueError("panel must have at least 4 time steps along axis 0.")

    T = arr.shape[0]
    if check_indices is None:
        check_indices = [T // 4, T // 2, (3 * T) // 4]

    clean_indices = tuple(sorted({int(i) for i in check_indices if 0 <= int(i) < T - 1}))
    if not clean_indices:
        raise ValueError("No valid check_indices strictly before T - 1.")

    baseline = np.asarray(transform_fn(arr.copy()), dtype=np.float64)
    if baseline.shape[0] != T:
        raise ValueError(f"transform_fn changed time length from {T} to {baseline.shape[0]}.")

    rng = np.random.default_rng(seed)
    finite_vals = arr[np.isfinite(arr)]
    std_val = float(np.std(finite_vals)) if len(finite_vals) > 0 else 1.0
    scale = std_val if np.isfinite(std_val) and std_val > 0 else 1.0
    has_nonfinite = bool(np.any(~np.isfinite(arr)))
    max_diff = 0.0

    for t in clean_indices:
        base_prefix = baseline[: t + 1]
        trials = max(2 if has_nonfinite else 1, int(n_trials))
        for trial in range(trials):
            mutated = arr.copy()
            fut = mutated[t + 1 :]
            shock = rng.normal(loc=10.0 * (trial + 1) * scale, scale=5.0 * scale, size=fut.shape)
            # Replace future NaNs/Infs with finite shocks so delisting/survivorship lookaheads are exposed
            fut_clean = np.where(np.isfinite(fut), fut + shock, shock)
            if has_nonfinite and trial % 2 == 1:
                # Also inject synthetic future NaNs when transform operates on panels with missing values
                nan_drop = rng.random(size=fut.shape) < 0.35
                fut_clean = np.where(nan_drop, np.nan, fut_clean)
            mutated[t + 1 :] = fut_clean

            cand = np.asarray(transform_fn(mutated), dtype=np.float64)[: t + 1]
            diff_f = _max_causal_diff(base_prefix, cand, "Future", t)
            max_diff = max(max_diff, diff_f)
            if diff_f > atol:
                raise LeakageViolationError(
                    f"Future lookahead detected at t={t}: max_abs_diff={diff_f:.3e} > atol={atol:.3e}"
                )

    return LeakageReport(checked_indices=clean_indices, max_abs_future_diff=max_diff, passed=True)


def assert_prefix_invariance(
    transform_fn: Callable[[np.ndarray], np.ndarray],
    panel: np.ndarray,
    check_indices: Sequence[int] | None = None,
    atol: float = 1e-12,
) -> float:
    """Verify that `transform_fn(panel)[:t+1]` equals `transform_fn(panel[:t+1])` for `1 <= t < T - 1`."""
    arr = np.asarray(panel, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] < 4:
        raise ValueError("panel must have at least 4 time steps along axis 0.")
    T = arr.shape[0]
    if check_indices is None:
        check_indices = [max(1, T // 3), max(2, (2 * T) // 3)]

    clean_indices = tuple(sorted({int(t) for t in check_indices if 1 <= int(t) < T - 1}))
    if not clean_indices:
        raise ValueError("No valid check_indices in [1, T - 2].")

    full_out = np.asarray(transform_fn(arr.copy()), dtype=np.float64)
    worst = 0.0
    for ti in clean_indices:
        prefix_out = np.asarray(transform_fn(arr[: ti + 1].copy()), dtype=np.float64)
        sub_full = full_out[: ti + 1]
        d = _max_causal_diff(prefix_out, sub_full, "Prefix", ti)
        worst = max(worst, d)
        if d > atol:
            raise LeakageViolationError(
                f"Prefix invariance violated at t={ti}: max_abs_diff={d:.3e} > atol={atol:.3e}"
            )
    return worst
