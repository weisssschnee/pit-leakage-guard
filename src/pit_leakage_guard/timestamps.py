from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TimestampAuditReport:
    n_records: int
    n_retroactive_edits: int
    retroactive_rate: float
    p90_edit_lag_seconds: float
    n_clock_inversions: int


def audit_dual_timestamps(
    published_epoch_s: np.ndarray,
    modified_epoch_s: np.ndarray,
    ingested_epoch_s: np.ndarray | None = None,
    edit_tolerance_s: float = 2.0,
) -> TimestampAuditReport:
    """Audit event/news feeds for retroactive backfills (`modified_ts > published_ts`) and clock inversions."""
    if edit_tolerance_s < 0:
        raise ValueError("edit_tolerance_s must be non-negative.")
    pub = np.asarray(published_epoch_s, dtype=np.float64)
    mod = np.asarray(modified_epoch_s, dtype=np.float64)
    if pub.shape != mod.shape or pub.ndim != 1:
        raise ValueError("published_epoch_s and modified_epoch_s must be 1D arrays of identical shape.")
    if not (np.all(np.isfinite(pub)) and np.all(np.isfinite(mod))):
        raise ValueError("published_epoch_s and modified_epoch_s must contain only finite timestamps.")

    n = len(pub)
    if n == 0:
        return TimestampAuditReport(0, 0, 0.0, 0.0, 0)

    tol = float(edit_tolerance_s)
    lags = mod - pub
    retro_mask = lags > tol
    n_retro = int(np.sum(retro_mask))
    p90_lag = float(np.percentile(lags[retro_mask], 90)) if n_retro > 0 else 0.0

    inv_mask = lags < -tol
    if ingested_epoch_s is not None:
        ing = np.asarray(ingested_epoch_s, dtype=np.float64)
        if ing.shape != pub.shape or not np.all(np.isfinite(ing)):
            raise ValueError("ingested_epoch_s must be a finite 1D array matching published_epoch_s.")
        inv_mask = inv_mask | (ing < pub - tol)

    return TimestampAuditReport(
        n_records=n,
        n_retroactive_edits=n_retro,
        retroactive_rate=n_retro / n,
        p90_edit_lag_seconds=p90_lag,
        n_clock_inversions=int(np.sum(inv_mask)),
    )
