from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator
import numpy as np


@dataclass(frozen=True)
class FoldIndices:
    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    purge_bars: int
    embargo_bars: int


class PurgedWalkForwardSplitter:
    """Contiguous OOS walk-forward splitter enforcing a `purge_bars + embargo_bars` train-to-val separation."""

    def __init__(
        self,
        n_splits: int = 5,
        min_train_size: int = 60,
        purge_bars: int = 1,
        embargo_bars: int = 0,
        max_train_size: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if min_train_size < 1:
            raise ValueError("min_train_size must be >= 1")
        if purge_bars < 0 or embargo_bars < 0:
            raise ValueError("purge_bars and embargo_bars must be >= 0")
        if max_train_size is not None and int(max_train_size) < 1:
            raise ValueError("max_train_size must be >= 1 when specified")
        self.n_splits = int(n_splits)
        self.min_train_size = int(min_train_size)
        self.purge_bars = int(purge_bars)
        self.embargo_bars = int(embargo_bars)
        self.max_train_size = int(max_train_size) if max_train_size is not None else None

    def split(self, n_samples: int) -> Iterator[FoldIndices]:
        n = int(n_samples)
        gap = self.purge_bars + self.embargo_bars
        first_val_start = self.min_train_size + gap
        remaining = n - first_val_start
        if remaining < self.n_splits:
            raise ValueError(
                f"Not enough samples ({n}) for min_train_size={self.min_train_size}, "
                f"purge_bars={self.purge_bars}, embargo_bars={self.embargo_bars}, and n_splits={self.n_splits}."
            )

        val_size = remaining // self.n_splits
        for k in range(self.n_splits):
            val_start = first_val_start + k * val_size
            val_end = n if k == self.n_splits - 1 else val_start + val_size

            train_end_excl = val_start - gap
            if train_end_excl <= 0:
                raise ValueError(f"Fold {k} leaves empty training window after purge+embargo gap.")
            train_start = 0
            if self.max_train_size is not None:
                train_start = max(0, train_end_excl - self.max_train_size)

            yield FoldIndices(
                fold_id=k,
                train_indices=np.arange(train_start, train_end_excl, dtype=np.int64),
                val_indices=np.arange(val_start, val_end, dtype=np.int64),
                purge_bars=self.purge_bars,
                embargo_bars=self.embargo_bars,
            )
