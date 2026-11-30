"""Cross-validation schemes for financial time series.

Standard K-fold shuffles observations, so the model is trained on the future
and tested on the past, and overlapping labels leak information. Two fixes:

* **Walk-forward** (expanding window): train on [start, T), test on [T, T + k days),
  move forward. Mimics production: the model only ever sees the past.
* **Purging**: a label at time t uses returns up to t + h. Training rows whose
  label window overlaps the test period are removed.
* **Embargo** (Lopez de Prado, 2018, ch. 7): in K-fold, rows just *after* the
  test period are also removed from training, because features such as a
  60-minute rolling volatility still contain test-period information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def walk_forward_splits(index: pd.DatetimeIndex, n_folds: int = 5, test_days: int = 3,
                        horizon_minutes: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits on trading days, with purging before each test block."""
    days = pd.Index(index.normalize().unique())
    days = days[pd.Index(days).dayofweek < 5]  # Sunday evening minutes belong to Monday's session
    if len(days) < n_folds * test_days + 5:
        raise ValueError("Not enough days for the requested folds")
    first_test = len(days) - n_folds * test_days
    splits = []
    for k in range(n_folds):
        t_start = days[first_test + k * test_days]
        t_end = days[first_test + (k + 1) * test_days] if first_test + (k + 1) * test_days < len(days) else index.max() + pd.Timedelta("1min")
        purge_from = t_start - pd.Timedelta(minutes=horizon_minutes)
        train = np.flatnonzero(index < purge_from)
        test = np.flatnonzero((index >= t_start) & (index < t_end))
        splits.append((train, test))
    return splits


class PurgedKFold:
    """K-fold on contiguous time blocks with purging and embargo (for tuning)."""

    def __init__(self, n_splits: int = 5, horizon_minutes: int = 5, embargo_minutes: int = 60):
        self.n_splits, self.h, self.e = n_splits, horizon_minutes, embargo_minutes

    def split(self, index: pd.DatetimeIndex):
        blocks = np.array_split(np.arange(len(index)), self.n_splits)
        for b in blocks:
            t0, t1 = index[b[0]], index[b[-1]]
            before = index < t0 - pd.Timedelta(minutes=self.h)
            after = index > t1 + pd.Timedelta(minutes=self.h + self.e)
            yield np.flatnonzero(before | after), b
