"""Forecast evaluation metrics and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import log_loss, roc_auc_score


def qlike(y_log_true, y_log_pred) -> float:
    """QLIKE loss on variances (Patton, 2011): robust to noise in the RV proxy.

    L = RV / F - log(RV / F) - 1, averaged; 0 for a perfect forecast.
    """
    ratio = np.exp(np.asarray(y_log_true) - np.asarray(y_log_pred))
    return float(np.mean(ratio - np.log(ratio) - 1))


def qlike_series(y_log_true, y_log_pred) -> np.ndarray:
    ratio = np.exp(np.asarray(y_log_true) - np.asarray(y_log_pred))
    return ratio - np.log(ratio) - 1


def mse(y, p) -> float:
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def r2_oos(y, pred, bench) -> float:
    """Out-of-sample R^2 relative to a benchmark forecast (> 0 = beats benchmark)."""
    y, pred, bench = map(np.asarray, (y, pred, bench))
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - bench) ** 2))


def diebold_mariano(loss_a, loss_b, horizon: int = 1) -> dict:
    """DM test of equal predictive accuracy, HAC variance (Newey-West, h-1 lags).

    Negative statistic = model A has lower loss. Overlapping h-step targets
    create autocorrelated loss differentials, hence the HAC correction.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    dc = d - d.mean()
    lags = max(horizon - 1, 1) * 3  # a little extra for intraday persistence
    var = dc @ dc / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        var += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return {"dm_stat": float(stat), "p_value": float(2 * norm.sf(abs(stat))), "mean_diff": float(d.mean())}


def classification_metrics(y, proba: np.ndarray, classes) -> dict:
    """Log-loss, accuracy and up-vs-down AUC for the 3-class direction target."""
    y = np.asarray(y)
    classes = list(classes)
    out = {
        "log_loss": float(log_loss(y, proba, labels=classes)),
        "accuracy": float(np.mean(np.asarray(classes)[proba.argmax(axis=1)] == y)),
    }
    if 1 in classes and -1 in classes:
        mask = y != 0
        score = proba[:, classes.index(1)] - proba[:, classes.index(-1)]
        out["auc_up_vs_down"] = float(roc_auc_score(y[mask] == 1, score[mask]))
    return out


def by_group(df: pd.DataFrame, group: str, fn, *cols) -> pd.Series:
    return df.groupby(group).apply(lambda g: fn(*(g[c] for c in cols)))
