"""Simple, honest trading backtest of the direction signal.

Rules: every ``horizon`` minutes (non-overlapping trades), take a position
+1 / -1 if ``P(up) - P(down)`` exceeds ``threshold``, hold for ``horizon``
minutes, then close. Each round trip pays the full bid/ask spread (cross
half-spread in, half-spread out). Results are reported gross and net:
an eFX signal that does not survive the spread is not a signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def backtest_direction(pred: pd.DataFrame, horizon: int, threshold: float = 0.05,
                       cost_multiplier: float = 1.0) -> dict:
    """``pred`` needs columns ``score`` (P(up) - P(down)), ``y_ret_pips``, ``spread_now``."""
    p = pred.iloc[::horizon].copy()
    p["position"] = np.where(p["score"] > threshold, 1, np.where(p["score"] < -threshold, -1, 0))
    traded = p["position"] != 0
    p["gross_pips"] = p["position"] * p["y_ret_pips"]
    p["cost_pips"] = traded * p["spread_now"] * cost_multiplier
    p["net_pips"] = p["gross_pips"] - p["cost_pips"]
    daily = p.groupby(p.index.normalize())[["gross_pips", "net_pips"]].sum()

    def sharpe(x):
        return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else np.nan

    t = p[traded]
    return {
        "n_trades": int(traded.sum()),
        "hit_ratio": float((t["gross_pips"] > 0).mean()) if len(t) else np.nan,
        "avg_gross_pips_per_trade": float(t["gross_pips"].mean()) if len(t) else np.nan,
        "avg_cost_pips_per_trade": float(t["cost_pips"].mean()) if len(t) else np.nan,
        "total_gross_pips": float(p["gross_pips"].sum()),
        "total_net_pips": float(p["net_pips"].sum()),
        "sharpe_gross": sharpe(daily["gross_pips"]),
        "sharpe_net": sharpe(daily["net_pips"]),
        "equity": p[["gross_pips", "net_pips"]].cumsum(),
    }
