"""Data quality checks and cleaning of raw tick data.

Every rule is counted in a quality report: on a desk, a data issue must be
documented, not silently fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_median(x: pd.Series, window: int) -> pd.Series:
    return x.rolling(window, center=True, min_periods=1).median()


def clean_ticks(df: pd.DataFrame, pip: float, spike_pips: float = 15.0,
                max_spread_mult: float = 20.0, gap_minutes: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Clean a tick DataFrame with columns ``ts, ask, bid, ask_volume, bid_volume``.

    Rules, in order:
    1. drop exact duplicates and sort by time;
    2. drop ticks outside market hours (Friday 22:00 - Sunday 22:00 UTC);
    3. drop crossed / locked quotes (bid >= ask) and non-positive prices;
    4. drop spread outliers (spread > ``max_spread_mult`` x rolling median spread);
    5. drop price spikes: mid more than ``spike_pips`` away from the rolling
       median of its neighbours (an isolated jump that immediately reverts);
    6. report - but keep - feed gaps longer than ``gap_minutes`` during market hours.
    """
    report = {"n_raw": len(df)}
    d = df.drop_duplicates().sort_values("ts", kind="mergesort").reset_index(drop=True)
    report["duplicates"] = report["n_raw"] - len(d)

    dow, h = d["ts"].dt.dayofweek, d["ts"].dt.hour
    closed = ((dow == 4) & (h >= 22)) | (dow == 5) | ((dow == 6) & (h < 22))
    report["outside_market_hours"] = int(closed.sum())
    d = d[~closed]

    bad = (d["bid"] >= d["ask"]) | (d["bid"] <= 0)
    report["crossed_or_invalid"] = int(bad.sum())
    d = d[~bad].reset_index(drop=True)

    spread = d["ask"] - d["bid"]
    wide = spread > max_spread_mult * _rolling_median(spread, 501)
    report["spread_outliers"] = int(wide.sum())
    d = d[~wide].reset_index(drop=True)

    mid = (d["ask"] + d["bid"]) / 2
    dev = (mid - _rolling_median(mid, 11)).abs() / pip
    spike = dev > spike_pips
    report["price_spikes"] = int(spike.sum())
    d = d[~spike].reset_index(drop=True)

    dt = d["ts"].diff().dt.total_seconds() / 60
    prev = d["ts"].shift()
    weekend_gap = prev.dt.dayofweek.isin([4, 5, 6]) & (dt > 24 * 60)
    gaps = d.loc[(dt > gap_minutes) & ~weekend_gap, "ts"]
    report["feed_gaps"] = [
        {"from": str(prev[i]), "to": str(d["ts"][i]), "minutes": round(float(dt[i]), 1)} for i in gaps.index
    ]
    report["n_clean"] = len(d)
    report["share_removed"] = 1 - len(d) / report["n_raw"]
    return d, report


def add_mid_spread(df: pd.DataFrame, pip: float) -> pd.DataFrame:
    out = df.copy()
    out["mid"] = (out["ask"] + out["bid"]) / 2
    out["spread_pips"] = (out["ask"] - out["bid"]) / pip
    return out
