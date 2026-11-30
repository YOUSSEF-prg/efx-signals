"""Aggregation of ticks into bars.

* **Time bars** (e.g. 1 minute): the standard input for most models.
* **Tick bars / volume bars** (Lopez de Prado, ch. 2): sample more often when
  the market is active, which gives returns closer to i.i.d. normal.

Realised variance inside a bar is computed from mid returns sampled every
``rv_sampling`` seconds rather than tick-by-tick: tick-by-tick returns are
dominated by bid/ask bounce and rounding noise (microstructure noise).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_bars(ticks: pd.DataFrame, freq: str = "1min", rv_sampling: str = "10s") -> pd.DataFrame:
    """Return OHLC of mid, realised variance, spread, activity and imbalance per bar.

    ``ticks`` needs ``ts, mid, spread_pips, ask_volume, bid_volume``.
    Bars with no tick are dropped (market closed or feed gap).
    """
    t = ticks.set_index("ts")
    g = t.resample(freq)
    bars = pd.DataFrame(
        {
            "open": g["mid"].first(),
            "high": g["mid"].max(),
            "low": g["mid"].min(),
            "close": g["mid"].last(),
            "n_ticks": g["mid"].size(),
            "spread_mean": g["spread_pips"].mean(),
            "bid_volume": g["bid_volume"].sum(),
            "ask_volume": g["ask_volume"].sum(),
        }
    )
    # realised variance from sparse-sampled log mid returns
    sampled = t["mid"].resample(rv_sampling).last().ffill()
    r2 = np.log(sampled).diff() ** 2
    bars["rv"] = r2.resample(freq).sum()
    bars = bars[bars["n_ticks"] > 0].copy()
    bars["imbalance"] = (bars["bid_volume"] - bars["ask_volume"]) / (bars["bid_volume"] + bars["ask_volume"])
    return bars


def tick_bars(ticks: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    """One bar every ``n`` ticks."""
    grp = np.arange(len(ticks)) // n
    g = ticks.groupby(grp)
    return pd.DataFrame(
        {"ts": g["ts"].last(), "open": g["mid"].first(), "high": g["mid"].max(),
         "low": g["mid"].min(), "close": g["mid"].last()}
    )


def volume_bars(ticks: pd.DataFrame, volume_per_bar: float) -> pd.DataFrame:
    """One bar every ``volume_per_bar`` of cumulated quoted volume."""
    vol = (ticks["ask_volume"] + ticks["bid_volume"]).cumsum()
    grp = (vol // volume_per_bar).astype(int)
    g = ticks.groupby(grp.to_numpy())
    return pd.DataFrame(
        {"ts": g["ts"].last(), "open": g["mid"].first(), "high": g["mid"].max(),
         "low": g["mid"].min(), "close": g["mid"].last()}
    )
