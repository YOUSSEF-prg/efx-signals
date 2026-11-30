"""Feature engineering and targets on 1-minute bars.

Timing convention (critical to avoid look-ahead bias): a bar labelled ``t``
covers ``[t, t + 1 min)``. Features at row ``t`` only use bars up to and
including ``t``, i.e. information available at ``t + 1 min``. Targets at row
``t`` use bars ``t+1 .. t+h`` only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-14
SESSIONS = {"asia": (0, 7), "london": (7, 16), "newyork": (12, 21), "overlap": (12, 16)}


def to_minute_grid(bars: pd.DataFrame) -> pd.DataFrame:
    """Reindex on a regular 1-minute grid during market hours.

    Feed gaps become NaN rows, so rolling windows count *minutes*, not bars.
    """
    idx = pd.date_range(bars.index.min(), bars.index.max(), freq="1min")
    dow, h = idx.dayofweek, idx.hour
    closed = ((dow == 4) & (h >= 22)) | (dow == 5) | ((dow == 6) & (h < 22))
    return bars.reindex(idx[~closed])


def _log_rv(rv: pd.Series, w: int) -> pd.Series:
    return np.log(rv.rolling(w, min_periods=max(1, w // 2)).sum() + EPS)


def microstructure_features(bars: pd.DataFrame, pip: float) -> pd.DataFrame:
    b = bars
    lc = np.log(b["close"])
    f = pd.DataFrame(index=b.index)
    for w in (1, 5, 15, 60):
        f[f"ret_{w}"] = (lc - lc.shift(w)) / pip * b["close"]  # in pips (approx.)
    for w in (1, 5, 15, 60, 240, 1440):
        f[f"logrv_{w}"] = _log_rv(b["rv"], w)
    hl = np.log(b["high"] / b["low"]) ** 2 / (4 * np.log(2))
    f["parkinson_15"] = np.log(hl.rolling(15, min_periods=5).mean() + EPS)
    f["range_1"] = (b["high"] - b["low"]) / pip
    f["spread"] = b["spread_mean"]
    m, s = b["spread_mean"].rolling(1440, min_periods=60).mean(), b["spread_mean"].rolling(1440, min_periods=60).std()
    f["spread_z"] = (b["spread_mean"] - m) / s
    f["log_ticks"] = np.log1p(b["n_ticks"])
    f["tick_ratio"] = b["n_ticks"] / b["n_ticks"].rolling(60, min_periods=10).mean()
    f["imb_1"] = b["imbalance"]
    f["imb_5"] = b["imbalance"].rolling(5, min_periods=1).mean()
    f["vol_ratio_5_60"] = f["logrv_5"] - f["logrv_60"]  # short vs long vol: regime change
    return f


def calendar_features(index: pd.DatetimeIndex, calendar: pd.DataFrame | None,
                      currencies: tuple[str, ...] = ("USD", "EUR", "GBP")) -> pd.DataFrame:
    """Time-of-day, sessions, fixing, rollover and distance to macro releases."""
    f = pd.DataFrame(index=index)
    hour = index.hour + index.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow"] = index.dayofweek
    for name, (a, b) in SESSIONS.items():
        f[f"session_{name}"] = ((hour >= a) & (hour < b)).astype(int)
    f["fixing_window"] = ((hour >= 15 + 55 / 60) & (hour < 16 + 5 / 60)).astype(int)
    f["rollover_window"] = ((hour >= 21.75) & (hour < 22.25)).astype(int)
    if calendar is not None and len(calendar):
        ev = calendar[calendar["currency"].isin(currencies)].sort_values("ts")
        ev_t = ev["ts"].to_numpy(dtype="datetime64[ns]")
        t = index.to_numpy(dtype="datetime64[ns]")
        nxt = np.searchsorted(ev_t, t, side="left")  # next event at or after t
        prv = np.searchsorted(ev_t, t, side="right") - 1  # last event at or before t
        big = np.timedelta64(10**6, "m")
        to_next = np.where(nxt < len(ev_t), ev_t[np.minimum(nxt, len(ev_t) - 1)] - t, big)
        since = np.where(prv >= 0, t - ev_t[np.maximum(prv, 0)], big)
        f["min_to_event"] = np.minimum(to_next / np.timedelta64(1, "m"), 240)
        f["min_since_event"] = np.minimum(since / np.timedelta64(1, "m"), 240)
        imp = (ev["importance"] == "high").astype(int).to_numpy()
        f["next_event_high"] = np.where(nxt < len(ev_t), imp[np.minimum(nxt, len(ev_t) - 1)], 0) * (f["min_to_event"] < 60)
        f["last_event_high"] = np.where(prv >= 0, imp[np.maximum(prv, 0)], 0) * (f["min_since_event"] < 60)
    return f


def cross_features(bars: dict[str, pd.DataFrame], target: str, index: pd.DatetimeIndex,
                   pips: dict[str, float]) -> pd.DataFrame:
    """Returns / volatility of the other pairs + triangular residual."""
    f = pd.DataFrame(index=index)
    for p, b in bars.items():
        if p == target:
            continue
        b = b.reindex(index)
        lc = np.log(b["close"])
        for w in (1, 5):
            f[f"{p}_ret_{w}"] = (lc - lc.shift(w)) / pips[p] * b["close"]
        f[f"{p}_logrv_15"] = _log_rv(b["rv"], 15)
    # USD strength proxy: USD up when GBPUSD down and USDJPY up
    if {"GBPUSD", "USDJPY"} <= set(bars):
        g = np.log(bars["GBPUSD"]["close"].reindex(index))
        j = np.log(bars["USDJPY"]["close"].reindex(index))
        f["usd_index_ret_1"] = ((-g.diff()) + j.diff()) / 2 * 1e4
    if {"EURUSD", "GBPUSD", "EURGBP"} <= set(bars):
        e, g, eg = (np.log(bars[p]["close"].reindex(index)) for p in ("EURUSD", "GBPUSD", "EURGBP"))
        f["triangular_residual_pips"] = (e - g - eg) * 1e4
    return f


def make_targets(bars: pd.DataFrame, horizon: int, pip: float) -> pd.DataFrame:
    """Future realised volatility, future return and 3-class direction.

    The direction is "flat" when the move is smaller than the current spread:
    a move that does not pay the bid/ask cost is not tradable.
    """
    rv_fwd = bars["rv"][::-1].rolling(horizon, min_periods=horizon).sum()[::-1].shift(-1)
    complete = bars["close"][::-1].rolling(horizon, min_periods=horizon).count()[::-1].shift(-1) == horizon
    lc = np.log(bars["close"])
    ret = (lc.shift(-horizon) - lc) / pip * bars["close"]
    thr = bars["spread_mean"]
    t = pd.DataFrame(index=bars.index)
    t["y_logrv"] = np.where(complete, np.log(rv_fwd + EPS), np.nan)
    t["y_ret_pips"] = np.where(complete, ret, np.nan)
    t["y_dir"] = np.where(ret > thr, 1, np.where(ret < -thr, -1, 0)).astype(float)
    t.loc[~complete, "y_dir"] = np.nan
    return t


def build_dataset(bars: dict[str, pd.DataFrame], calendar: pd.DataFrame | None, target: str,
                  horizon: int, pips: dict[str, float]) -> pd.DataFrame:
    """One row per minute: features (``f_`` columns are not prefixed) + targets."""
    b = to_minute_grid(bars[target])
    feats = [
        microstructure_features(b, pips[target]),
        calendar_features(b.index, calendar),
        cross_features(bars, target, b.index, pips),
    ]
    data = pd.concat(feats + [make_targets(b, horizon, pips[target])], axis=1)
    data["spread_now"] = b["spread_mean"]
    data["minute_of_day"] = b.index.hour * 60 + b.index.minute
    # keep rows where the bar exists and the target is defined
    data = data[b["close"].notna() & data["y_logrv"].notna()]
    return data


TARGET_COLS = ["y_logrv", "y_ret_pips", "y_dir"]
META_COLS = ["spread_now", "minute_of_day"]


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c not in TARGET_COLS + META_COLS]
