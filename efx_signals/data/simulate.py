"""Synthetic FX tick generator.

Real tick data can be downloaded for free from Dukascopy (see ``dukascopy.py``).
The simulator reproduces the stylised facts a quant on an eFX desk deals with,
so that the whole pipeline can run and be tested offline:

* **volatility clustering**: log-volatility is the sum of three Ornstein-Uhlenbeck
  components (half-lives of ~3 days, ~2 hours and ~5 minutes), the same idea as
  the HAR model (traders acting at different horizons);
* **intraday seasonality**: quiet Asian session, London open, London/New York
  overlap, the WM/Reuters 4pm fixing, the 22:00 UTC rollover;
* **macro announcements**: price jump + volatility burst decaying over minutes;
* **cross-currency structure**: pairs are built from currency factors
  (EURUSD = EUR - USD, ...), so EURGBP is consistent with EURUSD / GBPUSD;
* **lead-lag**: EURUSD absorbs 12% of USD shocks with a 60-second delay, so
  GBPUSD / USDJPY moves carry information about the next EURUSD move;
* **order-flow predictability**: a latent order-flow process slightly drives
  future returns and is observed (noisily) through bid/ask volume imbalance;
* **dirty data**: price spikes, crossed quotes, duplicates and a feed gap are
  injected so that the cleaning step has something to clean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter


@dataclass(frozen=True)
class PairSpec:
    point: float  # price increment (Dukascopy point)
    pip: float
    start: float
    spread_pips: float
    tick_rate: float  # average ticks per second in normal conditions


PAIRS: dict[str, PairSpec] = {
    "EURUSD": PairSpec(1e-5, 1e-4, 1.0850, 0.15, 0.45),
    "GBPUSD": PairSpec(1e-5, 1e-4, 1.2700, 0.30, 0.40),
    "EURGBP": PairSpec(1e-5, 1e-4, 1.0850 / 1.2700, 0.40, 0.25),
    "USDJPY": PairSpec(1e-3, 1e-2, 150.00, 0.25, 0.45),
}

# Per-second volatility of each currency factor (log terms) in normal conditions.
FACTOR_VOL = {"USD": 1.0e-5, "EUR": 0.9e-5, "GBP": 1.0e-5, "JPY": 1.1e-5}


def build_calendar(start: pd.Timestamp, n_weeks: int) -> pd.DataFrame:
    """Stylised economic calendar (UTC times)."""
    rows = []
    for w in range(n_weeks):
        monday = start + pd.Timedelta(weeks=w)
        rows += [
            (monday + pd.Timedelta(days=1, hours=15), "USD", "ISM Manufacturing", "medium"),
            (monday + pd.Timedelta(days=2, hours=9), "EUR", "PMI Composite", "medium"),
            (monday + pd.Timedelta(days=3, hours=13, minutes=30), "USD", "Jobless Claims", "medium"),
        ]
        if w % 4 == 0:
            rows.append((monday + pd.Timedelta(days=4, hours=13, minutes=30), "USD", "Non-Farm Payrolls", "high"))
        if w % 4 == 1:
            rows.append((monday + pd.Timedelta(days=2, hours=13, minutes=30), "USD", "CPI", "high"))
        if w % 4 == 2:
            rows.append((monday + pd.Timedelta(days=3, hours=13, minutes=15), "EUR", "ECB Rate Decision", "high"))
        if w % 4 == 3:
            rows.append((monday + pd.Timedelta(days=3, hours=12), "GBP", "BoE Rate Decision", "high"))
    cal = pd.DataFrame(rows, columns=["ts", "currency", "event", "importance"])
    return cal.sort_values("ts").reset_index(drop=True)


def _ou(rng, n: int, half_life_s: float, sd: float) -> np.ndarray:
    a = 0.5 ** (1.0 / half_life_s)
    eps = rng.standard_normal(n) * sd * np.sqrt(1 - a**2)
    return lfilter([1.0], [1.0, -a], eps)


def _seasonality(hour: np.ndarray) -> np.ndarray:
    """Intraday volatility multiplier as a function of UTC hour (float)."""
    knots_h = np.array([0, 2, 6, 7, 8, 11, 12.5, 14, 16, 17, 20, 21.5, 22.2, 24])
    knots_v = np.array([0.55, 0.65, 0.70, 1.20, 1.25, 1.00, 1.25, 1.45, 1.20, 0.90, 0.70, 0.45, 0.45, 0.55])
    m = np.interp(hour, knots_h, knots_v)
    # 4pm London fixing (winter: 16:00 UTC): short burst of activity
    m *= 1 + 0.8 * np.exp(-0.5 * ((hour - 16.0) * 60 / 3) ** 2)
    return m


def _market_open(ts: pd.DatetimeIndex) -> np.ndarray:
    """FX is closed from Friday 22:00 to Sunday 22:00 UTC."""
    dow = ts.dayofweek.to_numpy()
    h = ts.hour.to_numpy()
    closed = ((dow == 4) & (h >= 22)) | (dow == 5) | ((dow == 6) & (h < 22))
    return ~closed


def simulate_ticks(
    n_weeks: int = 6,
    start: str = "2026-01-05",
    seed: int = 7,
    inject_errors: bool = True,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Simulate tick data for EURUSD, GBPUSD, EURGBP, USDJPY.

    Returns ``(ticks, calendar)`` where ``ticks[pair]`` has the Dukascopy
    columns ``ts, ask, bid, ask_volume, bid_volume``.
    """
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)  # a Monday
    n = n_weeks * 7 * 86_400
    ts = t0 + pd.to_timedelta(np.arange(n), unit="s")
    is_open = _market_open(ts)
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60 + ts.second.to_numpy() / 3600

    # --- volatility multiplier (common to all currencies)
    log_v = _ou(rng, n, 3 * 86_400, 0.30) + _ou(rng, n, 2 * 3_600, 0.30) + _ou(rng, n, 300, 0.25)
    vol_mult = np.exp(log_v) * _seasonality(hour)

    # --- macro events: vol burst + jump in the currency factor
    cal = build_calendar(t0, n_weeks)
    jumps = {c: np.zeros(n) for c in FACTOR_VOL}
    burst = np.ones(n)
    for _, ev in cal.iterrows():
        i = int((ev["ts"] - t0).total_seconds())
        if not (0 <= i < n):
            continue
        amp, jump_sd = (6.0, 10e-4) if ev["importance"] == "high" else (2.0, 3e-4)
        k = np.arange(i, min(n, i + 3_600))
        burst[k] += amp * np.exp(-(k - i) / 180.0)
        pre = np.arange(max(0, i - 600), i)
        burst[pre] *= 0.7  # calm before the release
        jumps[ev["currency"]][i] += rng.normal(0, jump_sd)
    vol_mult = vol_mult * burst

    # --- currency factor returns
    f = {c: rng.standard_normal(n) * s * vol_mult + jumps[c] for c, s in FACTOR_VOL.items()}

    # --- latent order flow per pair (OU, half-life 2 min), slight return drift
    order_flow = {p: _ou(rng, n, 120, 1.0) for p in PAIRS}
    kappa = 0.012
    usd_lag = np.r_[np.zeros(60), f["USD"][:-60]]
    rets = {
        "EURUSD": f["EUR"] - (0.88 * f["USD"] + 0.12 * usd_lag),
        "GBPUSD": f["GBP"] - f["USD"],
        "USDJPY": f["USD"] - f["JPY"],
    }
    for p in ["EURUSD", "GBPUSD", "USDJPY"]:
        sigma = np.sqrt(sum(FACTOR_VOL[c] ** 2 for c in (p[:3], p[3:]))) * vol_mult
        rets[p] = rets[p] + kappa * sigma * np.r_[0, order_flow[p][:-1]]
    rets["EURGBP"] = rets["EURUSD"] - rets["GBPUSD"]  # triangular consistency
    # EURGBP's own flow cannot add drift without breaking the triangle -> imbalance only

    # weekend: no move while closed, gap at Sunday reopen
    reopen = np.flatnonzero(is_open[1:] & ~is_open[:-1]) + 1
    for p in rets:
        rets[p] = np.where(is_open, rets[p], 0.0)
    for i in reopen:
        g = {c: rng.normal(0, 4e-4) for c in FACTOR_VOL}
        rets["EURUSD"][i] += g["EUR"] - g["USD"]
        rets["GBPUSD"][i] += g["GBP"] - g["USD"]
        rets["USDJPY"][i] += g["USD"] - g["JPY"]
        rets["EURGBP"][i] += g["EUR"] - g["GBP"]

    log_mid = {p: np.log(PAIRS[p].start) + np.cumsum(rets[p]) for p in PAIRS}

    # --- quotes
    rollover = (hour >= 21.9) & (hour < 22.2)
    after_event = burst > 2.0
    ticks: dict[str, pd.DataFrame] = {}
    for p, spec in PAIRS.items():
        rate = np.clip(spec.tick_rate * vol_mult**0.7, 0, 0.95)
        has_tick = is_open & (rng.uniform(size=n) < rate)
        idx = np.flatnonzero(has_tick)
        mid = np.exp(log_mid[p][idx])
        spread = spec.spread_pips * spec.pip * np.sqrt(vol_mult[idx])
        spread = spread * np.where(rollover[idx], 5.0, 1.0) * np.where(after_event[idx], 2.5, 1.0)
        spread = spread * rng.lognormal(0, 0.15, idx.size)
        bid = np.round((mid - spread / 2) / spec.point) * spec.point
        ask = np.round((mid + spread / 2) / spec.point) * spec.point
        ask = np.maximum(ask, bid + spec.point)
        imb = np.tanh(0.8 * order_flow[p][idx] + rng.normal(0, 0.8, idx.size))
        base = rng.lognormal(0.3, 0.6, idx.size)
        df = pd.DataFrame(
            {
                "ts": ts[idx] + pd.to_timedelta(rng.integers(0, 1000, idx.size), unit="ms"),
                "ask": ask,
                "bid": bid,
                "ask_volume": np.round(base * (1 - 0.6 * imb), 2) + 0.01,
                "bid_volume": np.round(base * (1 + 0.6 * imb), 2) + 0.01,
            }
        )
        if inject_errors:
            df = _inject_errors(df, rng, spec, gap=(p == "EURUSD"))
        ticks[p] = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    return ticks, cal


def _inject_errors(df: pd.DataFrame, rng, spec: PairSpec, gap: bool) -> pd.DataFrame:
    n = len(df)
    df = df.copy()
    # price spikes: one bad tick 30-80 pips away
    k = rng.choice(n, size=max(1, n // 150_000), replace=False)
    shift = rng.choice([-1, 1], k.size) * rng.uniform(30, 80, k.size) * spec.pip
    df.loc[k, ["bid", "ask"]] = df.loc[k, ["bid", "ask"]].to_numpy() + shift[:, None]
    # crossed quotes
    k = rng.choice(n, size=max(1, n // 100_000), replace=False)
    df.loc[k, ["bid", "ask"]] = df.loc[k, ["ask", "bid"]].to_numpy()
    # duplicated records
    dup = df.iloc[rng.choice(n, size=n // 1000, replace=False)]
    df = pd.concat([df, dup])
    # feed gap of 25 minutes on a Wednesday afternoon
    if gap:
        d = df["ts"]
        start = d.iloc[0].normalize() + pd.Timedelta(days=9, hours=14)
        df = df[~((d >= start) & (d < start + pd.Timedelta(minutes=25)))]
    return df
