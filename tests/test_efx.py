"""Unit tests: data, features (no look-ahead), models, CV, metrics, backtest, flow."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from efx_signals.data.bars import time_bars
from efx_signals.data.cleaning import add_mid_spread, clean_ticks
from efx_signals.data.dukascopy import decode_bi5, encode_bi5
from efx_signals.data.simulate import PAIRS, simulate_ticks
from efx_signals.evaluation import metrics as M
from efx_signals.evaluation.backtest import backtest_direction
from efx_signals.evaluation.cv import PurgedKFold, walk_forward_splits
from efx_signals.features.build import build_dataset, feature_columns, make_targets
from efx_signals.flow.markouts import add_markouts, second_grid, simulate_client_trades
from efx_signals.models.baselines import Garch11, IntradayHAR

PIPS = {p: s.pip for p, s in PAIRS.items()}


@pytest.fixture(scope="module")
def sim():
    ticks, cal = simulate_ticks(n_weeks=2, seed=3)
    bars = {p: time_bars(add_mid_spread(clean_ticks(t, PIPS[p])[0], PIPS[p])) for p, t in ticks.items()}
    return ticks, cal, bars


# ------------------------------------------------------------------ data
def test_bi5_roundtrip():
    h = datetime(2025, 1, 6, 13)
    df = pd.DataFrame({"ts": pd.to_datetime(["2025-01-06 13:00:00.120", "2025-01-06 13:59:59.999"]),
                       "ask": [1.03512, 1.03520], "bid": [1.03510, 1.03517],
                       "ask_volume": [1.5, 0.75], "bid_volume": [2.25, 1.0]})
    out = decode_bi5(encode_bi5(df, h, 1e-5), h, 1e-5)
    assert (out["ts"] == df["ts"]).all()
    assert np.allclose(out[["ask", "bid", "ask_volume", "bid_volume"]], df[["ask", "bid", "ask_volume", "bid_volume"]])


def test_cleaning_removes_injected_errors(sim):
    ticks, _, _ = sim
    clean, rep = clean_ticks(ticks["EURUSD"], 1e-4)
    assert rep["duplicates"] > 0 and rep["crossed_or_invalid"] > 0 and rep["price_spikes"] > 0
    assert (clean["ask"] > clean["bid"]).all()
    assert clean["ts"].is_monotonic_increasing


def test_triangular_consistency(sim):
    _, _, bars = sim
    e, g, eg = (np.log(bars[p]["close"]) for p in ("EURUSD", "GBPUSD", "EURGBP"))
    resid = (e - g - eg).dropna() * 1e4
    assert resid.abs().median() < 1.0  # pips: only quote timing / rounding noise


def test_bars_ohlc_consistent(sim):
    b = sim[2]["EURUSD"]
    assert (b["high"] >= b[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (b["low"] <= b[["open", "close"]].min(axis=1) + 1e-12).all()


# ------------------------------------------------------------------ features
def test_targets_are_future_only():
    idx = pd.date_range("2026-01-05", periods=10, freq="1min")
    b = pd.DataFrame({"close": np.arange(1, 11, dtype=float), "rv": np.arange(10, dtype=float),
                      "spread_mean": 0.1}, index=idx)
    t = make_targets(b, horizon=2, pip=1.0)
    # row 0: RV of bars 1 and 2 = 1 + 2 = 3
    assert np.isclose(np.exp(t["y_logrv"].iloc[0]), 3.0)
    assert t["y_logrv"].iloc[-2:].isna().all()


def test_features_do_not_use_future(sim):
    _, cal, bars = sim
    full = build_dataset(bars, cal, "EURUSD", 5, PIPS)
    cut = full.index[len(full) // 2]
    trunc = {p: b[b.index <= cut] for p, b in bars.items()}
    part = build_dataset(trunc, cal, "EURUSD", 5, PIPS)
    cols = [c for c in feature_columns(full) if not c.startswith("spread_z")]
    common = part.index[part.index <= cut - pd.Timedelta("10min")]
    pd.testing.assert_frame_equal(full.loc[common, cols], part.loc[common, cols], check_freq=False)


# ------------------------------------------------------------------ CV
def test_walk_forward_no_overlap_and_purged():
    idx = pd.date_range("2026-01-05", "2026-01-31", freq="1min")
    idx = idx[idx.dayofweek < 5]
    for tr, te in walk_forward_splits(idx, n_folds=3, test_days=2, horizon_minutes=5):
        assert idx[tr].max() <= idx[te].min() - pd.Timedelta("5min")


def test_purged_kfold_embargo():
    idx = pd.date_range("2026-01-05", periods=5000, freq="1min")
    for tr, te in PurgedKFold(5, 5, 60).split(idx):
        t0, t1 = idx[te[0]], idx[te[-1]]
        near = (idx[tr] > t0 - pd.Timedelta("5min")) & (idx[tr] < t1 + pd.Timedelta("65min"))
        assert not near.any()


# ------------------------------------------------------------------ models / metrics
def test_har_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 20_000
    d = pd.DataFrame({"logrv_5": rng.normal(-17, 1, n), "logrv_60": rng.normal(-15, 1, n),
                      "logrv_1440": rng.normal(-12, 1, n), "minute_of_day": rng.integers(0, 1440, n),
                      "logrv_1": rng.normal(-19, 0.1, n)})
    y = 0.5 * d["logrv_5"] + 0.3 * d["logrv_60"] + 0.1 * d["logrv_1440"] + rng.normal(0, 0.1, n)
    m = IntradayHAR(5).fit(d, y.to_numpy())
    assert np.allclose(m.coef_[1:4], [0.5, 0.3, 0.1], atol=0.02)


def test_garch_recovers_persistence():
    rng = np.random.default_rng(1)
    n, w, a, b = 30_000, 0.05, 0.08, 0.9
    z, s2 = np.empty(n), 1.0
    for t in range(n):
        z[t] = rng.standard_normal() * np.sqrt(s2)
        s2 = w + a * z[t] ** 2 + b * s2
    d = pd.DataFrame({"ret_1": z, "minute_of_day": np.arange(n) % 1440})
    m = Garch11(5).fit(d, np.log(z**2 + 1e-6))
    assert abs(m.params_[1] + m.params_[2] - (a + b)) < 0.03


def test_qlike_zero_for_perfect_forecast():
    y = np.array([-17.0, -16.5, -18.0])
    assert M.qlike(y, y) == pytest.approx(0)
    assert M.qlike(y, y + 0.5) > 0


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(2)
    la, lb = rng.normal(1.0, 0.5, 5000), rng.normal(1.1, 0.5, 5000)
    out = M.diebold_mariano(la, lb)
    assert out["dm_stat"] < -2


def test_backtest_costs():
    idx = pd.date_range("2026-01-05", periods=100, freq="1min")
    p = pd.DataFrame({"score": 1.0, "y_ret_pips": 1.0, "spread_now": 0.2}, index=idx)
    bt = backtest_direction(p, horizon=5)
    assert bt["n_trades"] == 20
    assert bt["total_gross_pips"] == pytest.approx(20)
    assert bt["total_net_pips"] == pytest.approx(16)


# ------------------------------------------------------------------ flow
def test_markout_at_zero_is_half_spread(sim):
    ticks, _, _ = sim
    grid = second_grid(add_mid_spread(clean_ticks(ticks["EURUSD"], 1e-4)[0], 1e-4))
    tr = add_markouts(simulate_client_trades(grid, 1e-4, seed=1), grid, 1e-4)
    assert np.allclose(tr["mo_0s"], tr["spread_pips"] / 2)
    by = tr.groupby("client_type")["mo_60s"].mean()
    assert by["informed"] < 0 < by["corporate"]
