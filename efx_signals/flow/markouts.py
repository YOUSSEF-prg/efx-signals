"""Client flow analysis: markouts, toxicity prediction and client tiering.

On an eFX desk, the bank streams prices to clients and earns the spread...
unless the client is better informed than the price. **Markouts** measure this:
after a client trade, how does the mid price move against (or in favour of)
the dealer over the next seconds/minutes?

    dealer markout(h) = dealer_side x (mid(t + h) - fill_price)      [pips]

with dealer_side = -1 when the client buys (the dealer sold). At h = 0 the
markout equals the half-spread earned; a curve that drifts below zero means
"toxic" flow (adverse selection): the dealer is systematically picked off.

Real client flow is confidential, so this module simulates four client
archetypes on top of real or simulated market data:

* ``corporate`` - hedging needs, direction unrelated to short-term moves;
* ``momentum``  - trades in the direction of the last minute;
* ``informed``  - fast traders with short-term alpha (trade with the next 30 s move);
* ``fixing``    - orders executed just before the 4pm WM/R fixing.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HORIZONS_S = [0, 1, 5, 10, 30, 60, 120, 300]
ARCHETYPES = {  # n_clients, trades per client per day, mean size (EUR m), skill
    "corporate": (25, 30, 2.0, 0.50),
    "momentum": (8, 40, 3.0, 0.80),
    "informed": (5, 120, 1.0, 0.68),
    "fixing": (2, 3, 10.0, 0.50),
}


def second_grid(ticks: pd.DataFrame) -> pd.DataFrame:
    """Last mid / spread on a 1-second grid (forward-filled), market hours only."""
    g = ticks.set_index("ts")[["mid", "spread_pips"]].resample("1s").last()
    g = g.ffill()
    dow, h = g.index.dayofweek, g.index.hour
    closed = ((dow == 4) & (h >= 22)) | (dow == 5) | ((dow == 6) & (h < 22))
    return g[~closed].dropna()


def simulate_client_trades(grid: pd.DataFrame, pip: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mid = grid["mid"].to_numpy()
    n = len(grid)
    days = grid.index.normalize().nunique()
    hour = grid.index.hour.to_numpy()
    active = (hour >= 7) & (hour < 20)  # clients mostly trade in European/US hours
    act_idx = np.flatnonzero(active[: n - 400])
    rows = []
    cid = 0
    for kind, (n_cl, per_day, size_mu, skill) in ARCHETYPES.items():
        for _ in range(n_cl):
            cid += 1
            k = rng.poisson(per_day * days * rng.uniform(0.5, 1.5))
            if kind == "fixing":
                fix = np.flatnonzero((grid.index.hour == 15) & (grid.index.minute >= 58))
                at = np.sort(rng.choice(fix[fix < n - 400], size=k))
            else:
                at = np.sort(rng.choice(act_idx, size=k))
            at = at[at > 300]
            if kind == "momentum":
                side = np.sign(mid[at] - mid[at - 60])
                side = np.where(rng.uniform(size=at.size) < skill, side, -side)
            elif kind == "informed":
                side = np.sign(mid[at + 30] - mid[at])
                side = np.where(rng.uniform(size=at.size) < skill, side, -side)
            else:
                side = rng.choice([-1, 1], size=at.size)
            side = np.where(side == 0, rng.choice([-1, 1], size=at.size), side)
            size = rng.lognormal(np.log(size_mu), 0.6, at.size)
            rows.append(pd.DataFrame({"pos": at, "client_id": f"C{cid:02d}", "client_type": kind,
                                      "client_side": side.astype(int), "size_eur_m": size}))
    tr = pd.concat(rows).sort_values("pos").reset_index(drop=True)
    half = grid["spread_pips"].to_numpy()[tr["pos"]] / 2 * pip
    tr["ts"] = grid.index[tr["pos"]]
    tr["mid"] = mid[tr["pos"]]
    tr["fill"] = tr["mid"] + tr["client_side"] * half  # client buys at ask, sells at bid
    tr["spread_pips"] = grid["spread_pips"].to_numpy()[tr["pos"]]
    return tr


def add_markouts(trades: pd.DataFrame, grid: pd.DataFrame, pip: float) -> pd.DataFrame:
    mid = grid["mid"].to_numpy()
    tr = trades.copy()
    dealer_side = -tr["client_side"].to_numpy()
    for h in HORIZONS_S:
        pos = np.minimum(tr["pos"].to_numpy() + h, len(mid) - 1)
        tr[f"mo_{h}s"] = dealer_side * (mid[pos] - tr["fill"].to_numpy()) / pip
    tr["pnl_60s_usd"] = tr["mo_60s"] * pip * tr["size_eur_m"] * 1e6
    return tr


def markout_curves(trades: pd.DataFrame, by: str = "client_type") -> pd.DataFrame:
    """Size-weighted average markout (pips) per group and horizon."""
    cols = [f"mo_{h}s" for h in HORIZONS_S]
    w = trades["size_eur_m"]
    out = trades[cols].mul(w, axis=0).groupby(trades[by]).sum().div(w.groupby(trades[by]).sum(), axis=0)
    out.columns = HORIZONS_S
    return out


def toxicity_features(trades: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Features known at trade time (no look-ahead)."""
    mid = grid["mid"].to_numpy()
    pos = trades["pos"].to_numpy()
    f = pd.DataFrame(index=trades.index)
    f["log_size"] = np.log(trades["size_eur_m"])
    f["spread"] = trades["spread_pips"]
    hr = trades["ts"].dt.hour + trades["ts"].dt.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    d1 = np.diff(mid, prepend=mid[0])
    csum, csum2 = np.cumsum(d1), np.cumsum(d1**2)
    f["vol_5m"] = np.sqrt((csum2[pos] - csum2[pos - 300]) / 300) / 1e-4
    f["momentum_alignment"] = trades["client_side"] * np.sign(mid[pos] - mid[pos - 60])
    f["ret_60s_pips"] = trades["client_side"] * (mid[pos] - mid[pos - 60]) / 1e-4
    # client history: only trades whose 60s markout is already known (ts <= t - 60s)
    hist_mean, hist_n, since_last = np.full(len(trades), np.nan), np.zeros(len(trades)), np.full(len(trades), np.nan)
    for _, g in trades.groupby("client_id"):
        t = g["pos"].to_numpy()
        mo = g["mo_60s"].to_numpy()
        cs = np.r_[0, np.cumsum(mo)]
        known = np.searchsorted(t, t - 60, side="right")  # number of past trades with known markout
        idx = g.index.to_numpy()
        hist_n[idx] = known
        with np.errstate(invalid="ignore", divide="ignore"):
            hist_mean[idx] = np.where(known > 0, cs[known] / known, np.nan)
        since_last[idx] = np.r_[np.nan, np.diff(t)]
    f["client_hist_markout"] = hist_mean
    f["client_hist_n"] = hist_n
    f["log_sec_since_last"] = np.log1p(since_last)
    return f


def run_flow_analysis(ticks: pd.DataFrame, pip: float, seed: int = 0, train_share: float = 0.6) -> dict:
    grid = second_grid(ticks)
    tr = add_markouts(simulate_client_trades(grid, pip, seed), grid, pip)
    X = toxicity_features(tr, grid)
    y = (tr["mo_60s"] < 0).astype(int)  # dealer loses money 60 s after the trade
    split = tr["ts"].quantile(train_share)
    is_tr, is_te = tr["ts"] < split, tr["ts"] >= split + pd.Timedelta("60s")

    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, verbose=-1)
    gbm.fit(X[is_tr], y[is_tr])
    p = gbm.predict_proba(X[is_te])[:, 1]
    base = LogisticRegression(max_iter=500).fit(X.loc[is_tr, ["client_hist_markout"]].fillna(0), y[is_tr])
    p_base = base.predict_proba(X.loc[is_te, ["client_hist_markout"]].fillna(0))[:, 1]
    tr.loc[is_te, "p_toxic"] = p

    # tiering on the test period
    te = tr[is_te]
    by_client = te.groupby(["client_id", "client_type"]).agg(
        n_trades=("p_toxic", "size"), volume_eur_m=("size_eur_m", "sum"),
        p_toxic=("p_toxic", "mean"), markout_60s=("mo_60s", "mean"), pnl_60s_usd=("pnl_60s_usd", "sum"),
    ).reset_index()
    q = by_client["p_toxic"].quantile([0.5, 0.85]).to_numpy()
    by_client["tier"] = np.select([by_client["p_toxic"] <= q[0], by_client["p_toxic"] <= q[1]], ["A", "B"], "C")
    by_client["suggested_action"] = by_client["tier"].map(
        {"A": "Tightest spread, internalise", "B": "Standard spread", "C": "Widen spread / hedge immediately / review last look"})
    tier_pnl = by_client.groupby("tier")[["n_trades", "volume_eur_m", "pnl_60s_usd"]].sum()
    imp = pd.Series(gbm.feature_importances_, index=X.columns).sort_values(ascending=False)

    summary = {
        "n_trades": int(len(tr)),
        "n_clients": int(tr["client_id"].nunique()),
        "auc_toxicity_gbm": float(roc_auc_score(y[is_te], p)),
        "auc_toxicity_client_history_only": float(roc_auc_score(y[is_te], p_base)),
        "pnl_60s_usd_by_type": tr.groupby("client_type")["pnl_60s_usd"].sum().round(0).to_dict(),
        "pnl_60s_usd_by_tier_test": tier_pnl["pnl_60s_usd"].round(0).to_dict(),
        "share_clients_tier_C_that_are_informed": float(
            (by_client.loc[by_client["tier"] == "C", "client_type"] == "informed").mean()),
        "feature_importance": imp.to_dict(),
    }
    return {"trades": tr, "markout_curves": markout_curves(tr), "tiering": by_client.sort_values("p_toxic", ascending=False),
            "summary": summary}
