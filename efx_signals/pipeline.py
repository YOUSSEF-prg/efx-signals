"""End-to-end experiment: data -> features -> walk-forward models -> evaluation."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data.bars import time_bars
from .data.cleaning import add_mid_spread, clean_ticks
from .data.simulate import PAIRS, simulate_ticks
from .evaluation import metrics as M
from .evaluation.backtest import backtest_direction
from .evaluation.cv import walk_forward_splits
from .features.build import build_dataset, feature_columns
from .flow.markouts import run_flow_analysis
from .models.baselines import EWMA, Garch11, IntradayHAR, Persistence, PriorClassifier, SmallLogit
from .models.ml import GBMClassifier, GBMRegressor, MLPDirection, MLPVol

PIPS = {p: s.pip for p, s in PAIRS.items()}


@dataclass
class ExperimentResults:
    quality: dict = field(default_factory=dict)
    vol_metrics: pd.DataFrame | None = None
    vol_by_session: pd.DataFrame | None = None
    vol_dm: pd.DataFrame | None = None
    dir_metrics: pd.DataFrame | None = None
    backtests: dict = field(default_factory=dict)
    shap_importance: pd.DataFrame | None = None
    predictions: pd.DataFrame | None = None
    flow: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)


def load_data(source: str = "simulate", n_weeks: int = 6, seed: int = 7, raw_dir: str = "data"):
    """Return (ticks per pair, calendar). ``source='parquet'`` reads files saved
    by ``efx_signals.data.dukascopy`` as ``data/<PAIR>_*.parquet``."""
    if source == "simulate":
        return simulate_ticks(n_weeks=n_weeks, seed=seed)
    ticks = {}
    for p in PAIRS:
        files = sorted(Path(raw_dir).glob(f"{p}_*.parquet"))
        if files:
            ticks[p] = pd.concat(pd.read_parquet(f) for f in files)
    cal_file = Path(raw_dir) / "calendar.csv"
    cal = pd.read_csv(cal_file, parse_dates=["ts"]) if cal_file.exists() else None
    return ticks, cal


def run_experiment(target: str = "EURUSD", horizon: int = 5, n_folds: int = 5, test_days: int = 3,
                   source: str = "simulate", n_weeks: int = 6, seed: int = 7,
                   run_mlp: bool = True, run_flow: bool = True, verbose: bool = True) -> ExperimentResults:
    res = ExperimentResults(config=dict(target=target, horizon=horizon, n_folds=n_folds,
                                        test_days=test_days, source=source, n_weeks=n_weeks, seed=seed))
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    t0 = time.time()

    # 1. data + cleaning + bars
    ticks, cal = load_data(source, n_weeks, seed)
    bars = {}
    for p, df in ticks.items():
        clean, rep = clean_ticks(df, PIPS[p])
        res.quality[p] = rep
        bars[p] = time_bars(add_mid_spread(clean, PIPS[p]))
    res.timings["data"] = time.time() - t0
    log(f"[data] {sum(len(t) for t in ticks.values()):,} ticks -> bars ({res.timings['data']:.0f}s)")

    # 2. features
    data = build_dataset(bars, cal, target, horizon, PIPS)
    feats = feature_columns(data)
    log(f"[features] {len(data):,} rows x {len(feats)} features")

    # 3. walk-forward
    splits = walk_forward_splits(data.index, n_folds, test_days, horizon)
    vol_models = lambda: [Persistence(horizon), EWMA(horizon), IntradayHAR(horizon), Garch11(horizon),
                          GBMRegressor(feats)] + ([MLPVol(feats)] if run_mlp else [])
    dir_models = lambda: [PriorClassifier(), SmallLogit(), GBMClassifier(feats)] + ([MLPDirection(feats)] if run_mlp else [])
    preds = []
    shap_frames = []
    for k, (tr, te) in enumerate(splits):
        train, test = data.iloc[tr], data.iloc[te]
        out = test[["y_logrv", "y_ret_pips", "y_dir", "spread_now", "minute_of_day"]].copy()
        out["fold"] = k
        for m in vol_models():
            m.fit(train, train["y_logrv"].to_numpy())
            out[f"vol_{m.name}"] = m.predict(test)
            if isinstance(m, GBMRegressor) and k == len(splits) - 1:
                shap_frames.append(m.shap_values(test).abs().mean().rename("vol"))
        tr_d = train.dropna(subset=["y_dir"])
        for m in dir_models():
            m.fit(tr_d, tr_d["y_dir"].astype(int).to_numpy())
            proba = m.predict_proba(test)
            cls = list(m.classes_)
            for c, name in [(-1, "down"), (0, "flat"), (1, "up")]:
                out[f"dir_{m.name}_{name}"] = proba[:, cls.index(c)] if c in cls else 0.0
        preds.append(out)
        log(f"[fold {k + 1}/{len(splits)}] train {len(train):,} / test {len(test):,}")
    pred = pd.concat(preds)
    res.predictions = pred
    res.timings["models"] = time.time() - t0 - res.timings["data"]

  
        # 4. volatility evaluation - every model on the same minutes
    # (on real data some baselines are undefined right after feed gaps)
    vnames = [c[4:] for c in pred.columns if c.startswith("vol_")]
    ev = pred[np.isfinite(pred[["y_logrv"] + [f"vol_{n}" for n in vnames]]).all(axis=1)]
    log(f"[eval] volatility metrics on {len(ev):,} of {len(pred):,} test minutes")
    rows = []
    for n in vnames:
        p = ev[f"vol_{n}"]
        rows.append({"model": n, "QLIKE": M.qlike(ev["y_logrv"], p), "MSE_log": M.mse(ev["y_logrv"], p),
                     "R2_oos_vs_HAR": M.r2_oos(ev["y_logrv"], p, ev["vol_HAR"]),
                     "corr": float(np.corrcoef(ev["y_logrv"], p)[0, 1])})
    res.vol_metrics = pd.DataFrame(rows).sort_values("QLIKE").reset_index(drop=True)
    base = M.qlike_series(ev["y_logrv"], ev["vol_HAR"])
    res.vol_dm = pd.DataFrame(
        [{"model": n, **M.diebold_mariano(M.qlike_series(ev["y_logrv"], ev[f"vol_{n}"]), base, horizon)}
         for n in vnames if n != "HAR"]
    )
    hour = ev["minute_of_day"] // 60
    session = np.select([hour < 7, hour < 12, hour < 16, hour < 21], ["Asia", "London", "London/NY overlap", "New York"], "Late/rollover")
    res.vol_by_session = (
        ev.assign(session=session).groupby("session")
        .apply(lambda g: pd.Series({n: M.qlike(g["y_logrv"], g[f"vol_{n}"]) for n in vnames}), include_groups=False)
    )

    # 5. direction evaluation + backtest
    dnames = sorted({c.split("_")[1] for c in pred.columns if c.startswith("dir_")})
    rows = []
    for n in dnames:
        proba = pred[[f"dir_{n}_down", f"dir_{n}_flat", f"dir_{n}_up"]].to_numpy()
        rows.append({"model": n, **M.classification_metrics(pred["y_dir"].astype(int), proba, [-1, 0, 1])})
        bt = backtest_direction(
            pred.assign(score=pred[f"dir_{n}_up"] - pred[f"dir_{n}_down"]), horizon=horizon)
        res.backtests[n] = bt
        rows[-1].update({k: v for k, v in bt.items() if k != "equity"})
        bt2 = backtest_direction(
            pred.assign(score=pred[f"dir_{n}_up"] - pred[f"dir_{n}_down"]), horizon=horizon, cost_multiplier=2.0)
        rows[-1]["sharpe_net_2x_cost"] = bt2["sharpe_net"]
    res.dir_metrics = pd.DataFrame(rows)

    if shap_frames:
        res.shap_importance = pd.concat(shap_frames, axis=1).sort_values("vol", ascending=False)

    # 6. client flow / markouts
    if run_flow:
        clean_eur, _ = clean_ticks(ticks[target], PIPS[target])
        res.flow = run_flow_analysis(add_mid_spread(clean_eur, PIPS[target]), pip=PIPS[target], seed=seed)
        log("[flow] markouts and toxicity model done")
    res.timings["total"] = time.time() - t0
    log(f"[done] {res.timings['total']:.0f}s")
    return res


def save_outputs(res: ExperimentResults, out_dir: str | Path = "outputs") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.predictions.to_parquet(out / "predictions.parquet")
    res.vol_metrics.to_csv(out / "vol_metrics.csv", index=False)
    res.vol_dm.to_csv(out / "vol_diebold_mariano.csv", index=False)
    res.vol_by_session.to_csv(out / "vol_qlike_by_session.csv")
    res.dir_metrics.to_csv(out / "direction_metrics.csv", index=False)
    if res.shap_importance is not None:
        res.shap_importance.to_csv(out / "shap_importance.csv")
    eq = pd.concat({k: v["equity"] for k, v in res.backtests.items()}, axis=1)
    eq.columns = [f"{a}_{b}" for a, b in eq.columns]
    eq.to_parquet(out / "equity.parquet")
    if res.flow:
        res.flow["trades"].to_parquet(out / "client_trades.parquet")
        res.flow["markout_curves"].to_csv(out / "markout_curves.csv")
        res.flow["tiering"].to_csv(out / "client_tiering.csv", index=False)
        with open(out / "flow_summary.json", "w") as f:
            json.dump(res.flow["summary"], f, indent=2, default=float)
    with open(out / "data_quality.json", "w") as f:
        json.dump(res.quality, f, indent=2, default=str)
    with open(out / "config.json", "w") as f:
        json.dump(res.config, f, indent=2)
    return out
