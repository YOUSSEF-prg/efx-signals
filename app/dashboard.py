"""Decision-support dashboard for eFX traders.

Run the pipeline first (``python -m efx_signals``), then:
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="eFX Signals", layout="wide")
st.title("eFX Signals - decision support")

# every folder produced by `python -m efx_signals --out <folder>`
folders = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p / "predictions.parquet").exists())
if not folders:
    st.warning("No outputs found. Run `python -m efx_signals` first.")
    st.stop()
OUT = ROOT / st.sidebar.selectbox("Results folder", folders)
cfg_file = OUT / "config.json"
if cfg_file.exists():
    cfg = json.loads(cfg_file.read_text())
    st.sidebar.caption(f"Data: {cfg.get('source')} · {cfg.get('target')} · {cfg.get('horizon')}-min horizon")


@st.cache_data
def load(out: Path):
    pred = pd.read_parquet(out / "predictions.parquet")
    vol = pd.read_csv(out / "vol_metrics.csv")
    dirm = pd.read_csv(out / "direction_metrics.csv")
    shap = pd.read_csv(out / "shap_importance.csv", index_col=0) if (out / "shap_importance.csv").exists() else None
    eq = pd.read_parquet(out / "equity.parquet")
    mo = pd.read_csv(out / "markout_curves.csv", index_col=0) if (out / "markout_curves.csv").exists() else None
    tiers = pd.read_csv(out / "client_tiering.csv") if (out / "client_tiering.csv").exists() else None
    flow = json.loads((out / "flow_summary.json").read_text()) if (out / "flow_summary.json").exists() else {}
    return pred, vol, dirm, shap, eq, mo, tiers, flow


pred, vol, dirm, shap, eq, mo, tiers, flow = load(OUT)
tab_vol, tab_dir, tab_flow = st.tabs(["Volatility", "Direction signal", "Client flow"])

with tab_vol:
    days = sorted(pred.index.normalize().unique())
    day = st.select_slider("Test day", options=days, value=days[-2], format_func=lambda d: f"{d:%a %d %b}")
    d = pred[pred.index.normalize() == day]
    models = [c[4:] for c in pred.columns if c.startswith("vol_")]
    chosen = st.multiselect("Models", models, default=["HAR", "LightGBM"])
    chart = pd.DataFrame({"Realised": np.sqrt(np.exp(d["y_logrv"])) * 1e4}, index=d.index)
    for m in chosen:
        chart[m] = np.sqrt(np.exp(d[f"vol_{m}"])) * 1e4
    st.subheader("Next 5-minute volatility (bp): forecast vs realised")
    st.line_chart(chart)
    last = d.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("LightGBM forecast (bp, last minute)", f"{np.sqrt(np.exp(last['vol_LightGBM'])) * 1e4:.2f}")
    c2.metric("HAR forecast (bp)", f"{np.sqrt(np.exp(last['vol_HAR'])) * 1e4:.2f}")
    c3.metric("Spread now (pips)", f"{last['spread_now']:.2f}")
    st.subheader("Model comparison (out-of-sample)")
    st.dataframe(vol.round(4), hide_index=True)
    if shap is not None:
        st.subheader("Top drivers of the forecast (mean |SHAP|)")
        st.bar_chart(shap["vol"].head(12))

with tab_dir:
    st.subheader("Out-of-sample direction metrics and backtest")
    st.dataframe(dirm.round(4), hide_index=True)
    st.caption("Net = after paying the bid/ask spread on every round trip. 2x cost = adds slippage.")
    st.line_chart(eq[[c for c in eq.columns if c.endswith("net_pips")]])

with tab_flow:
    if mo is not None:
        st.subheader("Markout curves by client type (dealer view, pips)")
        mo.columns = [f"{c}s" for c in mo.columns]
        st.line_chart(mo.T)
        c1, c2 = st.columns(2)
        c1.metric("Toxicity model AUC (trade level)", f"{flow.get('auc_toxicity_gbm', float('nan')):.3f}")
        c2.metric("Share of tier C clients that are informed", f"{flow.get('share_clients_tier_C_that_are_informed', 0):.0%}")
        st.subheader("Client tiering (test period)")
        st.dataframe(tiers.round(3), hide_index=True)
    else:
        st.info("Flow analysis was not run.")
