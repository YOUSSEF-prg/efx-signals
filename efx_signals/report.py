"""Self-contained HTML report written for the eFX desk (traders first, quants second)."""
from __future__ import annotations

import base64
import io
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from jinja2 import Template  # noqa: E402

from .pipeline import ExperimentResults  # noqa: E402

C = {"LightGBM": "#2563eb", "HAR": "#ea580c", "MLP": "#059669", "Logit": "#ea580c", "GARCH": "#9333ea",
     "EWMA": "#9ca3af", "Persistence": "#6b7280", "Prior": "#9ca3af"}
TYPE_C = {"corporate": "#2563eb", "momentum": "#059669", "informed": "#dc2626", "fixing": "#9ca3af"}


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def figures(res: ExperimentResults) -> dict[str, str]:
    figs = {}
    p = res.predictions
    # 1. vol forecast vs realised on one test day
    day = p.index.normalize().unique()[-2]
    d = p[p.index.normalize() == day]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(d.index, np.sqrt(np.exp(d["y_logrv"])) * 1e4, color="#d1d5db", lw=1, label="Realised (next 5 min)")
    for m in ["HAR", "LightGBM"]:
        ax.plot(d.index, np.sqrt(np.exp(d[f"vol_{m}"])) * 1e4, color=C[m], lw=1.2, label=f"{m} forecast")
    ax.set_ylabel("5-min volatility (bp)")
    ax.legend(frameon=False, ncol=3)
    _style(ax, f"Volatility forecast vs realised - {day:%a %d %b %Y}")
    figs["vol_day"] = _b64(fig)

    # 2. QLIKE by session
    s = res.vol_by_session[["HAR", "LightGBM", "MLP"] if "MLP" in res.vol_by_session else ["HAR", "LightGBM"]]
    fig, ax = plt.subplots(figsize=(11, 3.5))
    x = np.arange(len(s))
    w = 0.8 / s.shape[1]
    for i, c in enumerate(s.columns):
        ax.bar(x + i * w - 0.4 + w / 2, s[c], w, color=C[c], label=c)
    ax.set_xticks(x, s.index)
    ax.set_ylabel("QLIKE (lower is better)")
    ax.legend(frameon=False)
    _style(ax, "Forecast loss by trading session")
    figs["vol_session"] = _b64(fig)

    # 3. SHAP importance
    if res.shap_importance is not None:
        imp = res.shap_importance["vol"].head(12)[::-1]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(imp.index, imp.values, color=C["LightGBM"])
        ax.set_xlabel("mean |SHAP| (log-variance units)")
        _style(ax, "What drives the volatility forecast (LightGBM, last fold)")
        figs["shap"] = _b64(fig)

    # 4. equity curves
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for m in ["Logit", "LightGBM", "MLP"]:
        if m in res.backtests:
            eq = res.backtests[m]["equity"]
            ax.plot(eq.index, eq["gross_pips"], color=C[m], lw=1, ls="--", alpha=0.7)
            ax.plot(eq.index, eq["net_pips"], color=C[m], lw=1.6, label=f"{m} (net; dashed = gross)")
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.set_ylabel("Cumulative P&L (pips, 1 unit)")
    ax.legend(frameon=False)
    _style(ax, "Direction signal backtest: gross vs net of spread")
    figs["equity"] = _b64(fig)

    # 5. markouts
    if res.flow:
        mc = res.flow["markout_curves"]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        for t, row in mc.iterrows():
            ax.plot(range(len(row)), row.values, marker="o", color=TYPE_C.get(t, "#6b7280"), label=t)
        ax.set_xticks(range(len(mc.columns)), [f"{h}s" for h in mc.columns])
        ax.axhline(0, color="#9ca3af", lw=0.8)
        ax.set_ylabel("Dealer markout (pips)")
        ax.legend(frameon=False, ncol=4)
        _style(ax, "Markout curves by client type (size-weighted)")
        figs["markouts"] = _b64(fig)
    return figs


TEMPLATE = Template("""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>eFX Signals - results</title>
<style>body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#1f2937;line-height:1.5}
h2{margin-top:36px;border-bottom:2px solid #e5e7eb;padding-bottom:4px}table{border-collapse:collapse;font-size:13px;margin:10px 0}
th,td{border-bottom:1px solid #e5e7eb;padding:5px 9px;text-align:right}th{background:#f9fafb}td:first-child,th:first-child{text-align:left}
.kpis{display:flex;gap:12px}.kpi{flex:1;border:1px solid #e5e7eb;border-radius:8px;padding:12px}.kpi b{font-size:24px;display:block}
.note{background:#f9fafb;border-left:4px solid #2563eb;padding:8px 12px;font-size:14px}img{max-width:100%}</style></head><body>
<h1>eFX Signals - {{ cfg.target }}, {{ cfg.horizon }}-minute horizon</h1>
<div style="color:#6b7280">Generated {{ today }} · data: {{ cfg.source }} · walk-forward: {{ cfg.n_folds }} folds x {{ cfg.test_days }} days</div>
<h2>Key messages for the desk</h2>
<div class="kpis">
<div class="kpi"><b>{{ "%+.0f"|format(-vol_gain*100) }}%</b>forecast loss vs HAR benchmark (LightGBM volatility)</div>
<div class="kpi"><b>{{ "%.3f"|format(best_auc) }}</b>best up/down AUC: direction is barely predictable</div>
<div class="kpi"><b>{{ "%.0f"|format(informed_c*100) }}%</b>of "tier C" clients are the informed (toxic) ones</div></div>
<ol><li><b>Volatility is predictable, direction much less.</b> Use the vol forecast to set spreads and risk limits; treat the direction signal as a weak skew input, never as a stand-alone strategy.</li>
<li><b>Costs decide.</b> The direction signals that look profitable gross are much weaker after paying the spread - see the backtest.</li>
<li><b>Markouts identify adverse selection at client level</b>, even when a single trade is hard to classify.</li></ol>
<div class="note">{{ note }}</div>
<h2>1. Volatility forecast</h2>{{ t.vol }}<p>Diebold-Mariano test vs HAR (QLIKE loss; negative = better than HAR):</p>{{ t.dm }}
<img src="data:image/png;base64,{{ f.vol_day }}"><img src="data:image/png;base64,{{ f.vol_session }}">
{% if f.shap %}<img src="data:image/png;base64,{{ f.shap }}">{% endif %}
<h2>2. Direction signal</h2>{{ t.dir }}<img src="data:image/png;base64,{{ f.equity }}">
{% if f.markouts %}<h2>3. Client flow: markouts and toxicity</h2><img src="data:image/png;base64,{{ f.markouts }}">
<p>Trade-level toxicity AUC: {{ "%.3f"|format(flow.auc_toxicity_gbm) }} (client history only: {{ "%.3f"|format(flow.auc_toxicity_client_history_only) }}).
60-second P&L by tier on the test period (USD): {{ flow.pnl_60s_usd_by_tier_test }}.</p>{{ t.tiers }}{% endif %}
<h2>4. Data quality</h2>{{ t.quality }}
</body></html>""")


def write_report(res: ExperimentResults, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = lambda df: df.to_html(index=False, float_format=lambda x: f"{x:.4g}", border=0)
    vm = res.vol_metrics.set_index("model")
    q = pd.DataFrame({p: {k: v for k, v in r.items() if k != "feed_gaps"} | {"feed_gaps": len(r["feed_gaps"])}
                      for p, r in res.quality.items()}).T.reset_index(names="pair")
    tables = {
        "vol": fmt(res.vol_metrics),
        "dm": fmt(res.vol_dm),
        "dir": fmt(res.dir_metrics[["model", "log_loss", "accuracy", "auc_up_vs_down", "n_trades", "hit_ratio",
                                    "total_gross_pips", "total_net_pips", "sharpe_gross", "sharpe_net", "sharpe_net_2x_cost"]]),
        "quality": fmt(q),
        "tiers": fmt(res.flow["tiering"].head(12)) if res.flow else "",
    }
    html = TEMPLATE.render(
        today=date.today().isoformat(), cfg=res.config, f=figures(res), t=tables,
        vol_gain=1 - vm.loc["LightGBM", "QLIKE"] / vm.loc["HAR", "QLIKE"],
        best_auc=res.dir_metrics["auc_up_vs_down"].max(),
        informed_c=res.flow["summary"]["share_clients_tier_C_that_are_informed"] if res.flow else 0,
                flow=res.flow.get("summary", {}),
        note=("Market data: simulated, with planted signals - the results validate the pipeline, not a trading edge."
              if res.config.get("source") == "simulate" else
              "Market data: real historical ticks. Client flow is still simulated on top of real prices, so the "
              "markout / tiering results illustrate the method only."),
    )
    path.write_text(html, encoding="utf-8")
    return path
