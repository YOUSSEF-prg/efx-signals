# eFX Signals

**Short-term FX volatility and direction forecasting on tick data, with client-flow markout analysis, built as a decision-support tool for an electronic FX (eFX) market-making desk.**

The project covers the full workflow of a desk quant / data scientist: literature review → data collection and quality checks → feature engineering → baseline and machine-learning models → leakage-free validation → trading-relevant metrics → explanation and presentation to traders.

![vol](docs/vol_forecast.png)

## What it does

| Step | Module | Content |
|---|---|---|
| Data | `data/dukascopy.py`, `data/simulate.py` | Free Dukascopy tick downloader (`.bi5` decoding) **or** a realistic tick simulator (vol clustering, intraday seasonality, macro releases, 4pm fixing, rollover, lead-lag, order-flow) |
| Quality | `data/cleaning.py` | Duplicates, crossed quotes, spread outliers, price spikes, feed gaps → documented quality report |
| Bars | `data/bars.py` | 1-minute bars with sparse-sampled realised variance; tick and volume bars |
| Features | `features/build.py` | 43 features: multi-horizon realised volatility, returns, spread, tick intensity, bid/ask volume imbalance, sessions, fixing, distance to macro releases, cross-pair lead-lag, USD index proxy, triangular residual |
| Volatility models | `models/baselines.py`, `models/ml.py` | Persistence, EWMA, **intraday HAR-RV** with seasonality, **GARCH(1,1)**, **LightGBM**, MLP (+ optional PyTorch **LSTM**) |
| Direction models | same | Class prior, 3-feature logistic regression, LightGBM, MLP |
| Validation | `evaluation/cv.py` | **Walk-forward** with **purging**; **purged K-fold with embargo** (López de Prado) |
| Metrics | `evaluation/metrics.py`, `backtest.py` | **QLIKE**, out-of-sample R² vs HAR, **Diebold-Mariano** test, log-loss/AUC, backtest **net of spread** with cost sensitivity |
| Client flow | `flow/markouts.py` | **Markout curves**, trade-level toxicity classifier, client tiering and pricing actions |
| Delivery | `report.py`, `app/dashboard.py` | HTML report for the desk + **Streamlit** dashboard with SHAP explanations |

## Results (simulated data, EURUSD, 5-minute horizon, 5 walk-forward folds)

| Volatility model | QLIKE ↓ | R² OOS vs HAR | Diebold-Mariano vs HAR |
|---|---|---|---|
| **LightGBM** | **0.129** | **+19%** | significantly better (p < 0.001) |
| MLP | 0.162 | 0% | not significant |
| HAR (benchmark) | 0.165 | - | - |
| Persistence | 0.208 | −20% | worse |
| GARCH(1,1) | 0.225 | −40% | worse |

* **Volatility is predictable** (correlation forecast/realised ≈ 0.91). LightGBM beats the HAR benchmark by 22% in QLIKE overall and in every session, with the largest gain in the London/NY overlap. The gain comes from the spread, tick-intensity and cross-pair volatility features (see SHAP chart in the report).
* **Direction is barely predictable** (up/down AUC 0.52-0.55). The simple logistic regression beats LightGBM. Gains that look large before costs shrink a lot once the spread is paid, and disappear when costs double for most models.
* **Markouts separate client types clearly**: informed flow costs the dealer about 0.2 pip after 30 seconds, while corporate flow keeps the spread. A single trade is hard to classify (AUC 0.54), but aggregating per client puts 5 of the 6 "tier C" clients in the informed group.

![markouts](docs/markouts.png)

> ⚠️ The simulator contains *planted* signals so that the pipeline can be validated end-to-end. The figures validate the methodology, not a trading edge. Run on real Dukascopy data (`--source parquet`) to obtain realistic results. The direction signal in particular should be expected to be much weaker.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                                   # 14 unit tests (incl. a no-look-ahead test)
python -m efx_signals                       # simulate 6 weeks, run everything (~1-2 min)
streamlit run app/dashboard.py              # interactive dashboard
```

Outputs land in `outputs/`: `report.html`, predictions, metrics, markouts and client tiering.

### Real data (Dukascopy)
```bash
python -m efx_signals.data.dukascopy EURUSD 2025-01-06 2025-02-15
python -m efx_signals.data.dukascopy GBPUSD 2025-01-06 2025-02-15
python -m efx_signals.data.dukascopy USDJPY 2025-01-06 2025-02-15
python -m efx_signals.data.dukascopy EURGBP 2025-01-06 2025-02-15
python -m efx_signals --source parquet
```
Optionally add `data/calendar.csv` (`ts,currency,event,importance`) for macro-release features.

## Repository layout
```
efx_signals/
├── data/         simulate.py · dukascopy.py · cleaning.py · bars.py
├── features/     build.py (features + targets, strict timing convention)
├── models/       baselines.py · ml.py · lstm.py (optional, PyTorch)
├── evaluation/   cv.py · metrics.py · backtest.py
├── flow/         markouts.py
├── pipeline.py   end-to-end experiment     report.py   HTML report
app/dashboard.py  Streamlit decision-support tool
docs/             state_of_the_art.md · methodology.md · user_guide.md
tests/            pytest
```

## Documentation
* [State of the art](docs/state_of_the_art.md): FX microstructure, volatility forecasting, ML in finance, eFX market making.
* [Methodology](docs/methodology.md): design choices, validation, pitfalls, limits.
* [User guide](docs/user_guide.md): installation, data, configuration, adding a model.

*Educational project. No proprietary data. MIT licence.*
