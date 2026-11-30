# User guide

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                               # add ",deep" to install PyTorch for the LSTM
pytest -q                                             # 14 passed
```

## Running
```bash
python -m efx_signals                                  # default: simulated data, EURUSD, 5 min
python -m efx_signals --horizon 15 --target GBPUSD
python -m efx_signals --no-mlp --no-flow               # faster
python -m efx_signals --source parquet                 # real data (see below)
streamlit run app/dashboard.py                         # dashboard on the last run
```

| Option | Default | Meaning |
|---|---|---|
| `--target` | EURUSD | Pair to forecast |
| `--horizon` | 5 | Forecast horizon (minutes) |
| `--folds`, `--test-days` | 5, 3 | Walk-forward design |
| `--weeks`, `--seed` | 6, 7 | Simulated sample length / random seed |
| `--out` | outputs | Output folder |

## Real data
1. Download with `python -m efx_signals.data.dukascopy <PAIR> <start> <end>` for EURUSD, GBPUSD, EURGBP and USDJPY. Hourly files are cached in `data/raw/`, so an interrupted download resumes. Expect a few minutes per pair-month.
2. Optional: create `data/calendar.csv` with columns `ts,currency,event,importance` (UTC, importance `high`/`medium`) from a public economic calendar.
3. Run `python -m efx_signals --source parquet`.

## Outputs (`outputs/`)
| File | Content |
|---|---|
| `report.html` | Desk-facing report |
| `predictions.parquet` | Out-of-sample predictions of every model, every minute |
| `vol_metrics.csv`, `vol_diebold_mariano.csv`, `vol_qlike_by_session.csv` | Volatility evaluation |
| `direction_metrics.csv`, `equity.parquet` | Direction evaluation and backtest |
| `shap_importance.csv` | Mean absolute SHAP per feature |
| `client_trades.parquet`, `markout_curves.csv`, `client_tiering.csv`, `flow_summary.json` | Flow analysis |
| `data_quality.json` | Cleaning report per pair |

## Using the pieces separately
```python
from efx_signals.data.dukascopy import download_ticks
from efx_signals.data.cleaning import clean_ticks, add_mid_spread
from efx_signals.data.bars import time_bars
from efx_signals.models.baselines import IntradayHAR
from efx_signals.evaluation.metrics import qlike, diebold_mariano
```

## Adding a model
A volatility model needs `fit(data, y)` and `predict(data)`. A direction model needs `fit(data, y)`, `predict_proba(data)` and `classes_`. They also need a `name` attribute. Add the model to `vol_models` / `dir_models` in `pipeline.run_experiment`: it is then evaluated, tested against HAR, backtested and shown in the report and dashboard automatically.

## LSTM (optional)
```python
from efx_signals.models.lstm import LSTMVol
m = LSTMVol(["logrv_1", "ret_1", "spread", "imb_1", "hour_sin", "hour_cos"], lookback=60, epochs=5)
m.fit(train, train["y_logrv"]); pred = m.predict(test)
```
Compare it with LightGBM and HAR using `qlike` and `diebold_mariano`. Expect long training times on CPU.
