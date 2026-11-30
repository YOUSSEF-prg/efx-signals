import warnings; warnings.filterwarnings("ignore")
import numpy as np
from efx_signals.pipeline import load_data, PIPS
from efx_signals.data.cleaning import clean_ticks, add_mid_spread
from efx_signals.data.bars import time_bars
from efx_signals.features.build import build_dataset, feature_columns
from efx_signals.evaluation.cv import walk_forward_splits
from efx_signals.evaluation.metrics import qlike, qlike_series, diebold_mariano
from efx_signals.models.baselines import IntradayHAR
from efx_signals.models.ml import GBMRegressor
from efx_signals.models.lstm import LSTMVol

# Data and features (same as the pipeline)
ticks, cal = load_data("simulate")
bars = {p: time_bars(add_mid_spread(clean_ticks(t, PIPS[p])[0], PIPS[p])) for p, t in ticks.items()}
data = build_dataset(bars, cal, "EURUSD", 5, PIPS)

# Last walk-forward fold: train on the past, test on the last 3 days
tr, te = walk_forward_splits(data.index, 5, 3, 5)[-1]
train, test = data.iloc[tr], data.iloc[te]
y = test["y_logrv"].to_numpy()

preds = {}
preds["HAR"] = IntradayHAR(5).fit(train, train["y_logrv"].to_numpy()).predict(test)
preds["LightGBM"] = GBMRegressor(feature_columns(data)).fit(train, train["y_logrv"]).predict(test)
print("Training LSTM (a few minutes on CPU)...")
lstm = LSTMVol(["logrv_1", "logrv_5", "ret_1", "spread", "imb_1", "hour_sin", "hour_cos"],
               lookback=60, epochs=5)
preds["LSTM"] = lstm.fit(train, train["y_logrv"].to_numpy()).predict(test)

ok = ~np.isnan(preds["LSTM"])  # the LSTM needs 60 minutes of history
for name, p in preds.items():
    print(f"{name:10s} QLIKE = {qlike(y[ok], p[ok]):.4f}")
print("LSTM vs HAR:", diebold_mariano(qlike_series(y[ok], preds["LSTM"][ok]),
                                      qlike_series(y[ok], preds["HAR"][ok]), 5))