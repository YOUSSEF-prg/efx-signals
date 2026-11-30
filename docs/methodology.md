# Methodology

## 1. Data

**Source.** Dukascopy provides free tick-level bid/ask quotes with quoted volumes for the main pairs. These are quotes from one liquidity venue, not the consolidated market or actual trades. Bank-internal data (client trades, own quotes, hedge fills) would replace them in production.

**Simulator.** `data/simulate.py` generates 6 weeks of ticks for EURUSD, GBPUSD, EURGBP and USDJPY from currency factors. EURGBP is therefore consistent with EURUSD/GBPUSD by construction. The simulator includes:
* 3-component stochastic volatility;
* intraday seasonality, 4pm fixing and rollover;
* 24 macro releases;
* a weak lead-lag (EURUSD absorbs 12% of USD shocks one minute late);
* weak order-flow predictability;
* injected errors.

These signals are *planted* on purpose, so that the pipeline can be shown to find them.

**Cleaning** (`data/cleaning.py`). Each rule is counted in a report:

| Rule | Why |
|---|---|
| Exact duplicates | Feed retransmissions |
| Ticks Friday 22:00 to Sunday 22:00 UTC | Market closed |
| bid ≥ ask, non-positive prices | Invalid quotes |
| Spread > 20 × rolling median | Off-market quotes |
| Mid more than 15 pips from the median of 11 neighbours | Isolated spikes that revert |
| Gaps > 10 min in market hours | Reported, not filled: a model must know data is missing |

On simulated data, the rules recover all injected duplicates, crossed quotes and spikes, and the 25-minute feed gap.

**Bars.** One-minute bars of the mid price. Realised variance is computed from 10-second log returns of the mid, which limits microstructure noise. Bars are then reindexed on a regular minute grid, so that rolling windows count minutes, not bars. Tick bars and volume bars are also available.

## 2. Timing convention (no look-ahead)

A bar labelled *t* covers [t, t+1min). Features at *t* use bars ≤ t, and targets use bars t+1 … t+h. A unit test rebuilds the features on data truncated at a cut-off date and checks that past rows are identical: this proves that no feature uses the future.

## 3. Targets

* **Volatility**: log of the realised variance over the next *h* = 5 minutes. The log makes the distribution close to normal and the errors relative.
* **Direction**: 3 classes over *h* minutes: up / down if the move exceeds the current spread, flat otherwise. A move smaller than the spread cannot be traded profitably.

## 4. Features (43)

| Family | Examples | Rationale |
|---|---|---|
| Volatility | log RV over 1, 5, 15, 60, 240, 1440 min; Parkinson; range | Volatility clustering, HAR idea |
| Returns | 1, 5, 15, 60 min | Momentum / mean reversion |
| Liquidity | spread, spread z-score, tick count, tick ratio | Spread and activity anticipate volatility |
| Order flow | bid/ask volume imbalance (1, 5 min) | Evans & Lyons |
| Calendar | hour (sin/cos), sessions, fixing, rollover, minutes to/since a release, importance | Seasonality, scheduled events |
| Cross-pairs | other pairs' returns and volatility, USD index proxy, triangular residual | Lead-lag, common USD factor |

## 5. Models

| Volatility | Direction |
|---|---|
| Persistence, EWMA (half-life 30 min) | Training class frequencies |
| Intraday HAR: logRV_5, logRV_60, logRV_1440 + seasonal factor | Logistic regression on 3 features |
| GARCH(1,1) on de-seasonalised returns, Mincer-Zarnowitz calibration | LightGBM (strongly regularised) |
| LightGBM (400 trees, min 200 obs/leaf) | MLP (32 units) |
| MLP (64-32), optional LSTM (60-minute sequences) | |

The hyperparameters are deliberately conservative: large leaves and a small learning rate. Financial data has a low signal-to-noise ratio, and an aggressive model learns the noise.

## 6. Validation

**Walk-forward with an expanding window.** The tests cover 5 folds of 3 trading days on the last 15 days. Each model is refitted on all the past data before each fold. The last *h* minutes before each test block are **purged**, because their labels overlap the test period. `PurgedKFold` (with a 60-minute **embargo**) is provided for hyperparameter tuning.

Why not standard K-fold? Shuffling trains the model on the future. Neighbouring minutes are also strongly correlated, so a random split leaks information and inflates scores, sometimes dramatically.

## 7. Metrics

* **QLIKE** = mean(RV/F − log(RV/F) − 1). It is robust to the noise of the realised-variance proxy (Patton, 2011) and penalises under-prediction more, which matters for risk.
* **Out-of-sample R² vs HAR**: the share of HAR's squared error removed by the model.
* **Diebold-Mariano** on the QLIKE differential, with a Newey-West variance (the overlapping 5-minute targets create autocorrelation).
* **Breakdown by session**, because a model can be good on average and bad exactly when it matters (overlap, releases).
* **Direction**: log-loss (probability quality), accuracy and up-vs-down AUC.
* **Backtest**: non-overlapping 5-minute trades when |P(up) − P(down)| > 0.05. The full spread is paid per round trip. Results are shown gross, net, and net with 2× costs (slippage, latency).

## 8. Client flow

The four client archetypes are corporate, momentum, informed and fixing. Each trade is filled at the market bid/ask.
* **Dealer markout** at h ∈ {0, 1, 5, 10, 30, 60, 120, 300} s = dealer side × (mid(t+h) − fill), in pips.
* **Toxic trade** = negative 60-second markout.
* **Toxicity classifier** (LightGBM), trained on a time split. Its features are those known at trade time:
  * size, spread, hour;
  * 5-minute volatility;
  * momentum alignment;
  * the client's historical markout, computed **only on trades whose 60-second markout was already known**, to avoid leakage;
  * time since the client's previous trade.
* **Tiering**: clients are ranked by average predicted toxicity, with A = bottom 50%, B = next 35% and C = top 15%. Each tier gets a pricing action.

## 9. Limits and next steps

* **Simulated data**: the signals are planted. Real data will show weaker direction signals and messier volatility (holidays, central-bank surprises).
* **Quotes, not trades**: Dukascopy volumes are quoted volumes, not executed order flow.
* **Costs**: the backtest assumes a fill at the touch. Latency, last look and market impact are ignored, so the cost-sensitivity line matters.
* **Stationarity**: regimes change, so monitor rolling performance and retrain on a schedule.
* **Extensions**:
  * forecast at several horizons;
  * quantile forecasts for spread setting;
  * test whether better volatility forecasts improve the simulated market-making P&L (spread = k × σ̂);
  * Hawkes processes for tick arrivals;
  * order-book (L2) data with DeepLOB-type models.
