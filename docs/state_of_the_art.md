# State of the art

A short literature review that motivates the design choices of the project.

## 1. The eFX market and the market-maker's problem

FX is the largest financial market. The BIS Triennial Survey 2022 reported about USD 7.5 trillion of daily turnover. Spot G10 trading is now mostly electronic: on inter-dealer platforms (EBS, Refinitiv/LSEG Matching), multi-dealer ECNs, and banks' single-dealer platforms streaming prices to clients. The rise of algorithmic trading in FX is documented by Chaboud, Chiquoine, Hjalmarsson & Vega (2014, *Journal of Finance*).

An eFX market maker streams bid/ask prices and must decide:
* **the spread**: wide enough to cover volatility risk and adverse selection, tight enough to win flow;
* **the skew**: shifting the mid to reduce inventory or follow a short-term view;
* **risk management**: internalising client flow (offsetting buys and sells from different clients) vs hedging in the market (Butz & Oomen, 2019, *Quantitative Finance*);
* **flow management**: recognising "toxic" (informed) flow, for instance with markouts. Oomen (2017, *Quantitative Finance*) analyses the controversial *last look* practice.

The theoretical anchors are the following:
* inventory-based optimal quoting (Avellaneda & Stoikov, 2008);
* adverse selection, i.e. the dealer loses to better-informed traders (Glosten & Milgrom, 1985; Kyle, 1985).

Conduct rules are set by the **FX Global Code**. The **WM/Reuters 4pm fixing** has been computed over a 5-minute window since 2015, and creates predictable activity peaks.

**Implication for the project**: the most useful forecasts for the desk are *volatility* (spread and risk sizing) and *flow toxicity* (pricing per client), more than the *direction* of the price.

## 2. FX microstructure

* Lyons (2001), *The Microstructure Approach to Exchange Rates*, and Evans & Lyons (2002, *JPE*) show that **order flow** explains a large share of short-term exchange-rate moves. This motivates the bid/ask volume imbalance features.
* Intraday volatility is **strongly seasonal**: Asian session, London open, London/NY overlap, macro releases (Andersen & Bollerslev, 1997, 1998). Forecasts must account for it, hence the session, fixing and event features, and the seasonal HAR.
* Tick-by-tick returns are polluted by **microstructure noise** (bid/ask bounce, price discreteness). Realised variance must therefore be computed on sparsely sampled returns or with noise-robust estimators (Zhang, Mykland & Aït-Sahalia, 2005). Here, mid returns are sampled every 10 seconds.

## 3. Volatility forecasting

* **Realised volatility** (Andersen, Bollerslev, Diebold & Labys, 2001, 2003) makes volatility almost observable from intraday data.
* **GARCH(1,1)** (Bollerslev, 1986) is the classic benchmark. Hansen & Lunde (2005) found it hard to beat on daily data, but it uses squared returns only, which are a noisy signal.
* **HAR-RV** (Corsi, 2009) regresses future RV on RV over several horizons (in the original, day, week and month). It is simple, robust and very hard to beat, so it is the main benchmark here, in an intraday version (5 minutes, 1 hour, 1 day) with a seasonal factor.
* **Evaluation**: forecasts are compared with a *noisy* proxy of the true variance. Patton (2011) shows that only some loss functions give consistent rankings; **QLIKE** and MSE are robust choices. The **Diebold-Mariano** (1995) test checks whether a loss difference is significant.

## 4. Machine learning for financial time series

* Gradient boosting (**LightGBM**, Ke et al., 2017) is the reference for tabular data. It captures non-linearities and interactions, and handles missing values.
* Gu, Kelly & Xiu (2020, *Review of Financial Studies*) show that trees and neural networks improve return prediction, but mainly through non-linear interactions, and the gains are modest.
* On limit order book data, deep models (Sirignano & Cont, 2019; DeepLOB, Zhang, Zohren & Roberts, 2019) find predictable short-horizon price moves. These models need full order-book data and large samples.
* López de Prado (2018), *Advances in Financial Machine Learning*, describes the main pitfalls:
  * look-ahead bias;
  * overlapping labels, which require **purging and embargo**;
  * backtest overfitting;
  * the need for information-driven bars.
* **Explainability**: SHAP values (Lundberg & Lee, 2017) give an exact additive decomposition of tree predictions (TreeSHAP), which is essential for traders to trust a model.

## 5. Positioning of this project

| Choice | Justification from the literature |
|---|---|
| Volatility as the primary target | Strongly predictable, directly useful for spreads and risk |
| HAR as the benchmark | Hard to beat (Corsi, 2009); a fair test for ML |
| QLIKE + Diebold-Mariano | Robust to noisy RV proxies (Patton, 2011) |
| Walk-forward + purging | Avoids leakage from overlapping labels (López de Prado, 2018) |
| Backtest net of spread | In eFX, the cost of crossing the spread dominates small signals |
| Markouts for flow toxicity | Standard industry measure of adverse selection |

## References
* Andersen, T. & Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. *Journal of Empirical Finance*.
* Andersen, T. & Bollerslev, T. (1998). Answering the skeptics: yes, standard volatility models do provide accurate forecasts. *International Economic Review*.
* Andersen, T., Bollerslev, T., Diebold, F. & Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica*.
* Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*.
* Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*.
* Butz, M. & Oomen, R. (2019). Internalisation by electronic FX spot dealers. *Quantitative Finance*.
* Chaboud, A., Chiquoine, B., Hjalmarsson, E. & Vega, C. (2014). Rise of the machines: algorithmic trading in the foreign exchange market. *Journal of Finance*.
* Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
* Diebold, F. & Mariano, R. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
* Evans, M. & Lyons, R. (2002). Order flow and exchange rate dynamics. *Journal of Political Economy*.
* Glosten, L. & Milgrom, P. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*.
* Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*.
* Hansen, P. & Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*.
* Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
* Kyle, A. (1985). Continuous auctions and insider trading. *Econometrica*.
* López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
* Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
* Lyons, R. (2001). *The Microstructure Approach to Exchange Rates*. MIT Press.
* Oomen, R. (2017). Last look. *Quantitative Finance*.
* Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
* Sirignano, J. & Cont, R. (2019). Universal features of price formation in financial markets: perspectives from deep learning. *Quantitative Finance*.
* Zhang, L., Mykland, P. & Aït-Sahalia, Y. (2005). A tale of two time scales. *Journal of the American Statistical Association*.
* Zhang, Z., Zohren, S. & Roberts, S. (2019). DeepLOB: deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*.
