"""Benchmark models. A machine-learning model is only useful if it beats these.

Volatility (target = log realised variance over the next h minutes):
* ``Persistence``  - tomorrow looks like today: last h-minute RV;
* ``EWMA``         - RiskMetrics-style exponential smoothing of 1-minute RV;
* ``IntradayHAR``  - HAR-RV of Corsi (2009) adapted to intraday data, with an
                     intraday seasonality factor (Andersen & Bollerslev, 1997);
* ``Garch11``      - GARCH(1,1) on de-seasonalised 1-minute returns.

Direction (target = down / flat / up over the next h minutes):
* ``PriorClassifier``  - always predicts the training class frequencies;
* ``SmallLogit``       - logistic regression on 3 intuitive features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-14


def seasonal_profile(data: pd.DataFrame, col: str = "logrv_1") -> pd.Series:
    """Average log 1-minute RV per minute of day, smoothed over 15 minutes."""
    prof = data.groupby("minute_of_day")[col].mean().reindex(range(1440))
    prof = prof.interpolate(limit_direction="both")
    ext = pd.concat([prof.iloc[-15:], prof, prof.iloc[:15]])
    return ext.rolling(15, center=True).mean().iloc[15:-15]


def _future_seasonal(profile: pd.Series, minute: np.ndarray, h: int) -> np.ndarray:
    """log of the expected seasonal variance over the next h minutes."""
    v = np.exp(profile.to_numpy())
    idx = (minute[:, None] + np.arange(1, h + 1)[None, :]) % 1440
    return np.log(v[idx].sum(axis=1))


class Persistence:
    name = "Persistence"

    def __init__(self, horizon: int):
        self.h = horizon

    def fit(self, data, y=None):
        return self

    def predict(self, data):
        return data[f"logrv_{self.h}"].to_numpy() if f"logrv_{self.h}" in data else data["logrv_5"].to_numpy()


class EWMA:
    """Exponentially weighted 1-minute RV, scaled to h minutes."""

    name = "EWMA"

    def __init__(self, horizon: int, half_life: int = 30):
        self.h, self.hl = horizon, half_life

    def fit(self, data, y=None):
        return self

    def predict(self, data):
        rv1 = np.exp(data["logrv_1"])
        ew = rv1.ewm(halflife=self.hl, min_periods=1).mean()
        return np.log(self.h * ew.to_numpy() + EPS)


class IntradayHAR:
    """y = b0 + b1 logRV_5 + b2 logRV_60 + b3 logRV_1440 + b4 seasonal(t, t+h)."""

    name = "HAR"
    cols = ["logrv_5", "logrv_60", "logrv_1440"]

    def __init__(self, horizon: int):
        self.h = horizon

    def _design(self, data):
        seas = _future_seasonal(self.profile_, data["minute_of_day"].to_numpy(), self.h)
        X = np.column_stack([np.ones(len(data)), data[self.cols].to_numpy(), seas])
        return X

    def fit(self, data, y):
        self.profile_ = seasonal_profile(data)
        X = self._design(data)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        self.coef_, *_ = np.linalg.lstsq(X[ok], np.asarray(y)[ok], rcond=None)
        return self

    def predict(self, data):
        X = self._design(data)
        X = np.where(np.isfinite(X), X, np.nanmean(X, axis=0))
        return X @ self.coef_


class Garch11:
    """GARCH(1,1) on de-seasonalised 1-minute returns, h-step variance forecast.

    z_t = r_t / sqrt(S(minute_t)), where S is the average squared 1-minute
    return at that time of day (intraday seasonality), and
    sigma2_t = omega + alpha * z_{t-1}^2 + beta * sigma2_{t-1}, fitted by
    Gaussian maximum likelihood on the training period.

    The h-step forecast of the variance of returns (in pips^2) is mapped to
    the log-RV target with a linear calibration estimated on the training set
    (Mincer-Zarnowitz regression), because squared 1-minute returns and the
    10-second realised variance are on different scales.
    """

    name = "GARCH"

    def __init__(self, horizon: int):
        self.h = horizon

    def _seasonal(self, minute):
        return self.s_profile_[minute % 1440]

    @staticmethod
    def _filter(z, omega, alpha, beta):
        """Vectorised GARCH recursion (linear filter), sigma2_0 = 1."""
        x = omega + alpha * z[:-1] ** 2
        rest = lfilter([1.0], [1.0, -beta], x, zi=[beta * 1.0])[0]
        return np.r_[1.0, rest]

    def _var_forecast(self, data):
        omega, alpha, beta = self.params_
        minute = data["minute_of_day"].to_numpy()
        z = data["ret_1"].fillna(0).to_numpy() / np.sqrt(self._seasonal(minute))
        s2 = self._filter(z, omega, alpha, beta)
        s2_next = omega + alpha * z**2 + beta * s2  # variance of z_{t+1}
        lr = omega / max(1 - alpha - beta, 1e-6)
        total = np.zeros(len(z))
        for k in range(1, self.h + 1):
            ez2 = lr + (alpha + beta) ** (k - 1) * (s2_next - lr)
            total += ez2 * self._seasonal(minute + k)
        return np.log(total + EPS)

    def fit(self, data, y):
        sq = data["ret_1"] ** 2
        prof = sq.groupby(data["minute_of_day"]).mean().reindex(range(1440)).interpolate(limit_direction="both")
        ext = pd.concat([prof.iloc[-15:], prof, prof.iloc[:15]])
        self.s_profile_ = ext.rolling(15, center=True).mean().iloc[15:-15].to_numpy()
        minute = data["minute_of_day"].to_numpy()
        z = data["ret_1"].fillna(0).to_numpy() / np.sqrt(self._seasonal(minute))

        def nll(p):
            omega, alpha, beta = p
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999:
                return 1e12
            s2 = self._filter(z, omega, alpha, beta)
            return 0.5 * np.sum(np.log(s2) + z**2 / s2)

        res = minimize(nll, x0=[0.05, 0.08, 0.87], method="Nelder-Mead", options={"maxiter": 300})
        self.params_ = res.x
        f = self._var_forecast(data)
        ok = np.isfinite(f) & np.isfinite(y)
        self.calib_ = np.polyfit(f[ok], np.asarray(y)[ok], 1)
        return self

    def predict(self, data):
        return np.polyval(self.calib_, self._var_forecast(data))


class PriorClassifier:
    name = "Prior"

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.p_ = np.array([np.mean(y == c) for c in self.classes_])
        return self

    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1))


class SmallLogit:
    name = "Logit"
    cols = ["ret_1", "imb_1", "usd_index_ret_1"]

    def fit(self, X, y):
        self.m_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        self.m_.fit(X[self.cols].fillna(0), y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X[self.cols].fillna(0))
