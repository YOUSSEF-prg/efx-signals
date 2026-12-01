"""Machine-learning models: gradient boosting (LightGBM) and a neural network.

LightGBM is the workhorse for tabular data: it handles missing values (feed
gaps), non-linearities and interactions (e.g. "spread is wide AND a release
is in 2 minutes") without feature scaling. Its ``pred_contrib`` option returns
exact TreeSHAP contributions, used to explain predictions to traders.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=200,  # large leaves: financial data is noisy
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


class GBMRegressor:
    name = "LightGBM"

    def __init__(self, features: list[str], **params):
        self.features = features
        self.params = {**GBM_PARAMS, **params}

    def fit(self, data, y):
        self.m_ = lgb.LGBMRegressor(**self.params)
        self.m_.fit(data[self.features], y)
        return self

    def predict(self, data):
        return self.m_.predict(data[self.features])

    def shap_values(self, data) -> pd.DataFrame:
        contrib = self.m_.predict(data[self.features], pred_contrib=True)
        return pd.DataFrame(contrib[:, :-1], columns=self.features, index=data.index)


class GBMClassifier:
    name = "LightGBM"

    def __init__(self, features: list[str], **params):
        self.features = features
        # direction is much noisier: stronger regularisation, fewer trees
        self.params = {**GBM_PARAMS, "n_estimators": 200, "min_child_samples": 500, "num_leaves": 15, **params}

    def fit(self, data, y):
        self.m_ = lgb.LGBMClassifier(**self.params)
        self.m_.fit(data[self.features], y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, data):
        return self.m_.predict_proba(data[self.features])


class MLPVol:
    """Feed-forward neural network (2 hidden layers) on standardised features."""

    name = "MLP"

    def __init__(self, features: list[str], seed: int = 0):
        self.features = features
        self.seed = seed

    def fit(self, data, y):
        self.m_ = make_pipeline(
            SimpleImputer(), StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                         max_iter=200, random_state=self.seed),
        )
        self.m_.fit(data[self.features], y)
        # guardrail: a neural net extrapolates linearly on out-of-range inputs
        # (e.g. extreme spreads at rollover); trees are naturally bounded
        self.lo_, self.hi_ = float(np.min(y)), float(np.max(y))
        return self

    def predict(self, data):
        return np.clip(self.m_.predict(data[self.features]), self.lo_ - 1.0, self.hi_ + 1.0)


class MLPDirection:
    name = "MLP"

    def __init__(self, features: list[str], seed: int = 0):
        self.features = features
        self.seed = seed

    def fit(self, data, y):
        self.m_ = make_pipeline(
            SimpleImputer(), StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, early_stopping=True,
                          max_iter=200, random_state=self.seed),
        )
        self.m_.fit(data[self.features], y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, data):
        return self.m_.predict_proba(data[self.features])
