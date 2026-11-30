"""Optional sequence model: LSTM on the last ``lookback`` minutes (PyTorch).

Install with ``pip install torch`` (CPU is enough). Not part of the default
pipeline: on tabular features with strong hand-crafted volatility predictors,
an LSTM rarely beats LightGBM and is slower to train and harder to explain.
It is provided to compare a sequence model against tabular models.

Usage::

    from efx_signals.models.lstm import LSTMVol
    m = LSTMVol(["logrv_1", "ret_1", "spread", "imb_1", "hour_sin", "hour_cos"]).fit(train, train["y_logrv"])
    pred = m.predict(test)   # NaN for the first ``lookback`` rows of ``test``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None


def make_sequences(x: np.ndarray, lookback: int) -> np.ndarray:
    """(n, k) -> (n - lookback + 1, lookback, k) sliding windows."""
    idx = np.arange(lookback)[None, :] + np.arange(len(x) - lookback + 1)[:, None]
    return x[idx]


class _Net(nn.Module if torch else object):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMVol:
    name = "LSTM"

    def __init__(self, features: list[str], lookback: int = 60, hidden: int = 32,
                 epochs: int = 5, batch_size: int = 256, lr: float = 1e-3, seed: int = 0):
        if torch is None:
            raise ImportError("PyTorch is required: pip install torch")
        self.features, self.lookback, self.hidden = features, lookback, hidden
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed

    def _x(self, data: pd.DataFrame) -> np.ndarray:
        x = data[self.features].to_numpy(dtype=np.float32)
        x = (x - self.mu_) / self.sd_
        return np.nan_to_num(x)

    def fit(self, data: pd.DataFrame, y):
        torch.manual_seed(self.seed)
        x_raw = data[self.features].to_numpy(dtype=np.float32)
        self.mu_ = np.nanmean(x_raw, axis=0)
        self.sd_ = np.nanstd(x_raw, axis=0) + 1e-6
        self.y_mu_, self.y_sd_ = float(np.mean(y)), float(np.std(y))
        X = make_sequences(self._x(data), self.lookback)
        Y = ((np.asarray(y, dtype=np.float32) - self.y_mu_) / self.y_sd_)[self.lookback - 1:]
        X_t, Y_t = torch.from_numpy(X), torch.from_numpy(Y)
        self.net_ = _Net(len(self.features), self.hidden)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(X_t))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(X_t[b]), Y_t[b])
                loss.backward()
                opt.step()
        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        X = torch.from_numpy(make_sequences(self._x(data), self.lookback))
        self.net_.eval()
        with torch.no_grad():
            p = self.net_(X).numpy() * self.y_sd_ + self.y_mu_
        return np.r_[np.full(self.lookback - 1, np.nan), p]
