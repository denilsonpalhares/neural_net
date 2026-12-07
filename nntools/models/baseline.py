"""Logistic-regression baseline: the floor a neural network has to beat."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def flatten(X: np.ndarray, last: int) -> np.ndarray:
    """X: (N, window, F) -> (N, last*F), using only the last `last` candles."""
    return X[:, -last:, :].reshape(len(X), -1)


def fit_best_c(Xtr, ytr, Xva, yva, grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Fit one model per regularisation strength C; keep the best on validation log-loss."""
    from sklearn.metrics import log_loss
    best = None
    for c in grid:
        m = LogisticRegression(C=c, max_iter=2000).fit(Xtr, ytr)
        ll = log_loss(yva, m.predict_proba(Xva)[:, 1])
        if best is None or ll < best[0]:
            best = (ll, c, m)
    return best[2], best[1]
