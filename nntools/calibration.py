"""Calibration of probabilities: when the model says 60%, does the price go up ~60% of the time?"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Equal-count bins (probabilities cluster near 0.5, equal-width bins would be nearly empty)."""
    order = np.argsort(p)
    out = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            out.append({"n": int(len(chunk)), "mean_p": float(p[chunk].mean()), "up_rate": float(y[chunk].mean())})
    return out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: average |predicted - actual| over the bins, weighted by size."""
    r = reliability(y, p, bins)
    return float(sum(b["n"] * abs(b["mean_p"] - b["up_rate"]) for b in r) / len(y))


def slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit y ~ sigmoid(a*logit(p) + b). Perfect calibration: slope 1, intercept 0.
    Slope < 1: the model is over-confident. Slope > 1: under-confident."""
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


class Platt:
    """Two-parameter recalibration: p' = sigmoid(a*logit(p) + b)."""

    def fit(self, y: np.ndarray, p: np.ndarray) -> "Platt":
        self.a, self.b = slope_intercept(y, p)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * logit(p) + self.b)))
