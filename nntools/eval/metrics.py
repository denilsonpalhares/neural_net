"""Evaluation of probabilistic up/down predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion (accuracy)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def evaluate(y: np.ndarray, p: np.ndarray, thresholds=(0.5, 0.52, 0.55, 0.6)) -> dict:
    """y in {0,1}, p = P(up). Accuracy is reported per confidence threshold t:
    only samples with p >= t (call up) or p <= 1-t (call down) are counted."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {
        "n": int(len(y)), "up_rate": float(y.mean()),
        "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
        "log_loss_const": float(log_loss(y, np.full_like(p, y.mean()))),  # constant-probability reference
        "by_threshold": [],
    }
    for t in thresholds:
        sel = (p >= t) | (p <= 1 - t) if t > 0.5 else np.ones(len(p), bool)
        pred = (p[sel] >= 0.5).astype(int)
        k, n = int((pred == y[sel]).sum()), int(sel.sum())
        lo, hi = wilson(k, n)
        out["by_threshold"].append({"threshold": t, "n": n, "coverage": n / len(y),
                                    "accuracy": k / n if n else None, "ci_low": lo, "ci_high": hi})
    # calibration: 10 equal-width probability bins
    bins = np.clip((p * 10).astype(int), 0, 9)
    out["calibration"] = [{"bin": b / 10, "n": int((bins == b).sum()),
                           "mean_p": float(p[bins == b].mean()), "up_rate": float(y[bins == b].mean())}
                          for b in range(10) if (bins == b).any()]
    return out
