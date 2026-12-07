"""Walk-forward evaluation with a logistic model: how stable is the signal over time,
and does retraining regularly help?

For each quarter Q between `first_test` and the end of the validation block:
    fixed     trained once on everything before `first_test`, never retrained
    expanding retrained before every quarter on all data up to Q
    rolling   retrained before every quarter on the last `rolling_years` years only
The test block (2026) is never touched. Features are re-standardised with each fold's own
training data, so no fold sees statistics from its future.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from nntools import dataset
from nntools.config import horizon_hours, load_config
from nntools.eval import backtest
from nntools.eval.metrics import wilson

SCHEMES = ("fixed", "expanding", "rolling")


def _fit(X, y, C):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)
    return lambda Z: m.predict_proba(sc.transform(Z))[:, 1]


def _metrics(y, p, dead):
    k = ~dead
    yy, pp = y[k], np.clip(p[k], 1e-6, 1 - 1e-6)
    hits = int(((pp >= 0.5) == yy).sum())
    lo, hi = wilson(hits, len(yy))
    return {"n": int(len(yy)), "acc": hits / len(yy), "ci_low": lo, "ci_high": hi,
            "auc": float(roc_auc_score(yy, pp)) if 0 < yy.sum() < len(yy) else None,
            "log_loss": float(log_loss(yy, pp)), "log_loss_const": float(log_loss(yy, np.full_like(pp, yy.mean())))}


def run(project: Path, fee_bps: float = 10.0, rolling_years: int = 2, first_test: str = "2022-01-01",
        threshold: float = 0.5, long_only: bool = False, C: float = 0.01) -> dict:
    project = Path(project)
    cfg = load_config(project)
    H = horizon_hours(cfg)
    PURGE = pd.Timedelta(hours=H + 1)   # the label of the last training sample looks H hours ahead
    feats, samples = dataset.load(project)
    end = pd.Timestamp(str(cfg["split"]["validation"][1]), tz="UTC") + pd.Timedelta(days=1)   # never beyond validation
    X = feats.to_numpy(dtype="float64")
    t = samples.index
    ok = samples["usable"].to_numpy() & (t < end)
    dead = samples["dead"].to_numpy()
    y = samples["y"].to_numpy()
    t0 = pd.Timestamp(first_test, tz="UTC")
    train_ok = ok & ~dead

    fixed = _fit(X[train_ok & (t < t0 - PURGE)], y[train_ok & (t < t0 - PURGE)], C)
    quarters = pd.date_range(t0, end, freq="QS", tz="UTC")
    bounds = list(zip(quarters[:-1], quarters[1:])) if len(quarters) > 1 else []
    if len(quarters) and quarters[-1] < end:
        bounds.append((quarters[-1], end))

    folds, preds = [], {s: [] for s in SCHEMES}
    keep_idx = []
    for qs, qe in bounds:
        te = ok & (t >= qs) & (t < qe)
        if te.sum() < 100:
            continue
        before = train_ok & (t < qs - PURGE)
        models_ = {"fixed": fixed,
                   "expanding": _fit(X[before], y[before], C),
                   "rolling": _fit(X[before & (t >= qs - pd.DateOffset(years=rolling_years))],
                                   y[before & (t >= qs - pd.DateOffset(years=rolling_years))], C)}
        fold = {"start": qs.strftime("%Y-%m-%d"), "end": (qe - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "n": int(te.sum()), "up_rate": float(y[te & ~dead].mean()), "schemes": {}}
        idx = np.flatnonzero(te)
        keep_idx.append(idx)
        for name, f in models_.items():
            p = f(X[idx])
            preds[name].append(p)
            m = _metrics(y[idx], p, dead[idx])
            b = backtest.run(t[idx], samples["ret_next"].to_numpy()[idx], p, threshold, fee_bps, 0.0, long_only, H)
            m["net_return"], m["gross_return"] = b["net_return"], b["gross_return"]
            fold["schemes"][name] = m
        folds.append(fold)

    idx = np.concatenate(keep_idx)
    times, ret = t[idx], samples["ret_next"].to_numpy()[idx]
    overall = {}
    for name in SCHEMES:
        p = np.concatenate(preds[name])
        m = _metrics(y[idx], p, dead[idx])
        bt = backtest.evaluate(times, ret, p, (threshold,), fee_bps, 0.0, long_only, H)
        m["backtest"] = bt["rows"][0]
        m["curve"] = bt["curves"][str(threshold)]
        m["fee_sweep"] = bt["fee_sweep"][0]["net_by_fee"]
        overall[name] = m
    bh = backtest.evaluate(times, ret, np.full(len(ret), 0.5), (0.5,), horizon=H)["buy_hold"]
    res = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "params": {"horizon": H, "fee_bps": fee_bps, "rolling_years": rolling_years, "first_test": first_test,
                      "threshold": threshold, "long_only": long_only, "C": C, "end": end.strftime("%Y-%m-%d")},
           "folds": folds, "overall": overall, "buy_hold": bh}
    out = project / "evaluations"
    out.mkdir(exist_ok=True)
    (out / "walkforward.json").write_text(json.dumps(res, indent=2))
    return res


def logistic_predictions(project: Path, block: str = "validation", C: float = 0.01):
    """Reference model: logistic regression on the last candle, trained on the train block."""
    feats, samples = dataset.load(project)
    Xtr, ytr = dataset.windows(feats, samples, "train", 1)
    Xb, rows = dataset.windows_meta(feats, samples, block, 1, drop_dead=False)
    f = _fit(Xtr[:, -1, :], ytr, C)
    return rows, f(Xb[:, -1, :])
