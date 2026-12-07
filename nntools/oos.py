"""Out-of-sample probabilities P(up) for every hour, ready for a downstream model.

Walk-forward: the probability of an hour in quarter Q comes from a model fitted only on data
that ended before Q (expanding window). Nothing in it has seen that hour or its future, so a
second model can learn from these numbers without inheriting in-sample over-confidence.

p_raw  = the logistic model's probability
p_cal  = p_raw recalibrated (Platt) using ONLY the out-of-sample predictions of earlier quarters
         (needs `min_calib` labelled hours first; before that p_cal = p_raw)
Hours at the very end have no label yet (y is NaN) but still get a probability: that is the
live prediction.  The test block (2026) is only included with include_test=True.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from nntools import dataset
from nntools.calibration import Platt, ece, reliability, slope_intercept
from nntools.config import horizon_hours, load_config
from nntools.walkforward import _fit

MIN_CALIB = 4000


def predictions_path(project: Path) -> Path:
    return Path(project) / "data" / "predictions" / "p_up.parquet"


def export(project: Path, first_test: str = "2021-01-01", C: float = 0.01, include_test: bool = False,
           min_calib: int = MIN_CALIB) -> dict:
    project = Path(project)
    cfg = load_config(project)
    H = horizon_hours(cfg)
    purge = pd.Timedelta(hours=H + 1)
    feats, samples = dataset.load(project)
    t = samples.index
    X = feats.to_numpy(dtype="float64")
    has_feat = samples["clean"].to_numpy() & feats.notna().all(axis=1).to_numpy()     # a prediction can be made
    end = (t.max() + pd.Timedelta(hours=1)) if include_test else \
        pd.Timestamp(str(cfg["split"]["validation"][1]), tz="UTC") + pd.Timedelta(days=1)
    in_scope = (t < end) & ((samples["split"] != "test").to_numpy() | include_test)
    labelled = samples["usable"].to_numpy() & in_scope
    train_ok = labelled & ~samples["dead"].to_numpy()
    y = samples["y"].to_numpy()

    t0 = pd.Timestamp(first_test, tz="UTC")
    starts = list(pd.date_range(t0, end, freq="QS", tz="UTC"))
    bounds = list(zip(starts[:-1], starts[1:])) + ([(starts[-1], end)] if starts and starts[-1] < end else [])
    rows, hist_y, hist_p = [], [], []
    for qs, qe in bounds:
        te = np.flatnonzero(has_feat & (t >= qs) & (t < qe))
        tr = train_ok & (t < qs - purge)
        if len(te) == 0 or tr.sum() < 1000:
            continue
        p_raw = _fit(X[tr], y[tr], C)(X[te])
        calib = Platt().fit(np.concatenate(hist_y), np.concatenate(hist_p)) \
            if sum(map(len, hist_y)) >= min_calib else None
        p_cal = calib.predict(p_raw) if calib else p_raw
        rows.append(pd.DataFrame({"p_raw": p_raw, "p_cal": p_cal, "fold": qs.strftime("%Y-%m-%d"),
                                  "calibrated": calib is not None}, index=t[te]))
        # this quarter's labelled hours become calibration data for later quarters (their labels are known by then)
        lab = labelled[te] & (t[te] < qe - purge)
        hist_y.append(y[te][lab])
        hist_p.append(p_raw[lab])

    out = pd.concat(rows)
    out["y"] = np.where(labelled[t.get_indexer(out.index)], y[t.get_indexer(out.index)], np.nan)
    out["ret_next"] = samples["ret_next"].reindex(out.index).where(out["y"].notna())
    out["dead"] = samples["dead"].reindex(out.index)
    path = predictions_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)

    metrics = _metrics(out, cfg, first_test, include_test, C)
    (path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def _score(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    slope, icpt = slope_intercept(y, p)
    return {"n": int(len(y)), "log_loss": float(log_loss(y, p)), "log_loss_const": float(log_loss(y, np.full_like(p, y.mean()))),
            "auc": float(roc_auc_score(y, p)), "ece": ece(y, p), "slope": slope, "intercept": icpt,
            "acc": float(((p >= 0.5) == y).mean()), "up_rate": float(y.mean()), "reliability": reliability(y, p)}


def _metrics(out: pd.DataFrame, cfg: dict, first_test: str, include_test: bool, C: float) -> dict:
    lab = out[out["y"].notna()]
    cal_part = lab[lab["calibrated"]]                       # hours where recalibration was already active
    res = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "params": {"first_test": first_test, "include_test": include_test, "C": C, "horizon": horizon_hours(cfg)},
           "first": out.index.min().strftime("%Y-%m-%dT%H:%M:%SZ"), "last": out.index.max().strftime("%Y-%m-%dT%H:%M:%SZ"),
           "hours": int(len(out)), "labelled": int(len(lab)), "calibrated_from": cal_part.index.min().strftime("%Y-%m-%d") if len(cal_part) else None,
           "all_hours": {}, "calibrated_hours": {}, "by_year": {}}
    # headline: every labelled hour (dead zone included, like a consumer would see them)
    y = lab["y"].to_numpy()
    res["all_hours"] = {"raw": _score(y, lab["p_raw"].to_numpy()), "cal": _score(y, lab["p_cal"].to_numpy())}
    if len(cal_part) > 500:
        yc = cal_part["y"].to_numpy()
        res["calibrated_hours"] = {"raw": _score(yc, cal_part["p_raw"].to_numpy()), "cal": _score(yc, cal_part["p_cal"].to_numpy())}
    for yr, g in lab.groupby(lab.index.year):
        if len(g) > 500:
            yy = g["y"].to_numpy()
            res["by_year"][int(yr)] = {"raw": {k: v for k, v in _score(yy, g["p_raw"].to_numpy()).items() if k != "reliability"},
                                       "cal": {k: v for k, v in _score(yy, g["p_cal"].to_numpy()).items() if k != "reliability"}}
    return res
