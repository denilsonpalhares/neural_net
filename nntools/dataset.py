"""Build the model-ready dataset of a project and cache it in data/processed/.

Outputs (data/processed/):
    features.parquet  z-scored features for every hourly candle (float32)
    samples.parquet   one row per candle: label, flags, split, usable
    stats.json        per-feature stats, histograms, correlations, split counts
    norm.json         train mean/std used to normalise
Windows are NOT stored (48 x features x 60k rows is huge): `windows()` slices
them on the fly from features.parquet.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nntools.config import horizon_hours, load_config, raw_project
from nntools.data import binance
from nntools.features import indicators
from nntools.labels import direction
from nntools.splits import by_date

CLIP = 5.0          # z-scores are clipped to +-CLIP so 2020-21 outliers do not dominate
WARMUP = 400        # first candles are dropped: EMA200 has not converged yet
HIST_BINS = 25


def processed_dir(project: Path) -> Path:
    return Path(project) / "data" / "processed"


def build(project: Path) -> dict:
    project = Path(project)
    cfg = load_config(project)
    window = int(cfg["model"]["window"])
    groups = cfg["features"]["groups"]
    purge = int(cfg.get("purge_hours", window))
    H = horizon_hours(cfg)

    raw = binance.load(raw_project(project, cfg), cfg["symbol"], cfg["interval"])
    if raw.empty:
        raise RuntimeError("no raw data: run `python -m nntools.cli download <project>` first")
    raw = raw.set_index("open_time").sort_index()

    with np.errstate(divide="ignore", invalid="ignore"):
        feats, owner = indicators.compute(raw, groups)

    # --- continuity: a sample is clean only if its whole look-back has no hole
    step = pd.Timedelta(milliseconds=binance.INTERVAL_MS[cfg["interval"]])
    hole_before = raw.index.to_series().diff() != step
    hole_before.iloc[0] = True
    run_len = hole_before.cumsum().groupby(hole_before.cumsum()).cumcount() + 1
    need = indicators.LOOKBACK + window
    clean = (run_len >= need).to_numpy().copy()
    clean[:WARMUP] = False
    # the H candles after t must exist and be contiguous (no hole in (t, t+H])
    cs = np.concatenate([[0], hole_before.to_numpy().astype(int).cumsum()])      # cs[i] = holes in rows < i
    n = len(raw)
    ahead = np.zeros(n, dtype=bool)
    ahead[:n - H] = (cs[H + 1:n + 1] - cs[1:n - H + 1]) == 0
    next_ok = ahead

    # --- label + split
    lab = direction.direction(raw["close"], float(cfg["label"]["dead_zone"]), H)
    split = by_date.assign(raw.index, cfg["split"], purge)
    ok = clean & next_ok & feats.notna().all(axis=1).to_numpy()

    samples = pd.DataFrame({
        "y": lab["y"], "ret_next": lab["ret_next"], "dead": lab["dead"],
        "clean": clean, "split": split,
    }, index=raw.index)
    samples["usable"] = ok & (samples["split"] != "")

    # --- normalise with train statistics only
    train_rows = samples["usable"] & (samples["split"] == "train") & ~samples["dead"]
    mean, std = feats[train_rows].mean(), feats[train_rows].std().replace(0, 1.0)
    z = ((feats - mean) / std).clip(-CLIP, CLIP).astype("float32")

    out = processed_dir(project)
    out.mkdir(parents=True, exist_ok=True)
    z.to_parquet(out / "features.parquet")
    samples.to_parquet(out / "samples.parquet")
    (out / "norm.json").write_text(json.dumps({"mean": mean.to_dict(), "std": std.to_dict(), "clip": CLIP}, indent=2))

    stats = _stats(raw, feats, z, samples, owner, cfg, window, purge)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def _stats(raw, feats, z, samples, owner, cfg, window, purge) -> dict:
    blocks = {}
    for name in by_date.BLOCKS:
        s = samples[samples["split"] == name]
        u = s[s["usable"]]
        t = u[~u["dead"]]
        blocks[name] = {
            "candles": int(len(s)), "usable": int(len(u)), "dead_zone": int(u["dead"].sum()),
            "trainable": int(len(t)),
            "dropped_gaps": int((~s["clean"]).sum()),
            "up_rate": float(t["y"].mean()) if len(t) else None,
            "first": s.index.min().strftime("%Y-%m-%dT%H:%M:%SZ") if len(s) else None,
            "last": s.index.max().strftime("%Y-%m-%dT%H:%M:%SZ") if len(s) else None,
        }

    feature_stats = {}
    for col in feats.columns:
        item = {"group": owner[col], "nan_pct": float(feats[col].isna().mean() * 100),
                "raw_min": _f(feats[col].min()), "raw_max": _f(feats[col].max())}
        for name in ("train", "validation"):   # the test block is never inspected
            m = samples["usable"] & (samples["split"] == name) & ~samples["dead"]
            zz, yy = z.loc[m, col], samples.loc[m, "y"]
            item[f"corr_{name}"] = _f(zz.corr(yy.astype(float))) if len(zz) > 10 else None
        m = samples["usable"] & (samples["split"] == "train") & ~samples["dead"]
        item["raw_mean"], item["raw_std"] = _f(feats.loc[m, col].mean()), _f(feats.loc[m, col].std())
        hist, _ = np.histogram(z.loc[m, col].dropna(), bins=HIST_BINS, range=(-CLIP, CLIP))
        item["hist"] = hist.tolist()
        feature_stats[col] = item

    return {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": window, "purge_hours": purge, "dead_zone": cfg["label"]["dead_zone"], "horizon": horizon_hours(cfg),
        "groups": cfg["features"]["groups"], "n_features": int(feats.shape[1]),
        "blocks": blocks, "features": feature_stats,
    }


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


# ---------------------------------------------------------------- consumers
def load(project: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = processed_dir(project)
    return pd.read_parquet(d / "features.parquet"), pd.read_parquet(d / "samples.parquet")


def windows(features: pd.DataFrame, samples: pd.DataFrame, block: str, window: int,
            drop_dead: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """X: (N, window, n_features) float32, y: (N,) for one block ('train'|'validation'|'test')."""
    m = samples["usable"] & (samples["split"] == block)
    if drop_dead:
        m &= ~samples["dead"]
    pos = np.flatnonzero(m.to_numpy())
    arr = features.to_numpy(dtype="float32")
    X = np.stack([arr[p - window + 1:p + 1] for p in pos]) if len(pos) else np.empty((0, window, arr.shape[1]), "float32")
    return X, samples["y"].to_numpy()[pos]


def windows_meta(features: pd.DataFrame, samples: pd.DataFrame, block: str, window: int,
                 drop_dead: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """Like `windows` but returns the matching sample rows (time index, y, ret_next, dead) instead of y."""
    m = samples["usable"] & (samples["split"] == block)
    if drop_dead:
        m &= ~samples["dead"]
    pos = np.flatnonzero(m.to_numpy())
    arr = features.to_numpy(dtype="float32")
    X = np.stack([arr[p - window + 1:p + 1] for p in pos]) if len(pos) else np.empty((0, window, arr.shape[1]), "float32")
    return X, samples.iloc[pos]
