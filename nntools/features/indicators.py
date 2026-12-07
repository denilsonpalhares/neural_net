"""Feature groups computed from hourly OHLCV candles.

Every feature is stationary and relative (returns, ratios, distances): no raw
prices, so the model cannot learn "which era" it is looking at. Each group is a
function  DataFrame(open, high, low, close, volume, trades, taker_buy_base) -> DataFrame
registered by name, so a project turns groups on/off from its config.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS: dict[str, callable] = {}


def group(name: str):
    def deco(fn):
        GROUPS[name] = fn
        return fn
    return deco


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


@group("returns")
def returns(df: pd.DataFrame) -> pd.DataFrame:
    lc = np.log(df["close"])
    spans = {"ret_1h": 1, "ret_2h": 2, "ret_4h": 4, "ret_12h": 12, "ret_24h": 24, "ret_7d": 168}
    return pd.DataFrame({k: lc.diff(n) for k, n in spans.items()})


@group("flow")
def flow(df: pd.DataFrame) -> pd.DataFrame:
    # share of volume bought by aggressive takers, centred on 0
    out = {"tbr": df["taker_buy_base"] / df["volume"] - 0.5}
    for n in (6, 24):
        out[f"tbr_ma{n}"] = df["taker_buy_base"].rolling(n).sum() / df["volume"].rolling(n).sum() - 0.5
    return pd.DataFrame(out)


@group("volatility")
def volatility(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    r1 = np.log(c).diff()
    return pd.DataFrame({
        "atr_rel": tr.rolling(14).mean() / c,
        "rv_6h": r1.rolling(6).std(),
        "rv_24h": r1.rolling(24).std(),
        "bb_width": 4 * c.rolling(20).std() / c.rolling(20).mean(),
        "hl_range": (h - l) / c,
    })


@group("volume")
def volume(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col, label in (("volume", "vol"), ("trades", "trades")):
        s = df[col].astype("float64")
        for n, tag in ((24, "24h"), (168, "7d")):
            out[f"{label}_rel_{tag}"] = np.log(s / s.rolling(n).mean())
    return pd.DataFrame(out)


@group("trend")
def trend(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    out = {f"ema_dist_{n}": c / _ema(c, n) - 1 for n in (9, 21, 50, 200)}
    macd = _ema(c, 12) - _ema(c, 26)
    out["macd"] = macd / c
    out["macd_hist"] = (macd - _ema(macd, 9)) / c
    return pd.DataFrame(out)


@group("momentum")
def momentum(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + up / dn)
    lo, hi = df["low"].rolling(14).min(), df["high"].rolling(14).max()
    return pd.DataFrame({
        "rsi_14": (rsi.fillna(100) - 50) / 50,
        "stoch_k": (c - lo) / (hi - lo) - 0.5,
    })


@group("candle")
def candle(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)
    out = pd.DataFrame({
        "body": (c - o) / rng,
        "upper_wick": (h - np.maximum(o, c)) / rng,
        "lower_wick": (np.minimum(o, c) - l) / rng,
        "close_pos": (c - l) / rng - 0.5,
    })
    return out.fillna(0.0)


@group("calendar")
def calendar(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    hour = idx.hour + idx.minute / 60
    dow = idx.dayofweek
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
    }, index=idx)


@group("structure")
def structure(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    out = {}
    for n, tag in ((24, "24h"), (168, "7d")):
        out[f"dist_high_{tag}"] = c / df["high"].rolling(n).max() - 1
        out[f"dist_low_{tag}"] = c / df["low"].rolling(n).min() - 1
    return pd.DataFrame(out)


# longest look-back (in candles) any feature needs; samples must have this much
# contiguous history so no indicator is computed across a hole in the data
LOOKBACK = 168


def compute(df: pd.DataFrame, groups: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Returns (features, {feature_name: group}). `df` is indexed by open_time."""
    parts, owner = [], {}
    for g in groups:
        if g not in GROUPS:
            raise KeyError(f"unknown feature group '{g}'. available: {sorted(GROUPS)}")
        part = GROUPS[g](df)
        part.index = df.index
        parts.append(part)
        owner.update({c: g for c in part.columns})
    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan), owner
