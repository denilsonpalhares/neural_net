"""Binance spot klines downloader with incremental updates.

Raw data layout (inside a project):
    data/raw/binance/<SYMBOL>/<interval>/<year>.parquet
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

API = "https://api.binance.com/api/v3/klines"
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "_ignore",
]
INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}


def _ms(date: str) -> int:
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _fetch(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[list] = []
    cursor = start_ms
    step = INTERVAL_MS[interval]
    while cursor < end_ms:
        for attempt in range(5):
            try:
                r = requests.get(API, params={
                    "symbol": symbol, "interval": interval,
                    "startTime": cursor, "endTime": end_ms, "limit": 1000,
                }, timeout=30)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + step
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=COLUMNS).drop(columns="_ignore")
    if df.empty:
        return df
    for c in ["open", "high", "low", "close", "volume", "quote_volume",
              "taker_buy_base", "taker_buy_quote"]:
        df[c] = df[c].astype("float64")
    df["trades"] = df["trades"].astype("int64")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


def raw_dir(project: Path, symbol: str, interval: str) -> Path:
    return project / "data" / "raw" / "binance" / symbol / interval


def load(project: Path, symbol: str, interval: str) -> pd.DataFrame:
    files = sorted(raw_dir(project, symbol, interval).glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=COLUMNS[:-1])
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def check_quality(df: pd.DataFrame, interval: str) -> dict:
    if df.empty:
        return {"rows": 0, "gaps": [], "duplicates": 0}
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    t = df["open_time"]
    diffs = t.diff()
    gaps = [{"after": str(t[i - 1]), "missing": int(d / step) - 1}
            for i, d in diffs[diffs > step].items()]
    return {"rows": len(df), "gaps": gaps, "duplicates": int(t.duplicated().sum())}


def update(project: Path, symbol: str, interval: str, start: str) -> dict:
    """Download missing candles (only closed ones) and write one parquet per year."""
    out = raw_dir(project, symbol, interval)
    out.mkdir(parents=True, exist_ok=True)
    existing = load(project, symbol, interval)
    step = INTERVAL_MS[interval]
    start_ms = (int(existing["open_time"].max().timestamp() * 1000) + step
                if len(existing) else _ms(start))
    now_ms = int(time.time() * 1000)
    end_ms = now_ms - (now_ms % step) - 1  # last fully closed candle
    new = _fetch(symbol, interval, start_ms, end_ms) if start_ms < end_ms else pd.DataFrame()

    if len(new) and len(existing):
        df = pd.concat([existing, new], ignore_index=True)
    else:
        df = new if len(new) else existing
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    for year, part in df.groupby(df["open_time"].dt.year):
        part.to_parquet(out / f"{year}.parquet", index=False)

    quality = check_quality(df, interval)
    manifest = {
        "source": "binance", "symbol": symbol, "interval": interval,
        "first": str(df["open_time"].min()) if len(df) else None,
        "last": str(df["open_time"].max()) if len(df) else None,
        "rows": quality["rows"], "duplicates": quality["duplicates"],
        "gaps": quality["gaps"],
        "downloaded_new": int(len(new)),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (project / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
