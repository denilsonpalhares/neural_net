"""Split samples into train / validation / test by calendar dates (UTC, inclusive)."""
from __future__ import annotations

import pandas as pd

BLOCKS = ("train", "validation", "test")


def assign(times: pd.DatetimeIndex, split: dict, purge_hours: int = 0) -> pd.Series:
    """Label each timestamp with its block ('' if outside all blocks).

    The first `purge_hours` of validation and test are dropped ('' too), so the
    input windows of those blocks never overlap samples from the block before.
    """
    out = pd.Series("", index=times, dtype="object")
    for name in BLOCKS:
        if name not in split:
            continue
        a, b = split[name]
        start = pd.Timestamp(str(a), tz="UTC")
        end = pd.Timestamp(str(b), tz="UTC") + pd.Timedelta(days=1) if b else times.max() + pd.Timedelta(hours=1)
        if name != "train":
            start += pd.Timedelta(hours=purge_hours)
        out[(times >= start) & (times < end)] = name
    return out
