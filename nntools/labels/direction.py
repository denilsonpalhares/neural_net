"""Direction label: does the price `horizon` hours after candle t close above candle t?

For the sample at candle t (features known at its close):
    ret_next = log(close[t+H] / close[t])
    y        = 1 if ret_next > 0 else 0
    dead     = |ret_next| < dead_zone   (moves too small to mean anything)
Dead-zone samples are excluded from training but kept (flagged) for evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def direction(close: pd.Series, dead_zone: float, horizon: int = 1) -> pd.DataFrame:
    ret_next = np.log(close.shift(-horizon) / close)
    return pd.DataFrame({
        "ret_next": ret_next,
        "y": (ret_next > 0).astype("int8"),
        "dead": (ret_next.abs() < dead_zone),
    })
