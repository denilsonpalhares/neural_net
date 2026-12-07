"""Backtest of a probability signal on hourly candles, with trading costs.

At candle t the model gives p = P(up over the next H hours). Position held for those H hours:
    +1 (long) if p >= threshold,  -1 (short) if p <= 1 - threshold  (0 if long_only),  else 0 (flat).
Decisions are taken every H hours (non-overlapping). Because the clock offset matters, the
backtest is run for every offset 0..H-1 (e.g. 00:00, 04:00, ... vs 01:00, 05:00, ...) and the
metrics are averaged: one single path would be mostly luck for H=24 (365 decisions a year).
Per decision:  gross = pos * (exp(ret) - 1);  cost = (fee + slippage) * |pos - previous pos|  (per side)
               net = gross - cost;  equity compounds net, all-in, no leverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 8760
FEE_GRID = (0, 2, 4, 7.5, 10)


def positions(p: np.ndarray, threshold: float, long_only: bool = False) -> np.ndarray:
    pos = np.where(p >= threshold, 1.0, 0.0)
    if not long_only:
        pos = np.where(p <= 1 - threshold, -1.0, pos)
    return pos


def _turnover(pos: np.ndarray, times: pd.DatetimeIndex, step: int) -> np.ndarray:
    prev = np.concatenate([[0.0], pos[:-1]])
    contiguous = np.concatenate([[False], np.diff(times.values) == np.timedelta64(step, "h")])
    return np.abs(pos - np.where(contiguous, prev, 0.0))      # a hole in the data closes the position


def _single(times, ret, p, threshold, fee_bps, slip_bps, long_only, step) -> dict:
    pos = positions(p, threshold, long_only)
    gross = pos * np.expm1(ret)
    turn = _turnover(pos, times, step)
    net = gross - (fee_bps + slip_bps) / 1e4 * turn
    equity = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    sd = net.std()
    return {"pos": pos, "gross": gross, "turn": turn, "equity": equity,
            "dd": float(((equity - peak) / peak).min()),
            "sharpe": float(net.mean() / sd * np.sqrt(HOURS_PER_YEAR / step)) if sd > 0 else None}


def run(times: pd.DatetimeIndex, ret_next: np.ndarray, p: np.ndarray, threshold: float,
        fee_bps: float = 10.0, slippage_bps: float = 0.0, long_only: bool = False,
        horizon: int = 1, fee_grid=FEE_GRID) -> dict:
    parts = []
    for o in range(horizon):
        m = (times.hour % horizon) == o
        if m.sum() > 1:
            parts.append(_single(times[m], ret_next[m], p[m], threshold, fee_bps, slippage_bps, long_only, horizon) | {"t": times[m]})
    gross_all, turn_all = np.concatenate([x["gross"] for x in parts]), np.concatenate([x["turn"] for x in parts])
    pos_all = np.concatenate([x["pos"] for x in parts])
    active = pos_all != 0
    sharpes = [x["sharpe"] for x in parts if x["sharpe"] is not None]
    mean = lambda f: float(np.mean([f(x) for x in parts]))
    net_for = lambda fee: float(np.mean([np.prod(1 + x["gross"] - fee / 1e4 * x["turn"]) - 1 for x in parts]))
    first = parts[0]
    return {
        "threshold": threshold, "horizon": horizon, "n_decisions": int(len(first["pos"])),
        "time_in_market": float(active.mean()),
        "position_changes": mean(lambda x: (x["turn"] > 0).sum()),
        "hit_rate": float((gross_all[active] > 0).mean()) if active.any() else None,
        "gross_return": mean(lambda x: np.prod(1 + x["gross"]) - 1),
        "net_return": mean(lambda x: x["equity"][-1] - 1),
        "net_return_min": float(min(x["equity"][-1] - 1 for x in parts)),
        "net_return_max": float(max(x["equity"][-1] - 1 for x in parts)),
        "max_drawdown": mean(lambda x: x["dd"]),
        "sharpe": float(np.mean(sharpes)) if sharpes else None,
        # fee per side (bps) at which the net result would be about zero (pooled over offsets)
        "breakeven_bps": float(gross_all.sum() / turn_all.sum() * 1e4) if turn_all.sum() > 0 else None,
        "net_by_fee": {str(f): net_for(f) for f in fee_grid},
        "_curve": (first["t"], first["equity"]),
    }


def daily_curve(times: pd.DatetimeIndex, equity: np.ndarray) -> dict:
    s = pd.Series(equity, index=times).resample("1D").last().dropna()
    return {"t": [t.strftime("%Y-%m-%d") for t in s.index], "v": [round(float(v), 5) for v in s.values]}


def evaluate(times, ret_next, p, thresholds=(0.5, 0.52, 0.55, 0.6), fee_bps=10.0, slippage_bps=0.0,
             long_only=False, horizon=1, fee_grid=FEE_GRID) -> dict:
    """Backtest for several thresholds + buy&hold + net return as a function of the fee."""
    rows, curves, sweep = [], {}, []
    for t in thresholds:
        r = run(times, ret_next, p, t, fee_bps, slippage_bps, long_only, horizon, fee_grid)
        ct, ce = r.pop("_curve")
        curves[str(t)] = daily_curve(ct, ce)
        sweep.append({"threshold": t, "net_by_fee": r.pop("net_by_fee")})
        rows.append(r)
    m = (times.hour % horizon) == 0
    bh = np.cumprod(1 + np.expm1(ret_next[m]))
    return {"params": {"fee_bps": fee_bps, "slippage_bps": slippage_bps, "long_only": long_only, "horizon": horizon},
            "rows": rows, "curves": curves, "fee_sweep": sweep,
            "buy_hold": {"return": float(bh[-1] - 1), "curve": daily_curve(times[m], bh)}}
