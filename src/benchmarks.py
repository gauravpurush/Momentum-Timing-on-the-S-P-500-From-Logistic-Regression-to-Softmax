"""Benchmarks and a random-timing control for the single-asset in/out strategies.

All position series follow the same convention as the strategy: a position decided with data up to and
including the close of day t earns close_t -> close_{t+1}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def buy_and_hold(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index, name="pos")


def ma_rule(close: pd.Series, index: pd.Index, window: int = 200) -> pd.Series:
    """Long when today's close is above its `window`-day average (uses only data up to today), else cash."""
    sma = close.rolling(window).mean()
    pos = (close > sma).astype(float).where(sma.notna(), 0.0)
    return pos.reindex(index).fillna(0.0).rename("pos")


def classic_dual_momentum(close: pd.Series, index: pd.Index, lookback: int = 252,
                          rebalance: int = 21, delta: float = 0.05) -> pd.Series:
    """The paper's base case: every `rebalance` days, invest if the trailing `lookback`-day return >= delta."""
    mom = close / close.shift(lookback) - 1.0
    sig = (mom >= delta).astype(float).where(mom.notna(), 0.0)
    held = sig.iloc[::rebalance].reindex(sig.index).ffill()  # decide on rebalance days only, hold in between
    return held.reindex(index).fillna(0.0).rename("pos")


def _stats(pos, asset, cash, cost_bps):
    invested = np.clip(pos, 0.0, None)
    turnover = np.abs(np.diff(pos, prepend=pos[0]))
    ret = pos * asset + (1 - invested) * cash - turnover * cost_bps / 1e4
    excess = ret - cash
    sd = excess.std(ddof=1)
    sharpe = excess.mean() / sd * np.sqrt(ANN) if sd > 0 else np.nan
    cagr = float(np.exp(np.log1p(ret).sum() * ANN / len(ret)) - 1.0)
    return sharpe, cagr


def random_timing_control(bt: pd.DataFrame, n: int = 1000, seed: int = 0, cost_bps: float = 0.0) -> dict:
    """Circularly shift the strategy's own position series by a random amount, n times.

    Each shifted series keeps exactly the same time invested, the same number of switches and the same
    holding-period lengths, but its timing is unrelated to what the market does next. If the real
    strategy cannot beat these, it has no timing skill; it is just holding less stock.
    `bt` is the DataFrame returned by run_backtest (needs pos, asset_ret, cash_ret).
    """
    rng = np.random.default_rng(seed)
    pos = bt["pos"].to_numpy(float)
    asset = bt["asset_ret"].to_numpy(float)
    cash = bt["cash_ret"].to_numpy(float)
    T = len(pos)
    lo, hi = (ANN, T - ANN) if T > 2 * ANN + 1 else (1, T - 1)  # keep shifts far from the identity
    sharpe_a, cagr_a = _stats(pos, asset, cash, cost_bps)
    rs, rc = np.empty(n), np.empty(n)
    for i in range(n):
        rs[i], rc[i] = _stats(np.roll(pos, int(rng.integers(lo, hi + 1))), asset, cash, cost_bps)
    return {
        "actual_sharpe": sharpe_a, "actual_cagr": cagr_a,
        "random_sharpe": rs, "random_cagr": rc,
        "p_sharpe": (1 + (rs >= sharpe_a).sum()) / (n + 1),  # share of random timings that do at least as well
        "p_cagr": (1 + (rc >= cagr_a).sum()) / (n + 1),
        "invested_share": float((pos > 0).mean()),
    }
