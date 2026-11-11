"""Turn range predictions into positions, simulate trading, and score it."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def make_positions(preds: pd.DataFrame, horizon: int, mode: str = "binary",
                   thr_annual: float = 0.05, allow_short: bool = False) -> pd.Series:
    """Map the predicted range to a position in [-1, 1] (or [0, 1] if long-only).

    thr_annual is the paper's delta: the H-day expected return must beat a 5%/yr pace.
      binary : in (1) if expected return > threshold, else out (0) or short (-1)
      scaled : position proportional to (exp_ret - threshold) / expanding std of exp_ret,
               clipped; the scale only uses past/present predictions (causal)
    """
    thr = (1 + thr_annual) ** (horizon / ANN) - 1
    e = preds["exp_ret"]
    floor = -1.0 if allow_short else 0.0
    if mode == "binary":
        pos = pd.Series(np.where(e > thr, 1.0, floor), index=preds.index)
    elif mode == "scaled":
        scale = e.expanding(min_periods=60).std().replace(0, np.nan)
        pos = ((e - thr) / scale).clip(lower=floor, upper=1.0).fillna(0.0)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return pos.rename("pos")


def run_backtest(ohlc: pd.DataFrame, pos: pd.Series, cash_annual: pd.Series,
                 exec_mode: str = "close", cost_bps: float = 0.0) -> pd.DataFrame:
    """Daily strategy returns.

    exec_mode='close': decide at close t, trade at close t, earn close_t -> close_{t+1}
                       (the paper's assumption; optimistic).
    exec_mode='open' : decide at close t, trade at open t+1, earn open_{t+1} -> open_{t+2}
                       (realistic; needs genuine Open prices).
    Idle capital earns the T-bill rate; costs are bps of traded notional.
    """
    close, op = ohlc["Close"], ohlc["Open"]
    asset = close.shift(-1) / close - 1 if exec_mode == "close" else op.shift(-2) / op.shift(-1) - 1
    asset = asset.reindex(pos.index)
    cash = ((1 + cash_annual.reindex(pos.index).ffill().fillna(0.0)) ** (1 / ANN) - 1)
    invested = pos.clip(lower=0.0)
    gross = pos * asset + (1 - invested) * cash
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    cost = turnover * cost_bps / 1e4
    df = pd.DataFrame({"pos": pos, "asset_ret": asset, "cash_ret": cash,
                       "gross": gross, "cost": cost, "net": gross - cost})
    return df.dropna(subset=["asset_ret"])


def metrics(ret: pd.Series, cash: pd.Series, pos: pd.Series | None = None) -> pd.Series:
    eq = (1 + ret).cumprod()
    years = len(ret) / ANN
    excess = ret - cash
    down = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(ANN)
    dd = eq / eq.cummax() - 1
    out = {
        "CAGR": eq.iloc[-1] ** (1 / years) - 1,
        "Vol": ret.std() * np.sqrt(ANN),
        "Sharpe": excess.mean() / excess.std() * np.sqrt(ANN) if excess.std() > 0 else np.nan,
        "Sortino": excess.mean() * ANN / down if down > 0 else np.nan,
        "MaxDD": dd.min(),
        "AvgDD": dd.mean(),
    }
    if pos is not None:
        out["TimeInvested"] = (pos.abs() > 0).mean()
        out["Turnover/yr"] = pos.diff().abs().fillna(abs(pos.iloc[0])).sum() / years
    return pd.Series(out)


def forecast_quality(preds: pd.DataFrame, n_bins: int) -> pd.Series:
    """How good is the *range* forecast, independent of any trading rule?"""
    d = preds[preds["y_true"] >= 0]
    pcols = [c for c in d.columns if c.startswith("p_bin")]
    p = np.clip(d[pcols].to_numpy(), 1e-12, 1.0)
    ll = -np.log(p[np.arange(len(d)), d["y_true"].to_numpy()]).mean()
    return pd.Series({
        "OOS log-loss": ll,
        "Uniform baseline log(K)": np.log(len(pcols)),
        "Skill (1 - ll/log K)": 1 - ll / np.log(len(pcols)),
        "80% range coverage": ((d["fwd"] >= d["q_lo"]) & (d["fwd"] <= d["q_hi"])).mean(),
        "Corr(exp_ret, realised)": d["exp_ret"].corr(d["fwd"]),
        "Hit rate (sign)": ((d["exp_ret"] > 0) == (d["fwd"] > 0)).mean(),
    })
