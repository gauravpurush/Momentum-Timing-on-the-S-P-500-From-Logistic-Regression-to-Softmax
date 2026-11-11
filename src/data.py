"""Data layer: SPX prices, cash rate, and a synthetic generator for offline testing.

Raw files go in data/raw/ and are never re-pulled once cached (Yahoo revises
history, so re-downloading mid-project breaks reproducibility).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_spx(start: str = "1927-12-30", cache: Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Daily SPX Open/High/Low/Close from Yahoo (^GSPC), price-only (no dividends).

    Cached to data/raw/spx_yahoo.csv with a checksum file next to it.
    NOTE: Yahoo's oldest history (pre ~1962) may only have Close; check Open.
    """
    cache = Path(cache) if cache else RAW_DIR / "spx_yahoo.csv"
    if cache.exists() and not refresh:
        sha = cache.with_suffix(".sha256")
        if sha.exists() and sha.read_text().strip() != _sha256(cache):
            raise RuntimeError(f"{cache} no longer matches its saved checksum; the raw file was modified. "
                               "Restore it, or delete both files to re-download.")
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf  # imported lazily so offline tests don't need it

    df = yf.download("^GSPC", start=start, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna(subset=["Close"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    cache.with_suffix(".sha256").write_text(_sha256(cache))
    return df


def load_cash_rate(index: pd.DatetimeIndex, fallback_annual: float = 0.02) -> pd.Series:
    """Annualised 3-month T-bill rate (FRED DTB3, as a decimal), aligned to `index`.

    Falls back to a constant if FRED is unreachable. Dates before the series
    starts (1954) are filled with 0.0.
    """
    cache = RAW_DIR / "dtb3_fred.csv"
    try:
        if cache.exists():
            s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
            s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
            cache.parent.mkdir(parents=True, exist_ok=True)
            s.to_csv(cache)
        s = pd.to_numeric(s, errors="coerce") / 100.0
        return s.reindex(index.union(s.index)).ffill().reindex(index).fillna(0.0)
    except Exception as exc:  # noqa: BLE001
        print(f"[data] FRED unavailable ({exc!s:.60}); using constant cash rate {fallback_annual:.2%}")
        return pd.Series(fallback_annual, index=index, name="cash")


def synthetic_spx(n: int = 6000, seed: int = 0, start: str = "1990-01-01") -> pd.DataFrame:
    """Fake index with volatility regimes and weak momentum, for offline testing ONLY."""
    rng = np.random.default_rng(seed)
    vol = np.empty(n)
    v = 0.01
    for t in range(n):  # slowly mean-reverting log-volatility
        v = np.exp(0.98 * np.log(v) + 0.02 * np.log(0.009) + 0.05 * rng.normal())
        vol[t] = v
    ret = np.empty(n)
    prev = 0.0
    for t in range(n):
        ret[t] = 0.0003 + 0.04 * prev + vol[t] * rng.normal()  # weak autocorrelation
        prev = ret[t]
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.002, n))  # small overnight gap
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.002,
                         "Low": np.minimum(open_, close) * 0.998, "Close": close}, index=idx)
