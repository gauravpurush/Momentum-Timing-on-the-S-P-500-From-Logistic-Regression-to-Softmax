"""Features and forward-return targets (the paper's 8 momenta + 4 drawdowns)."""
from __future__ import annotations

import pandas as pd

MOM_WINDOWS = (30, 60, 90, 120, 180, 270, 300, 360)
DD_WINDOWS = (15, 60, 90, 120)


def build_features(close: pd.Series) -> pd.DataFrame:
    """12 price-only features, each computed from data up to and including day t.

    momentum_w = close_t / close_{t-w} - 1
    drawdown_w = close_t / max(close over last w days) - 1   (<= 0)
    """
    cols = {}
    for w in MOM_WINDOWS:
        cols[f"mom_{w}"] = close / close.shift(w) - 1.0
    for w in DD_WINDOWS:
        cols[f"dd_{w}"] = close / close.rolling(w).max() - 1.0
    return pd.DataFrame(cols)


def forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """Simple return from close_t to close_{t+H}. NaN for the last H rows.

    This is the quantity whose *range* the model predicts. A label at day t
    depends on prices through t+H, which is why training needs purging.
    """
    return close.shift(-horizon) / close - 1.0
