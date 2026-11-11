"""Nested walk-forward validation with purging and an embargo.

For each test block [t0, t1):
  * train region  = labelled samples i with  i + H + embargo < t0   (purge + embargo)
  * validation    = last `val_days` of the train region; the sub-training set stops
                    H + embargo days before validation starts (same purge rule)
  * hyper-parameters (degree, C) are picked on validation log-loss, re-tuned every
    `tune_every` blocks; the final model is then refit on the whole train region
  * the test block is predicted once and never used for any choice
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .features import forward_return
from .model import RangeSoftmaxModel


@dataclass
class WFConfig:
    horizon: int = 3
    n_bins: int = 5
    degrees: tuple = (1, 2, 3)
    Cs: tuple = (0.1, 1.0, 10.0)
    embargo: int = 5
    init_train_frac: float = 0.40  # paper trains on the first 40% of the data
    refit_days: int = 252  # test-block length == refit frequency
    val_days: int = 504
    tune_every: int = 5  # re-run the hyper-parameter search every N blocks
    min_train: int = 750
    max_iter: int = 300
    seed: int = 0
    _extra: dict = field(default_factory=dict, repr=False)


def _purged_train_idx(valid_idx: np.ndarray, boundary: int, horizon: int, embargo: int) -> np.ndarray:
    """Labelled samples whose label window (i..i+H) ends before `boundary`, minus the embargo."""
    return valid_idx[valid_idx + horizon + embargo < boundary]


def walk_forward(feat: pd.DataFrame, close: pd.Series, cfg: WFConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (predictions for every out-of-sample day, log of folds/choices)."""
    H = cfg.horizon
    X = feat.to_numpy(float)
    fwd = forward_return(close, H).to_numpy(float)
    n = len(feat)

    feat_ok = ~np.isnan(X).any(axis=1)
    valid_idx = np.where(feat_ok & ~np.isnan(fwd))[0]  # rows usable for training
    start = valid_idx[int(cfg.init_train_frac * len(valid_idx))]

    preds, folds = [], []
    best = None
    for k, t0 in enumerate(range(start, n, cfg.refit_days)):
        t1 = min(t0 + cfg.refit_days, n)
        train = _purged_train_idx(valid_idx, t0, H, cfg.embargo)
        if len(train) < cfg.min_train:
            continue

        # ---- tune (degree, C) on a validation window carved from the train region
        if best is None or k % cfg.tune_every == 0:
            v0 = train[max(len(train) - cfg.val_days, 0)]
            sub = _purged_train_idx(valid_idx, v0, H, cfg.embargo)
            val = train[train >= v0]
            best, best_ll = None, np.inf
            if len(sub) >= cfg.min_train // 2 and len(val) > 20:
                for deg, C in itertools.product(cfg.degrees, cfg.Cs):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = RangeSoftmaxModel(cfg.n_bins, deg, C, cfg.max_iter).fit(X[sub], fwd[sub])
                    p = m.predict_proba(X[val])
                    ll = log_loss(m.to_bins(fwd[val]), p, labels=list(range(m.k_)))
                    if ll < best_ll:
                        best_ll, best = ll, (deg, C)
            if best is None:  # not enough data to tune: fall back to a safe default
                best, best_ll = (1, 1.0), np.nan

        deg, C = best
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = RangeSoftmaxModel(cfg.n_bins, deg, C, cfg.max_iter).fit(X[train], fwd[train])

        rows = np.arange(t0, t1)
        rows = rows[feat_ok[rows]]
        out = model.predict_range(X[rows])
        out.index = close.index[rows]
        out["fwd"] = fwd[rows]
        out["y_true"] = np.where(np.isnan(fwd[rows]), -1, model.to_bins(np.nan_to_num(fwd[rows])))
        out["fold"] = k
        preds.append(out)
        folds.append(dict(fold=k, test_start=close.index[t0], test_end=close.index[t1 - 1],
                          n_train=len(train), train_last_idx=int(train[-1]), test_first_idx=t0,
                          degree=deg, C=C, val_logloss=best_ll, n_bins=model.k_))

    if not preds:
        raise RuntimeError("no folds produced; need more data or a smaller init_train_frac")
    return pd.concat(preds), pd.DataFrame(folds)
