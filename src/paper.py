"""Faithful replication of Beaudan & He (2019), SSRN 3325656: single-asset logistic-regression momentum.

Every choice below is taken from the paper (section numbers refer to it):

  * label (3.2.1)   y_t = 1 if p_t >= delta, p_t = (P_{t+H}/P_t)^(252/H) - 1, delta = 5%, H = 3
  * features (3.2.1) 8 momenta + 4 drawdowns, mean-normalised to zero mean, range within [-1, 1]
  * polynomials     cubic -> 454 terms + intercept = the paper's 455 features
  * cost (3.2.2)    J = (1/m) sum logloss + lambda/(2m) sum theta^2, lambda = 1  ->  sklearn C = 1/lambda = 1
  * decision        long-only: invest if the model predicts 1 (p >= 0.5), else cash.  One decision per
                    day at the close, traded at that close, no costs, no slippage.
  * training (3.2.3) first 40% of the data = initial training set; the window then slides forward
                    with a fixed length. Table 4 lists the seven training windows the paper ended up with.

Interpretations I had to make (the paper is not explicit):
  * "normalised to between -1 and +1 with zero mean": (x - mean) / (max - min), fit on training data.
  * a ~23-trading-day gap separates each training window from the test set that uses it (read off
    Table 4's dates). This acts as the purge, so no training label overlaps the test period.
  * `retrain="convergence"` is my reading of "annualised rate of decay of the test-set cost falls
    below a tolerance, checked every 50 days". The tolerance is ambiguous ("0.01 percent"), so it is a
    parameter; `retrain="paper"` replays the paper's actual dates and avoids the ambiguity.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

ANN = 252

# Table 4: (training start, training end, test-set start). Test set k runs until test set k+1 starts.
PAPER_SCHEDULE = [
    ("1927-12-30", "1964-06-30", "1964-08-03"),
    ("1936-09-10", "1973-03-21", "1973-04-24"),
    ("1945-02-02", "1981-07-15", "1981-08-17"),
    ("1953-07-07", "1989-11-02", "1989-12-06"),
    ("1961-02-15", "1997-06-04", "1997-07-08"),
    ("1968-12-24", "2005-03-08", "2005-04-11"),
    ("1977-05-20", "2013-08-09", "2013-09-12"),
]
PAPER_END = "2018-12-12"  # last date in the paper's sample

# Headline numbers reported by the paper (Tables 5 and 8), for side-by-side comparison.
PAPER_REF = {
    "Paper: logit long-only": {"CAGR": 0.086, "Sharpe": 0.54, "Vol": 0.14, "MaxDD": -0.45, "AvgDD": -0.078},
    "Paper: SPX buy&hold": {"CAGR": 0.0658, "Sharpe": 0.35, "Vol": 0.16, "MaxDD": -0.57, "AvgDD": -0.112},
}


@dataclass
class PaperConfig:
    horizon: int = 3
    delta: float = 0.05  # annualised profitability threshold
    degree: int = 3
    lam: float = 1.0  # paper's lambda
    init_frac: float = 0.40
    retrain: str = "paper"  # "paper" | "convergence" | "fixed"
    gap: int = 23  # trading days between end of training window and start of its test set
    check_days: int = 50  # convergence check interval
    tol: float = 0.01  # convergence tolerance (see module docstring)
    retrain_days: int = 252  # for retrain="fixed"
    max_iter: int = 1000
    extend_to_end: bool = False  # paper mode: keep going past 2018-12-12 to the end of the data


class MeanNormalizer(BaseEstimator, TransformerMixin):
    """(x - mean) / (max - min), fit on training data; test values are clipped to [-1, 1]."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = X.max(axis=0) - X.min(axis=0)
        self.mean_ = X.mean(axis=0)
        self.range_ = np.where(rng > 0, rng, 1.0)
        return self

    def transform(self, X):
        return np.clip((np.asarray(X, float) - self.mean_) / self.range_, -1.0, 1.0)


def annualised_forward(close: pd.Series, horizon: int) -> pd.Series:
    """p_t = (P_{t+H} / P_t)^(252/H) - 1  (footnote 6). NaN for the last H rows."""
    return (close.shift(-horizon) / close) ** (ANN / horizon) - 1.0


def make_labels(close: pd.Series, horizon: int, delta: float) -> tuple[pd.Series, pd.Series]:
    p = annualised_forward(close, horizon)
    y = (p >= delta).astype(float)
    y[p.isna()] = np.nan
    return p, y


def _fit(X: np.ndarray, y: np.ndarray, cfg: PaperConfig):
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("training window contains only one class; cannot fit")
    pipe = make_pipeline(
        MeanNormalizer(),
        PolynomialFeatures(cfg.degree, include_bias=False),
        LogisticRegression(C=1.0 / cfg.lam, max_iter=cfg.max_iter),  # lbfgs; intercept unpenalised
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    return pipe


def _logloss(prob: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _cost(pipe, X, y, lam, penalise) -> float:
    """The paper's J(theta); the penalty term uses the model's own training-set size."""
    j = _logloss(pipe.predict_proba(X)[:, 1], y)
    if penalise:
        j += lam / (2 * len(y)) * float((pipe[-1].coef_ ** 2).sum())
    return j


def run_paper(feat: pd.DataFrame, close: pd.Series, cfg: PaperConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward. Returns (daily predictions on every test date, one row per training window)."""
    H = cfg.horizon
    if cfg.gap <= H:
        raise ValueError("gap must exceed the horizon, otherwise training labels overlap the test period")
    X = feat.to_numpy(float)
    n = len(X)
    dates = close.index
    _, ylab = make_labels(close, H, cfg.delta)
    y = ylab.to_numpy(float)
    feat_ok = ~np.isnan(X).any(axis=1)
    valid = np.flatnonzero(feat_ok & ~np.isnan(y))  # rows usable as training examples

    chunks: list[pd.DataFrame] = []
    segs: list[dict] = []

    def predict_chunk(pipe, lo, hi, fold):
        rows = np.arange(lo, hi)
        rows = rows[feat_ok[rows]]
        if len(rows) == 0:
            return
        prob = pipe.predict_proba(X[rows])[:, 1]
        chunks.append(pd.DataFrame({"prob": prob, "pred": (prob >= 0.5).astype(int),
                                    "y": y[rows], "fold": fold}, index=dates[rows]))

    def new_fold(train_rows, test_lo):
        if len(train_rows) and train_rows.max() + H >= test_lo:
            raise AssertionError("training label window overlaps the test period")
        segs.append(dict(fold=len(segs), pipe=_fit(X[train_rows], y[train_rows], cfg),
                         train_rows=train_rows, test_lo=test_lo, test_hi=n))
        return segs[-1]["pipe"], segs[-1]["fold"]

    # ------------------------------------------------------------------ the paper's own dates
    if cfg.retrain == "paper":
        if dates[0] > pd.Timestamp("1928-01-15") or dates[-1] < pd.Timestamp(PAPER_SCHEDULE[-1][2]):
            raise ValueError("retrain='paper' needs SPX data covering 1927-12-30 to at least 2013-09; "
                             "use retrain='convergence' or 'fixed' for other samples or assets")
        starts = [int(dates.searchsorted(pd.Timestamp(s[2]))) for s in PAPER_SCHEDULE]
        stop = n if cfg.extend_to_end else int(dates.searchsorted(pd.Timestamp(PAPER_END), side="right"))
        for k, (ts, te, _) in enumerate(PAPER_SCHEDULE):
            lo = int(dates.searchsorted(pd.Timestamp(ts)))
            hi = int(dates.searchsorted(pd.Timestamp(te), side="right")) - 1
            t_lo = starts[k]
            t_hi = starts[k + 1] if k + 1 < len(starts) else stop
            pipe, f = new_fold(valid[(valid >= lo) & (valid <= hi)], t_lo)
            predict_chunk(pipe, t_lo, t_hi, f)
            segs[-1]["test_hi"] = t_hi

    # ------------------------------------------- sliding fixed-length window, dynamic retraining
    else:
        m = int(cfg.init_frac * len(valid))  # window length in rows (40% of the labelled data)
        if m < 100:
            raise ValueError("not enough data for the initial training set")

        def window(t):  # newest m usable rows that end `gap` days before the test set starts at t
            return valid[valid <= t - cfg.gap][-m:]

        t = int(valid[m - 1]) + cfg.gap
        if cfg.retrain == "fixed":
            while t < n:
                t2 = min(t + cfg.retrain_days, n)
                pipe, f = new_fold(window(t), t)
                predict_chunk(pipe, t, t2, f)
                segs[-1]["test_hi"] = t2
                t = t2
        elif cfg.retrain == "convergence":
            while t < n:
                pipe, f = new_fold(window(t), t)
                seg_lo, cur, j_prev = t, t, None
                nxt_start = n
                while cur < n:
                    nxt = min(cur + cfg.check_days, n)
                    predict_chunk(pipe, cur, nxt, f)
                    known = valid[(valid >= seg_lo) & (valid <= nxt - 1 - H)]  # labels knowable by `nxt`
                    if len(known) >= 20:
                        j = _logloss(pipe.predict_proba(X[known])[:, 1], y[known])
                        if j_prev is not None:
                            decay = (j_prev - j) / j_prev * (ANN / cfg.check_days)
                            if abs(decay) < cfg.tol and nxt < n:
                                nxt_start = nxt
                                break
                        j_prev = j
                    cur = nxt
                segs[-1]["test_hi"] = nxt_start
                t = nxt_start
        else:
            raise ValueError(f"unknown retrain mode {cfg.retrain!r}")

    preds = pd.concat(chunks)
    rows = []
    for s in segs:
        tr, pipe = s["train_rows"], s["pipe"]
        d = preds[(preds["fold"] == s["fold"]) & preds["y"].notna()]
        yy, pp = d["y"].to_numpy(), d["pred"].to_numpy()
        tp = ((pp == 1) & (yy == 1)).sum()
        prec = tp / max((pp == 1).sum(), 1)
        rec = tp / max((yy == 1).sum(), 1)
        rows.append(dict(
            fold=s["fold"], train_start=dates[tr[0]].date(), train_end=dates[tr[-1]].date(),
            test_start=dates[s["test_lo"]].date(), test_end=dates[min(s["test_hi"], n) - 1].date(),
            n_train=len(tr), n_test_days=s["test_hi"] - s["test_lo"],
            n_iter=int(np.max(pipe[-1].n_iter_)),  # == max_iter means the optimiser did NOT converge
            train_cost=_cost(pipe, X[tr], y[tr], cfg.lam, True),
            test_cost=_logloss(d["prob"].to_numpy(), yy) if len(d) else np.nan,
            train_precision=np.nan, test_precision=prec, test_recall=rec,
            test_F=2 * prec * rec / (prec + rec) if prec + rec > 0 else np.nan,
        ))
    return preds, pd.DataFrame(rows)


def positions_from_preds(preds: pd.DataFrame, long_short: bool = False) -> pd.Series:
    """Invest when the model says 1; otherwise cash (long-only) or short (long-short)."""
    off = -1.0 if long_short else 0.0
    return pd.Series(np.where(preds["pred"] == 1, 1.0, off), index=preds.index, name="pos")
