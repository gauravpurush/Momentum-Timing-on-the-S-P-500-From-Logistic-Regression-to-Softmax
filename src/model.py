"""Softmax (multinomial logistic) model that predicts a *range* of H-day returns.

Pipeline: scale to [-1, 1] -> polynomial features -> multinomial logistic regression.
The scaler, polynomial expansion and bins are all fit on training data only.

Regularisation note: the paper minimises  mean(loss) + lambda/(2m) * ||theta||^2,
which equals  sum(loss) + (lambda/2) * ||theta||^2.  sklearn minimises
C * sum(loss) + 0.5 * ||w||^2, so  C = 1 / lambda  (paper's lambda = 1  ->  C = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)  # subtract max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def prob_quantile(p: np.ndarray, edges: np.ndarray, q: float) -> np.ndarray:
    """q-quantile of the predicted distribution, interpolating linearly inside each bin."""
    n, k = p.shape
    cum = np.cumsum(p, axis=1)
    j = np.minimum((cum < q).sum(axis=1), k - 1)  # first bin whose cumulative prob >= q
    rows = np.arange(n)
    prev = np.where(j > 0, cum[rows, np.maximum(j - 1, 0)], 0.0)
    pj = np.maximum(p[rows, j], 1e-12)
    frac = np.clip((q - prev) / pj, 0.0, 1.0)
    return edges[j] + frac * (edges[j + 1] - edges[j])


class RangeSoftmaxModel:
    """Predict P(H-day return falls in bin k) for k = 0..n_bins-1.

    Bins are quantile-based on the *training* forward returns, so each bin holds
    ~1/n_bins of training days and the 'climatological' baseline is uniform
    (log-loss = log(n_bins)). Beating that baseline is real predictive skill.
    """

    def __init__(self, n_bins: int = 5, degree: int = 3, C: float = 1.0, max_iter: int = 300):
        if n_bins < 3:
            raise ValueError("use n_bins >= 3 (softmax over 2 classes is just the sigmoid)")
        self.n_bins, self.degree, self.C, self.max_iter = n_bins, degree, C, max_iter

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, fwd: np.ndarray) -> "RangeSoftmaxModel":
        qs = np.linspace(0, 1, self.n_bins + 1)
        self.inner_ = np.unique(np.quantile(fwd, qs[1:-1]))  # interior bin edges
        lo, hi = np.quantile(fwd, [0.005, 0.995])
        self.edges_ = np.concatenate([[lo], self.inner_, [hi]])
        self.k_ = len(self.edges_) - 1  # == n_bins unless ties collapsed an edge
        y = self.to_bins(fwd)

        mids = 0.5 * (self.edges_[:-1] + self.edges_[1:])
        self.bin_means_ = np.array([fwd[y == k].mean() if (y == k).any() else mids[k] for k in range(self.k_)])

        self.pipe_ = make_pipeline(
            MinMaxScaler(feature_range=(-1, 1), clip=True),  # clip: later crashes can leave the training range
            PolynomialFeatures(self.degree, include_bias=False),
            LogisticRegression(C=self.C, max_iter=self.max_iter),  # lbfgs => multinomial softmax
        )
        self.pipe_.fit(X, y)
        self.classes_ = self.pipe_[-1].classes_
        return self

    def to_bins(self, fwd: np.ndarray) -> np.ndarray:
        return np.digitize(fwd, self.inner_)

    # -------------------------------------------------------------- predict
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.pipe_.predict_proba(X)
        full = np.zeros((len(X), self.k_))
        full[:, self.classes_] = p
        return full

    def softmax_probs(self, X: np.ndarray) -> np.ndarray:
        """Explicit softmax over the linear scores; matches predict_proba (used in tests)."""
        z = self.pipe_[:-1].transform(X)
        logits = self.pipe_[-1].decision_function(z)
        p = softmax(logits)
        full = np.zeros((len(X), self.k_))
        full[:, self.classes_] = p
        return full

    def predict_range(self, X: np.ndarray, lo_q: float = 0.10, hi_q: float = 0.90) -> pd.DataFrame:
        """Full distribution plus summary: expected return, P(up), and an 80% range."""
        p = self.predict_proba(X)
        out = pd.DataFrame(p, columns=[f"p_bin{k}" for k in range(self.k_)])
        out["exp_ret"] = p @ self.bin_means_
        out["p_up"] = p[:, self.bin_means_ > 0].sum(axis=1)
        out["q_lo"] = prob_quantile(p, self.edges_, lo_q)
        out["q_hi"] = prob_quantile(p, self.edges_, hi_q)
        return out
