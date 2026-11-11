"""Run with:  python -m tests.test_core   (or pytest)"""
import warnings

import numpy as np
import pandas as pd

from src.backtest import make_positions, run_backtest
from src.data import synthetic_spx
from src.features import build_features, forward_return
from src.model import RangeSoftmaxModel, prob_quantile
from src.walkforward import WFConfig, walk_forward

warnings.filterwarnings("ignore")


def _data(n=3500):
    ohlc = synthetic_spx(n, seed=1)
    return ohlc, build_features(ohlc["Close"])


def test_softmax_matches_sklearn_probabilities():
    ohlc, feat = _data()
    f = feat.dropna()
    fwd = forward_return(ohlc["Close"], 3).reindex(f.index).dropna()
    X = f.loc[fwd.index].to_numpy()
    m = RangeSoftmaxModel(5, 2, 1.0).fit(X[:2000], fwd.to_numpy()[:2000])
    assert np.allclose(m.softmax_probs(X[2000:]), m.predict_proba(X[2000:]), atol=1e-8)
    assert np.allclose(m.predict_proba(X[2000:]).sum(axis=1), 1.0)


def test_bins_roughly_balanced_and_quantiles_ordered():
    ohlc, feat = _data()
    f = feat.dropna()
    fwd = forward_return(ohlc["Close"], 3).reindex(f.index).dropna()
    X = f.loc[fwd.index].to_numpy()
    m = RangeSoftmaxModel(5, 1, 1.0).fit(X, fwd.to_numpy())
    counts = np.bincount(m.to_bins(fwd.to_numpy()), minlength=5) / len(fwd)
    assert counts.min() > 0.15 and counts.max() < 0.25
    r = m.predict_range(X[:200])
    assert (r["q_lo"] <= r["q_hi"]).all()


def test_prob_quantile_uniform_case():
    p = np.full((1, 4), 0.25)
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert np.isclose(prob_quantile(p, edges, 0.5)[0], 2.0)


def test_no_label_leakage_across_purge():
    ohlc, feat = _data()
    cfg = WFConfig(horizon=3, degrees=(1, 2), Cs=(1.0,), embargo=5, tune_every=3)
    preds, folds = walk_forward(feat, ohlc["Close"], cfg)
    # every training label window (i .. i+H) must end strictly before the test block, plus embargo
    assert (folds["train_last_idx"] + cfg.horizon + cfg.embargo < folds["test_first_idx"]).all()
    assert preds.index.is_monotonic_increasing and not preds.index.duplicated().any()


def test_position_and_backtest_alignment():
    ohlc, feat = _data()
    cfg = WFConfig(degrees=(1,), Cs=(1.0,), tune_every=99)
    preds, _ = walk_forward(feat, ohlc["Close"], cfg)
    pos = make_positions(preds, 3, "binary")
    cash = ohlc["Close"] * 0 + 0.02
    bt = run_backtest(ohlc, pos, cash, "close", 0.0)
    r = ohlc["Close"].pct_change().shift(-1).reindex(bt.index)
    full_in = bt["pos"] == 1
    assert np.allclose(bt.loc[full_in, "gross"], r[full_in])  # pos=1 earns exactly next close-to-close return
    heavy = run_backtest(ohlc, pos, cash, "close", 50.0)
    assert heavy["net"].sum() < bt["net"].sum()  # costs only ever hurt


def test_next_open_execution_alignment():
    ohlc, _ = _data()
    idx = ohlc.index[1000:1100]
    pos = pd.Series(1.0, index=idx)
    cash = ohlc["Close"] * 0
    bt = run_backtest(ohlc, pos, cash, "open", 0.0)
    op = ohlc["Open"]
    # decided at close t, trade at open t+1, earn open t+1 -> open t+2
    expected = (op.shift(-2) / op.shift(-1) - 1).reindex(bt.index)
    assert np.allclose(bt["gross"], expected)
    assert not np.allclose(bt["gross"], (ohlc["Close"].shift(-1) / ohlc["Close"] - 1).reindex(bt.index))


def test_corrupted_raw_file_is_detected():
    import tempfile
    from pathlib import Path
    from src.data import load_spx, _sha256
    d = Path(tempfile.mkdtemp()) / "spx.csv"
    synthetic_spx(50).to_csv(d)
    d.with_suffix(".sha256").write_text(_sha256(d))
    load_spx(cache=d)  # clean file loads
    d.write_text(d.read_text() + "\n")  # tamper
    try:
        load_spx(cache=d)
    except RuntimeError:
        return
    raise AssertionError("tampered file was not detected")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
