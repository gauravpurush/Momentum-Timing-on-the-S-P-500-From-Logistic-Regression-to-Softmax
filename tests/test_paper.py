"""Run with:  python -m tests.test_paper"""
import warnings

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.benchmarks import classic_dual_momentum, ma_rule, random_timing_control
from src.data import synthetic_spx
from src.features import build_features
from src.paper import (PAPER_SCHEDULE, MeanNormalizer, PaperConfig, annualised_forward, make_labels,
                       positions_from_preds, run_paper)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")


def test_label_uses_annualised_threshold():
    close = pd.Series([100.0, 100.0, 100.0, 100.0 * 1.001, 100.0])
    p, y = make_labels(close, 3, 0.05)
    manual = (100.1 / 100.0) ** (252 / 3) - 1  # +0.1% in 3 days is an enormous annualised pace
    assert np.isclose(p.iloc[0], manual) and y.iloc[0] == 1.0
    tiny = pd.Series([100.0, 100, 100, 100.0001, 100])
    assert annualised_forward(tiny, 3).iloc[0] < 0.05  # +0.0001% in 3 days is ~0.008% a year
    assert make_labels(tiny, 3, 0.05)[1].iloc[0] == 0.0
    assert p.iloc[-3:].isna().all()  # last H labels are unknowable


def test_cubic_feature_count_matches_paper():
    f = make_pipeline(PolynomialFeatures(3, include_bias=False)).fit(np.zeros((2, 12)))
    assert f[-1].n_output_features_ + 1 == 455  # + intercept = the paper's 455


def test_normaliser_zero_mean_in_range_and_clips():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)) * [1, 5, 0.1, 2] + [3, -2, 0, 10]
    n = MeanNormalizer().fit(X)
    Z = n.transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and Z.min() >= -1 and Z.max() <= 1
    assert n.transform(X[:1] * 100).max() <= 1.0  # out-of-range test data is clipped


def _run(mode, n=4000, **kw):
    ohlc = synthetic_spx(n, seed=2)
    cfg = PaperConfig(degree=2, retrain=mode, **kw)
    preds, folds = run_paper(build_features(ohlc["Close"]), ohlc["Close"], cfg)
    return ohlc, cfg, preds, folds


def test_no_leakage_and_fixed_window_length():
    for mode, kw in (("fixed", dict(retrain_days=300)), ("convergence", dict(tol=0.05))):
        ohlc, cfg, preds, folds = _run(mode, **kw)
        idx = {d: i for i, d in enumerate(ohlc.index)}
        for _, f in folds.iterrows():
            assert idx[pd.Timestamp(f["test_start"])] - idx[pd.Timestamp(f["train_end"])] >= cfg.gap
        assert folds["n_train"].nunique() == 1  # sliding window keeps a constant length
        assert preds.index.is_monotonic_increasing and not preds.index.duplicated().any()
        assert len(folds) >= 2


def test_paper_schedule_gives_seven_test_sets():
    ohlc = synthetic_spx(23800, seed=3, start="1927-12-30")
    cfg = PaperConfig(degree=1, retrain="paper")
    preds, folds = run_paper(build_features(ohlc["Close"]), ohlc["Close"], cfg)
    assert len(folds) == len(PAPER_SCHEDULE) == 7
    assert preds.index[0] >= pd.Timestamp("1964-08-03") and preds.index[-1] <= pd.Timestamp("2018-12-12")
    assert (pd.to_datetime(folds["train_end"]) < pd.to_datetime(folds["test_start"])).all()
    assert (folds["n_train"] > 5000).all()


def test_ma_rule_has_no_lookahead():
    close = synthetic_spx(1500, seed=4)["Close"]
    base = ma_rule(close, close.index)
    changed = close.copy()
    changed.iloc[1000:] *= 0.5  # alter the future
    assert np.allclose(base.iloc[:999], ma_rule(changed, changed.index).iloc[:999])


def test_classic_dual_momentum_holds_between_rebalances():
    close = synthetic_spx(1500, seed=5)["Close"]
    pos = classic_dual_momentum(close, close.index, rebalance=21)
    changes = np.flatnonzero(pos.diff().fillna(0).to_numpy() != 0)
    assert (changes % 21 == 0).all()  # positions only change on rebalance days


def test_random_timing_control_properties():
    ohlc = synthetic_spx(3000, seed=6)
    pos = pd.Series(1.0, index=ohlc.index[:2500])
    bt = run_backtest(ohlc, pos, ohlc["Close"] * 0, "close", 0.0)
    ctl = random_timing_control(bt, n=50, seed=1)
    assert np.allclose(ctl["random_sharpe"], ctl["actual_sharpe"])  # always-invested cannot be 'timed'
    assert ctl["p_sharpe"] == 1.0
    # a strategy with real foresight should beat random shifts of itself
    r = bt["asset_ret"]
    oracle = pd.Series((r > 0).astype(float), index=r.index)
    bt2 = run_backtest(ohlc, oracle, ohlc["Close"] * 0, "close", 0.0)
    ctl2 = random_timing_control(bt2, n=100, seed=1)
    assert ctl2["p_sharpe"] < 0.05
    assert abs(ctl2["invested_share"] - (r > 0).mean()) < 1e-9


def test_positions_mapping():
    preds = pd.DataFrame({"pred": [1, 0, 1]}, index=pd.date_range("2020-01-01", periods=3))
    assert positions_from_preds(preds).tolist() == [1.0, 0.0, 1.0]
    assert positions_from_preds(preds, long_short=True).tolist() == [1.0, -1.0, 1.0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
