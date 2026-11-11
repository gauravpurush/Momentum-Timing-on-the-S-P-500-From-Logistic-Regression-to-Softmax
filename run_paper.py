"""Faithful replication of Beaudan & He (2019) + benchmarks + random-timing control.

    python run_paper.py                      # real SPX, the paper's own retraining dates (needs 1927+ data)
    python run_paper.py --synthetic          # offline smoke test on fake data (convergence retraining)
    python run_paper.py --extend             # also run past the paper's 2018-12-12 end (your out-of-sample test)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import metrics, run_backtest
from src.benchmarks import buy_and_hold, classic_dual_momentum, ma_rule, random_timing_control
from src.data import load_cash_rate, load_spx, synthetic_spx
from src.features import build_features
from src.paper import PAPER_REF, PaperConfig, positions_from_preds, run_paper


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--synthetic-start", default="1990-01-01")
    a.add_argument("--n", type=int, default=6000, help="synthetic length")
    a.add_argument("--retrain", choices=["auto", "paper", "convergence", "fixed"], default="auto")
    a.add_argument("--extend", action="store_true", help="paper mode: continue past 2018-12-12")
    a.add_argument("--horizon", type=int, default=3)
    a.add_argument("--delta", type=float, default=0.05)
    a.add_argument("--degree", type=int, default=3)
    a.add_argument("--lam", type=float, default=1.0)
    a.add_argument("--gap", type=int, default=23)
    a.add_argument("--tol", type=float, default=0.01)
    a.add_argument("--check-days", type=int, default=50)
    a.add_argument("--retrain-days", type=int, default=252)
    a.add_argument("--long-short", action="store_true")
    a.add_argument("--cash", choices=["zero", "tbill"], default="zero",
                   help="zero = the paper's assumption; tbill = credit T-bill interest while in cash")
    a.add_argument("--cost-bps", type=float, default=0.0)
    a.add_argument("--div-yield", type=float, default=0.02,
                   help="rough dividend yield added to a second buy&hold row (price-only index understates it)")
    a.add_argument("--n-random", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="reports_paper")
    return a.parse_args()


def main():
    args = parse()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    ohlc = synthetic_spx(args.n, start=args.synthetic_start) if args.synthetic else load_spx()
    close = ohlc["Close"]
    mode = args.retrain if args.retrain != "auto" else ("convergence" if args.synthetic else "paper")
    cash_annual = (pd.Series(0.0, index=ohlc.index) if args.cash == "zero"
                   else (pd.Series(0.02, index=ohlc.index) if args.synthetic else load_cash_rate(ohlc.index)))

    cfg = PaperConfig(horizon=args.horizon, delta=args.delta, degree=args.degree, lam=args.lam,
                      retrain=mode, gap=args.gap, tol=args.tol, check_days=args.check_days,
                      retrain_days=args.retrain_days, extend_to_end=args.extend)
    print(f"Fitting: H={cfg.horizon}, delta={cfg.delta:.0%}, degree={cfg.degree}, lambda={cfg.lam}, retrain={mode}")
    preds, folds = run_paper(build_features(close), close, cfg)
    preds.to_csv(out / "predictions.csv")
    folds.to_csv(out / "folds.csv", index=False)

    print("\n=== Training windows and test sets (compare with the paper's Table 4) ===")
    show = folds[["fold", "train_start", "train_end", "test_start", "test_end", "n_train", "train_cost",
                  "test_cost", "test_precision", "test_recall", "test_F"]]
    print(show.round(3).to_string(index=False))
    if (folds["n_iter"] >= cfg.max_iter).any():
        print(f"\n[warn] {(folds['n_iter'] >= cfg.max_iter).sum()} fit(s) hit max_iter={cfg.max_iter} without "
              "converging; the weights may be unreliable. Raise max_iter in PaperConfig.")
    avg_len = folds["n_test_days"].mean()
    print(f"\n{len(folds)} retrainings; average test-set length {avg_len:,.0f} trading days "
          "(paper: 7 test sets, about 1,900 days on average)")

    pos = positions_from_preds(preds, args.long_short)
    strat = run_backtest(ohlc, pos, cash_annual, "close", args.cost_bps)
    span = strat.index
    rows, curves = {}, {}

    def add(name, p):
        bt = run_backtest(ohlc, p.reindex(span), cash_annual, "close", 0.0 if name != "Logit strategy" else args.cost_bps)
        rows[name] = metrics(bt["net"], bt["cash_ret"], bt["pos"])
        curves[name] = (1 + bt["net"]).cumprod()
        return bt

    add("Logit strategy", pos)
    bh = add("Buy & hold (price only)", buy_and_hold(span))
    r_tr = bh["net"] + args.div_yield / 252  # crude: spread an assumed dividend yield evenly over days
    rows["Buy & hold (+div, approx)"] = metrics(r_tr, bh["cash_ret"], bh["pos"])
    curves["Buy & hold (+div, approx)"] = (1 + r_tr).cumprod()
    add("200-day MA", ma_rule(close, span))
    add("Classic dual momentum", classic_dual_momentum(close, span, delta=args.delta))

    table = pd.DataFrame(rows).T
    print(f"\n=== Performance, {span[0].date()} to {span[-1].date()} "
          f"({'long-short' if args.long_short else 'long-only'}, same-close fill, {args.cost_bps:g} bps) ===")
    print(table.round(3).to_string())
    table.to_csv(out / "metrics.csv")

    if mode == "paper" and not args.extend and not args.synthetic:
        ref = pd.DataFrame(PAPER_REF).T
        print("\n=== What the paper reports (Tables 5 and 8) ===")
        print(ref.round(3).to_string())
        c = rows["Buy & hold (price only)"]
        print("\nData check: your SPX buy&hold should be close to the paper's "
              f"(CAGR 6.58%, vol 16%, max drawdown -57%); you have CAGR {c['CAGR']:.2%}, "
              f"vol {c['Vol']:.1%}, max drawdown {c['MaxDD']:.0%}. If these are far off, fix the data first.")
        print("Note: the paper's Sharpe definition is not stated (its SPX figures imply a ~1% risk-free "
              "adjustment); compare return, volatility and drawdowns first.")

    ctl = random_timing_control(strat, args.n_random, args.seed, args.cost_bps)
    print(f"\n=== Random-timing control ({args.n_random} circular shifts of the strategy's own positions) ===")
    print(f"invested {ctl['invested_share']:.1%} of days in all of them")
    print(f"Sharpe: strategy {ctl['actual_sharpe']:.3f} | random median {np.median(ctl['random_sharpe']):.3f} "
          f"| 95th pct {np.percentile(ctl['random_sharpe'], 95):.3f} | p = {ctl['p_sharpe']:.3f}")
    print(f"CAGR:   strategy {ctl['actual_cagr']:.2%} | random median {np.median(ctl['random_cagr']):.2%} "
          f"| 95th pct {np.percentile(ctl['random_cagr'], 95):.2%} | p = {ctl['p_cagr']:.3f}")
    print("p = share of random timings that do at least as well. Small p (< 0.05) = evidence of real timing skill.")

    fig, ax = plt.subplots(figsize=(9, 5))
    for k, c in curves.items():
        ax.plot(c.index, c.values, label=k, lw=2.2 if k == "Logit strategy" else 1.2)
    ax.set_yscale("log"); ax.set_ylabel("Growth of $1 (log)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "equity.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(ctl["random_sharpe"], bins=40, color="#9bb")
    ax.axvline(ctl["actual_sharpe"], color="k", lw=2, label="strategy")
    ax.set_xlabel("Sharpe of random timings"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "figures" / "random_timing.png", dpi=130)
    print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
