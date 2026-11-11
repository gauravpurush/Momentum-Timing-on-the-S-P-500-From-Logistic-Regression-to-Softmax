"""One-command entry point:   python run.py            (real SPX via Yahoo)
                             python run.py --synthetic (offline smoke test)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import forecast_quality, make_positions, metrics, run_backtest
from src.data import load_cash_rate, load_spx, synthetic_spx
from src.features import build_features
from src.walkforward import WFConfig, walk_forward


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true", help="fake data, offline smoke test")
    a.add_argument("--horizon", type=int, default=3)
    a.add_argument("--bins", type=int, default=5)
    a.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    a.add_argument("--Cs", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    a.add_argument("--embargo", type=int, default=5)
    a.add_argument("--refit-days", type=int, default=252)
    a.add_argument("--val-days", type=int, default=504)
    a.add_argument("--tune-every", type=int, default=5)
    a.add_argument("--mode", choices=["binary", "scaled"], default="binary")
    a.add_argument("--thr-annual", type=float, default=0.05)
    a.add_argument("--allow-short", action="store_true")
    a.add_argument("--exec", dest="exec_mode", choices=["close", "open"], default="open")
    a.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 2.0, 5.0, 10.0])
    a.add_argument("--n", type=int, default=6000, help="synthetic length")
    a.add_argument("--out", default="reports")
    return a.parse_args()


def main():
    args = parse()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    ohlc = synthetic_spx(args.n) if args.synthetic else load_spx()
    if not args.synthetic and args.exec_mode == "open":
        share = (ohlc["Open"] == ohlc["Close"]).mean()
        if share > 0.2:
            print(f"[warn] {share:.0%} of days have Open == Close (old Yahoo data); "
                  "next-open results are only trustworthy on the later sample.")
    cash_annual = (pd.Series(0.02, index=ohlc.index) if args.synthetic
                   else load_cash_rate(ohlc.index))

    feat = build_features(ohlc["Close"])
    cfg = WFConfig(horizon=args.horizon, n_bins=args.bins, degrees=tuple(args.degrees),
                   Cs=tuple(args.Cs), embargo=args.embargo, refit_days=args.refit_days,
                   val_days=args.val_days, tune_every=args.tune_every)
    preds, folds = walk_forward(feat, ohlc["Close"], cfg)
    preds.to_csv(out / "predictions.csv")
    folds.to_csv(out / "folds.csv", index=False)

    print("\n=== Range-forecast quality (out of sample) ===")
    fq = forecast_quality(preds, args.bins)
    print(fq.round(4).to_string())
    fq.to_csv(out / "forecast_quality.csv")

    pos = make_positions(preds, args.horizon, args.mode, args.thr_annual, args.allow_short)
    rows, curves = {}, {}
    for bps in args.cost_bps:
        bt = run_backtest(ohlc, pos, cash_annual, args.exec_mode, bps)
        rows[f"Strategy {bps:g}bps"] = metrics(bt["net"], bt["cash_ret"], bt["pos"])
        curves[f"Strategy {bps:g}bps"] = (1 + bt["net"]).cumprod()
    bh = run_backtest(ohlc, pd.Series(1.0, index=pos.index), cash_annual, args.exec_mode, 0.0)
    rows["Buy & hold"] = metrics(bh["net"], bh["cash_ret"], bh["pos"])
    curves["Buy & hold"] = (1 + bh["net"]).cumprod()

    table = pd.DataFrame(rows).T
    table.to_csv(out / "metrics.csv")
    print(f"\n=== Backtest ({args.exec_mode} execution, mode={args.mode}) ===")
    print(table.round(3).to_string())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for name, c in curves.items():
        a1.plot(c.index, c.values, label=name, lw=2.2 if name == "Buy & hold" else 1.4,
                color="black" if name == "Buy & hold" else None)
    a1.set_yscale("log"); a1.set_ylabel("Growth of $1 (log)"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(pos.index, pos.values, lw=.6); a2.set_ylabel("Exposure"); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "equity.png", dpi=130)

    last = preds.iloc[-1]
    print("\nLatest forecast (", preds.index[-1].date(), "):")
    print(f"  expected {args.horizon}-day return {last.exp_ret:+.3%}, P(up) {last.p_up:.1%}, "
          f"80% range [{last.q_lo:+.2%}, {last.q_hi:+.2%}]")
    print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
