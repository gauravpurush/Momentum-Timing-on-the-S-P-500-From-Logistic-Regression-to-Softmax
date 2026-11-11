"""Clean and validate a downloaded S&P 500 daily CSV, then install it where the project expects it.

    python scripts/clean_spx.py path/to/downloaded.csv

Works on a Yahoo Finance "Historical Data" download (^GSPC, period Max) or a Stooq CSV: it needs a Date
column and Open/High/Low/Close columns (any case); Adj Close and Volume are ignored.

It NEVER edits your original file. It writes:
    data/raw/spx_yahoo.csv     cleaned Date,Open,High,Low,Close (what run_paper.py / run.py load)
    data/raw/spx_yahoo.sha256  checksum, verified on every later load
    data/raw/spx_quality.txt   what was found and what was changed

Cleaning is deliberately minimal and only does things that cannot change the meaning of the data:
sort by date, drop exact duplicate dates (keep the last), drop rows with a missing or non-positive Close,
and fill a missing Open/High/Low only by flagging it (never invent prices). Suspicious but possibly real
values (big one-day moves, High < Low, a Close outside the day's range) are REPORTED, not changed:
the 1987 crash really was -20.5% in a day.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_START, PAPER_END = "1964-08-03", "2018-12-12"


def load_any(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=None, engine="python")  # sniff the delimiter: commas or semicolons
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    date_col = next((c for c in raw.columns if c in ("date", "datetime", "observation_date")), raw.columns[0])
    need = ["open", "high", "low", "close"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise SystemExit(f"Missing columns {missing}. Found: {list(raw.columns)}")
    df = raw[[date_col] + need].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    for c in need:  # Yahoo sometimes writes 'null'; thousands separators appear in some exports
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.rename(columns={date_col: "Date", **{c: c.capitalize() for c in need}})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    log: list[str] = []
    df = load_any(args.csv)
    log.append(f"input rows: {len(df):,}")

    bad_dates = df["Date"].isna().sum()
    df = df.dropna(subset=["Date"])
    if bad_dates:
        log.append(f"dropped {bad_dates} rows with an unreadable date")

    if getattr(df["Date"].dt, "tz", None) is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)
    df["Date"] = df["Date"].dt.normalize()

    was_sorted = df["Date"].is_monotonic_increasing
    df = df.sort_values("Date")
    if not was_sorted:
        log.append("rows were not in date order: sorted ascending")

    dup = df["Date"].duplicated(keep="last")
    if dup.any():
        log.append(f"dropped {int(dup.sum())} duplicate dates (kept the last of each)")
        df = df[~dup]

    bad_close = df["Close"].isna() | (df["Close"] <= 0)
    if bad_close.any():
        log.append(f"dropped {int(bad_close.sum())} rows with a missing or non-positive Close")
        df = df[~bad_close]
    df = df.set_index("Date")

    # ---------------------------------------------------------------- report (no changes below)
    n = len(df)
    log.append(f"clean rows: {n:,}   first {df.index[0].date()}   last {df.index[-1].date()}")
    if n < 5000:
        log.append("WARNING: fewer than 5,000 rows; did you download the full history (period = Max)?")
    if df.index[0] > pd.Timestamp("1928-01-15"):
        log.append(f"NOTE: starts {df.index[0].date()}, after 1927-12-30. run_paper.py's default 'paper' "
                   "retraining needs data from 1927-12-30; use --retrain convergence otherwise.")

    nan_ohl = df[["Open", "High", "Low"]].isna().sum()
    if nan_ohl.any():
        log.append(f"missing Open/High/Low values (left as NaN): {nan_ohl.to_dict()}")

    same = (df["Open"] == df["Close"])
    pre62 = same[df.index < "1962-01-01"].mean() if (df.index < "1962-01-01").any() else np.nan
    post62 = same[df.index >= "1962-01-01"].mean() if (df.index >= "1962-01-01").any() else np.nan
    log.append(f"days with Open == Close: overall {same.mean():.1%}; before 1962 {pre62:.1%}; from 1962 {post62:.1%}")
    if same.mean() > 0.2:
        log.append("  -> early Open prices are placeholders. The paper replication only uses Close and is fine; "
                   "run.py's next-open execution is only trustworthy on the later years.")

    gaps = df.index.to_series().diff().dt.days
    big = gaps[gaps > 7]
    log.append(f"gaps longer than 7 calendar days: {len(big)}"
               + (" (" + ", ".join(f"{d.date()} (+{int(g)}d)" for d, g in big.head(8).items()) + ")" if len(big) else ""))

    ret = df["Close"].pct_change()
    jumps = ret[ret.abs() > 0.10]
    log.append(f"one-day moves beyond +/-10%: {len(jumps)}"
               + (" (" + ", ".join(f"{d.date()} {r:+.1%}" for d, r in jumps.head(10).items()) + ")" if len(jumps) else ""))
    inc = (df["High"] < df["Low"]).sum()
    out = ((df["Close"] > df["High"] * 1.0001) | (df["Close"] < df["Low"] * 0.9999)).sum()
    if inc or out:
        log.append(f"High < Low on {int(inc)} days; Close outside the High-Low range on {int(out)} days (reported, unchanged)")

    # the paper's own reference numbers: a data sanity check
    lo, hi = pd.Timestamp(PAPER_START), pd.Timestamp(PAPER_END)
    if df.index[0] <= lo and df.index[-1] >= hi:
        seg = df.loc[lo:hi, "Close"]
        years = (seg.index[-1] - seg.index[0]).days / 365.25
        cagr = (seg.iloc[-1] / seg.iloc[0]) ** (1 / years) - 1
        vol = seg.pct_change().std() * np.sqrt(252)
        mdd = (seg / seg.cummax() - 1).min()
        log.append(f"paper-period check {PAPER_START}..{PAPER_END}: CAGR {cagr:.2%} (paper 6.58%), "
                   f"vol {vol:.1%} (paper ~16%), max drawdown {mdd:.0%} (paper -57%)")
        ok = abs(cagr - 0.0658) < 0.005 and abs(mdd + 0.57) < 0.04
        log.append("  -> " + ("matches the paper's SPX numbers: data looks right" if ok
                              else "DOES NOT match closely: check the file before trusting any results"))

    # ----------------------------------------------------------------------------------- write
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "spx_yahoo.csv"
    df.to_csv(out_csv)
    (args.out_dir / "spx_yahoo.sha256").write_text(hashlib.sha256(out_csv.read_bytes()).hexdigest())
    (args.out_dir / "spx_quality.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nwrote {out_csv} (+ .sha256, spx_quality.txt). Original file untouched.")


if __name__ == "__main__":
    sys.exit(main())
