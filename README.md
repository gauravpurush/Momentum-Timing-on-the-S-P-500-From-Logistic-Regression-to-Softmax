# SPX single-asset momentum: paper replication + softmax range extension

Two pipelines on the same data:

1. **`run_paper.py` - faithful replication** of Beaudan & He (2019, SSRN 3325656): binary logistic
   regression that decides each day whether to hold the S&P 500 or sit in cash. Start here.
2. **`run.py` - the extension**: a softmax model that predicts the *range* of the next H-day return,
   with walk-forward validation, purging, next-open execution, costs and cash interest.

Replicate first, then compare the extension against it.

## Run

```
pip install -r requirements.txt
python -m tests.test_paper && python -m tests.test_core     # 16 sanity checks

python run_paper.py                    # real SPX, the paper's own seven retraining dates
python run_paper.py --extend           # ...and keep going past 2018-12-12 (your out-of-sample test)
python run_paper.py --synthetic        # offline smoke test on fake data
python run.py                          # the softmax extension on real SPX
```

## What `run_paper.py` does (every choice is from the paper unless marked)

| Item | Setting |
|---|---|
| Label | 1 if (P[t+H]/P[t])^(252/H) - 1 >= 5%, with H = 3 days |
| Features | 8 momenta (30-360 days) + 4 drawdowns (15-120 days), mean-normalised |
| Model | cubic polynomials (455 features incl. intercept), logistic regression, lambda = 1 |
| Decision | long-only: invest if predicted 1, else cash. One decision per day at the close, traded at that close, no costs |
| Training | fixed-length sliding window; `--retrain paper` replays Table 4's seven windows exactly |
| Gap | ~23 trading days between a training window and its test set (read off Table 4) - this is the purge |

**My interpretations (the paper is ambiguous):** "normalised to -1..+1 with zero mean" is implemented as
(x - mean)/(max - min) fit on training data; the convergence retraining rule (`--retrain convergence`,
`--tol`) is my reading of the text, which is why `--retrain paper` (the paper's real dates) is the default.

## Checks it prints against the paper

- **Data check:** your SPX buy&hold should land near the paper's 6.58% CAGR, 16% volatility, -57% max drawdown.
  If it doesn't, fix the data before anything else.
- **Targets (Tables 5/8):** logit long-only 8.6% return, Sharpe 0.54, -45% max drawdown, -7.8% average drawdown.
  Classic dual momentum 4.9%. The paper's Sharpe definition is not stated, so compare return/vol/drawdown first.
- **Table 4:** per-window training cost (~0.68), test cost (~0.70-0.71), precision (~0.52-0.58).
- **Benchmarks:** buy&hold (price-only and a rough +dividend row), 200-day MA, classic dual momentum.
- **Random-timing control:** circularly shifts the strategy's own positions 1,000 times (same time invested,
  same switches, unrelated timing). `p` is the share of random timings that do at least as well.
  Small p (< 0.05) is evidence of real timing skill; p near 0.5 means none.

## Data

**Easiest:** just run `python run_paper.py`; it downloads and caches the data itself.

**If the download fails** (Yahoo rate-limits or blocks some networks): download the CSV by hand from
finance.yahoo.com (`^GSPC` > Historical Data > Max > Download), then clean and install it:

```
python scripts/clean_spx.py ~/Downloads/^GSPC.csv
```

This never edits your original. It sorts, drops duplicate dates and unusable rows, reports (but does not
change) suspicious values, writes `data/raw/spx_yahoo.csv` plus a checksum and `spx_quality.txt`, and
compares the 1964-2018 buy&hold with the paper's 6.58% CAGR / -57% max drawdown as a sanity check.

- `^GSPC` daily OHLC from Yahoo Finance, price-only, from 1927-12-30, cached once to `data/raw/spx_yahoo.csv`
  with a SHA-256 checksum that is verified on every load.
- 3-month T-bill rate (FRED `DTB3`) only when you pass `--cash tbill` (the paper assumes cash earns nothing).
- Features need 360 days of history, so the first training window effectively starts ~15 months after 1927-12-30.
- Old Yahoo rows may have Open == Close; `run.py` warns, and next-open results are only trustworthy on later data.

## Layout

`src/paper.py` the replication · `src/benchmarks.py` benchmarks + random-timing control ·
`scripts/clean_spx.py` data cleaning and validation · `src/data.py` data/checksums · `src/features.py` features · `src/model.py` softmax range model ·
`src/walkforward.py` nested walk-forward · `src/backtest.py` positions, execution, costs, metrics ·
`tests/` checks.

## Known limits

Never run on real data by the author of this code; synthetic runs only prove the plumbing. No slippage or
taxes. The softmax 80% range over-covers (about 90% on synthetic data). The convergence tolerance is
ambiguous in the paper. Splits, dividends and revisions in Yahoo's history can shift results slightly.
