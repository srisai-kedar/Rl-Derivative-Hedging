# Market data

`spx_vix.csv` has one row per trading day from 1999-01-04 to 2018-12-31:

| Column | Meaning | Source |
|---|---|---|
| `date` | Trading date | |
| `spx` | S&P 500 index adjusted close | `arch` package dataset `arch.data.sp500` (Yahoo Finance) |
| `vix` | CBOE VIX close | [`datasets/finance-vix`](https://github.com/datasets/finance-vix) (PDDL), from CBOE |

The series are inner-joined on date. Rebuild or extend with
`python scripts/build_market_data.py` (pass `--spx-csv` for a different or
longer price history, e.g. a SPY export with `Date` and `Close` columns).

The S&P 500 index is used rather than the SPY ETF because SPY history could
not be fetched from the build environment; VIX is defined on the index, so
the pair is consistent. Prices are adjusted closes without dividends, the
risk-free rate is a flat 2% (roughly the 1999-2018 average T-bill rate), and
VIX / 100 is used as a flat implied-volatility surface for both the 30-day
target and the 60-day hedge option.
