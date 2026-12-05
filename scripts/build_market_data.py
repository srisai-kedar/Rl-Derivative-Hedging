"""Rebuild data/market/spx_vix.csv from public sources.

Sources
-------
* S&P 500 index daily close, 1999-01-04 to 2018-12-31: the ``sp500`` dataset
  bundled with the ``arch`` package (``arch.data.sp500``; originally Yahoo
  Finance). ``pip install arch`` to rebuild.
* CBOE VIX daily close: the ``datasets/finance-vix`` Data Package
  (https://github.com/datasets/finance-vix, PDDL), itself sourced from CBOE.

The two series are inner-joined on date. Pass ``--spx-csv`` with columns
``Date`` and ``Close`` (e.g. a SPY or ^GSPC export) to use a longer or
different price history.

Usage::

    python scripts/build_market_data.py --output data/market/spx_vix.csv
"""

from __future__ import annotations

import argparse

import pandas as pd

VIX_URL = (
    "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"
)


def load_spx(path: str | None) -> pd.Series:
    if path:
        df = pd.read_csv(path, parse_dates=["Date"])
        return df.set_index("Date")["Close"].rename("spx")
    from arch.data import sp500  # type: ignore[import-not-found]

    df = sp500.load()
    return df["Adj Close"].rename("spx")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spx-csv", default=None)
    ap.add_argument("--vix-csv", default=VIX_URL)
    ap.add_argument("--output", default="data/market/spx_vix.csv")
    args = ap.parse_args()
    spx = load_spx(args.spx_csv)
    spx.index = pd.to_datetime(spx.index)
    vix = pd.read_csv(args.vix_csv, parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
    out = pd.concat([spx, vix.rename("vix")], axis=1, join="inner").dropna()
    out.index.name = "date"
    out.round(4).to_csv(args.output)
    print(f"{len(out)} rows, {out.index[0].date()} to {out.index[-1].date()}")


if __name__ == "__main__":
    main()
