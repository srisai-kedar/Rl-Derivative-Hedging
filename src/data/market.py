"""S&P 500 index and VIX history, cut into hedging episodes.

``data/market/spx_vix.csv`` holds daily S&P 500 closes and VIX closes
(1999-2018; see ``scripts/build_market_data.py`` for provenance). Each episode
is a window of ``T + 1`` consecutive trading days. Prices are rescaled so the
window starts at ``S0``; VIX / 100 is the implied-volatility proxy used to
mark options, and a trailing close-to-close realized volatility (annualised,
``rv_window`` days, ending on each date) is the realized-volatility feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_PATH = "data/market/spx_vix.csv"
TRADING_DAYS = 252


def load_market_data(path: str = DEFAULT_PATH) -> pd.DataFrame:
    """Load the ``date, spx, vix`` CSV, sorted, with sanity checks."""
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if not {"spx", "vix"} <= set(df.columns):
        raise ValueError(f"{path} must have columns spx and vix.")
    if df.isna().any().any() or (df <= 0).any().any():
        raise ValueError(f"{path} has missing or non-positive values.")
    return df


@dataclass(frozen=True)
class MarketWindows:
    """Aligned per-episode arrays of shape ``(n_windows, T + 1)``."""

    prices: np.ndarray  # rescaled to start at S0
    implied_vol: np.ndarray  # VIX / 100
    realized_vol: np.ndarray  # trailing realized vol, annualised
    start_dates: np.ndarray  # numpy datetime64 of each window's first day

    def __len__(self) -> int:
        return int(self.prices.shape[0])


def make_windows(
    df: pd.DataFrame,
    T: int = 30,
    stride: int = 1,
    start: str | None = None,
    end: str | None = None,
    S0: float = 100.0,
    rv_window: int = 20,
) -> MarketWindows:
    """Cut ``T + 1``-day windows whose every date lies in ``[start, end]``.

    The realized-volatility lookback may reach before ``start``: it uses only
    data available on each date, so there is no look-ahead.
    """
    log_ret = np.log(df["spx"]).diff()
    rv = (log_ret.rolling(rv_window).std(ddof=1) * np.sqrt(TRADING_DAYS)).to_numpy()
    spx = df["spx"].to_numpy(dtype=float)
    iv = df["vix"].to_numpy(dtype=float) / 100.0
    dates = df.index.to_numpy()
    lo = 0 if start is None else int(np.searchsorted(dates, np.datetime64(start)))
    hi = (
        len(df)
        if end is None
        else int(np.searchsorted(dates, np.datetime64(end), "right"))
    )
    first = max(lo, rv_window)  # need a full realized-vol lookback
    starts = np.arange(first, hi - T, stride)
    if starts.size == 0:
        raise ValueError("No complete windows in the requested range.")
    idx = starts[:, None] + np.arange(T + 1)[None, :]
    prices = S0 * spx[idx] / spx[starts][:, None]
    return MarketWindows(
        prices=prices,
        implied_vol=iv[idx],
        realized_vol=rv[idx],
        start_dates=dates[starts],
    )
