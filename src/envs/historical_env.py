"""Hedging environment replaying historical S&P 500 / VIX windows.

Episode ``i`` (``reset(seed=i)``) replays window ``i`` of a
:class:`~src.data.market.MarketWindows`: the rescaled index path is the
underlying, options are marked with Black-Scholes at VIX / 100 on each date
(a flat implied-volatility surface), and the realized-volatility feature is
the trailing close-to-close volatility from the full history. Accounting,
costs, the hedge option and observations are those of :class:`HedgingEnv`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.market import MarketWindows
from src.envs.hedging_env import _MIN_TIME_FOR_DELTA, ConfigurationError, HedgingEnv
from src.finance.black_scholes import call_delta, call_price


class HistoricalHedgingEnv(HedgingEnv):
    """``HedgingEnv`` whose paths and implied vols come from market data."""

    def __init__(self, windows: MarketWindows, **kwargs: Any) -> None:
        if len(windows) == 0:
            raise ConfigurationError("windows must contain at least one episode.")
        T = windows.prices.shape[1] - 1
        if kwargs.get("T", T) != T:
            raise ConfigurationError(
                f"T={kwargs['T']} does not match window length {T}."
            )
        kwargs.update(T=T, market_model="gbm", randomise_params=False)
        kwargs.pop("market_model_kwargs", None)
        super().__init__(**kwargs)
        self.windows = windows
        self._window_idx = 0

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None and not 0 <= int(seed) < len(self.windows):
            raise ValueError(f"seed {seed} outside 0..{len(self.windows) - 1}.")
        return super().reset(seed=seed, options=options)

    def _generate_price_path(self, seed: int) -> np.ndarray:
        self._window_idx = int(seed) % len(self.windows)
        self._last_variance_path = None
        return np.asarray(self.windows.prices[self._window_idx], dtype=float)

    def _price_episode(self, price_path: np.ndarray) -> None:
        i = self._window_idx
        iv = np.asarray(self.windows.implied_vol[i], dtype=float)
        t_rem = (self.T - np.arange(self.T + 1)) * self.dt
        self._vols = iv
        self.sigma = float(iv[0])
        self._option_values = np.asarray(
            call_price(price_path, self.K, self.r, iv, t_rem), dtype=float
        )
        self._bs_deltas = np.asarray(
            call_delta(
                price_path, self.K, self.r, iv, np.maximum(t_rem, _MIN_TIME_FOR_DELTA)
            ),
            dtype=float,
        )
        self._model_deltas = self._bs_deltas
        self._realized_vols = np.asarray(self.windows.realized_vol[i], dtype=float)
        self._price_hedge_option(price_path, t_rem, iv)

    @property
    def start_date(self) -> np.datetime64:
        """First date of the current episode's window."""
        return self.windows.start_dates[self._window_idx]
