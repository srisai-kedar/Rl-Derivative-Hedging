"""Model-consistent Greek hedges.

* ``ModelDeltaPolicy``: hold the model delta (Heston or Merton), not the
  Black-Scholes delta at a fixed volatility.
* ``DeltaGammaPolicy`` / ``DeltaVegaPolicy``: use the hedge option (an ATM
  call with a longer maturity) to neutralise gamma or vega, then the stock to
  neutralise the remaining delta:

      n_opt   = Greek_C / Greek_H,
      n_stock = Delta_C - n_opt * Delta_H.

These need ``HedgingEnv(hedge_option=True)``, whose info dict carries
``C_gamma``, ``C_vega``, ``H_delta``, ``H_gamma`` and ``H_vega``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class ModelDeltaPolicy:
    """Delta hedge with the pricing model's own delta."""

    name = "model_delta"

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        d = np.array([i["model_delta"] for i in infos], dtype=np.float32)
        return np.clip(d, 0.0, 1.0)

    def predict(self, obs: np.ndarray, info: dict) -> float:
        return float(np.clip(info["model_delta"], 0.0, 1.0))


class _OptionGreekPolicy:
    greek: str = ""

    def __init__(self, max_options: float = 2.0) -> None:
        self.max_options = float(max_options)

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        c = np.array([i[f"C_{self.greek}"] for i in infos], dtype=float)
        h = np.array([i[f"H_{self.greek}"] for i in infos], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            n_opt = np.where(np.abs(h) > 1e-10, c / h, 0.0)
        n_opt = np.clip(n_opt, 0.0, self.max_options)
        delta_c = np.array([i["model_delta"] for i in infos], dtype=float)
        delta_h = np.array([i["H_delta"] for i in infos], dtype=float)
        n_stock = np.clip(delta_c - n_opt * delta_h, -1.0, 1.0)
        return np.stack([n_stock, n_opt], axis=1).astype(np.float32)

    def predict(self, obs: np.ndarray, info: dict) -> np.ndarray:
        return self.predict_batch(obs[np.newaxis, :], [info])[0]


class DeltaGammaPolicy(_OptionGreekPolicy):
    """Gamma-neutral with the hedge option, delta-neutral with the stock."""

    name = "delta_gamma"
    greek = "gamma"


class DeltaVegaPolicy(_OptionGreekPolicy):
    """Vega-neutral with the hedge option, delta-neutral with the stock."""

    name = "delta_vega"
    greek = "vega"


class _BandedOptionPolicy:
    """Stock + option hedge that trades a leg only when it leaves a band.

    Subclasses define the option target; the stock leg then hedges the net
    delta. ``targets`` is vectorised over paths, so the same code serves the
    backtester and :func:`src.baselines.tuning.tune_banded_hedges`.
    """

    name = "banded"
    state_keys: tuple[str, ...] = ("model_delta", "H_delta", "hedge_pos", "option_pos")

    def __init__(self, stock_band: float) -> None:
        if stock_band < 0:
            raise ValueError(f"stock_band must be >= 0, got {stock_band}.")
        self.stock_band = float(stock_band)

    def _options(self, state: Mapping[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def targets(self, state: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(shares, options)`` for arrays of the ``state_keys``."""
        n_opt = self._options(state)
        net_delta = state["model_delta"] - n_opt * state["H_delta"]
        shares = np.clip(
            state["hedge_pos"], net_delta - self.stock_band, net_delta + self.stock_band
        )
        return np.clip(shares, -1.0, 1.0), n_opt

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        state = {
            k: np.array([i[k] for i in infos], dtype=float) for k in self.state_keys
        }
        return np.stack(self.targets(state), axis=1).astype(np.float32)

    def predict(self, obs: np.ndarray, info: dict) -> np.ndarray:
        return self.predict_batch(obs[np.newaxis, :], [info])[0]


class BandedGreekPolicy(_BandedOptionPolicy):
    """Delta-vega or delta-gamma hedge with a no-trade band on each leg.

    The cost-aware version of ``DeltaVegaPolicy`` / ``DeltaGammaPolicy``: with
    both bands at zero it is the same hedge. Each leg trades only to the
    nearest edge of its band.
    """

    def __init__(
        self,
        greek: str,
        option_band: float,
        stock_band: float,
        max_options: float = 2.0,
    ) -> None:
        super().__init__(stock_band)
        if greek not in {"vega", "gamma"}:
            raise ValueError(f"greek must be 'vega' or 'gamma', got {greek!r}.")
        if option_band < 0:
            raise ValueError(f"option_band must be >= 0, got {option_band}.")
        self.greek = greek
        self.option_band = float(option_band)
        self.max_options = float(max_options)
        self.name = f"delta_{greek}_band"
        self.state_keys = (*self.state_keys, f"C_{greek}", f"H_{greek}")

    def _options(self, state: Mapping[str, np.ndarray]) -> np.ndarray:
        c, h = state[f"C_{self.greek}"], state[f"H_{self.greek}"]
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(np.abs(h) > 1e-10, c / h, 0.0)
        target = np.clip(target, 0.0, self.max_options)
        held = np.clip(
            state["option_pos"], target - self.option_band, target + self.option_band
        )
        return np.asarray(np.clip(held, 0.0, self.max_options))


class StaticOptionPolicy(_BandedOptionPolicy):
    """Buy ``n_options`` on day 0, never trade them, band-hedge the net delta."""

    name = "static_option"

    def __init__(self, n_options: float, stock_band: float) -> None:
        super().__init__(stock_band)
        if not 0.0 <= n_options <= 2.0:
            raise ValueError(f"n_options must be in [0, 2], got {n_options}.")
        self.n_options = float(n_options)

    def _options(self, state: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.full_like(state["model_delta"], self.n_options, dtype=float)


class RealizedVolDeltaPolicy:
    """Black-Scholes delta evaluated at trailing realized volatility."""

    name = "rv_delta"

    def __init__(self, K: float, r: float) -> None:
        self.K = float(K)
        self.r = float(r)

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        from src.finance.black_scholes import call_delta

        S = np.array([i["S"] for i in infos], dtype=float)
        tau = np.maximum(np.array([i["tau"] for i in infos], dtype=float), 1e-8)
        rv = np.maximum(np.array([i["realized_vol"] for i in infos], dtype=float), 1e-4)
        d = np.asarray(call_delta(S, self.K, self.r, rv, tau), dtype=np.float32)
        return np.clip(d, 0.0, 1.0)

    def predict(self, obs: np.ndarray, info: dict) -> float:
        return float(self.predict_batch(obs[np.newaxis, :], [info])[0])
