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
