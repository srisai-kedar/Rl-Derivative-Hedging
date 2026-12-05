"""Whalley-Wilmott (1997) asymptotic no-trade band around Black-Scholes delta.

With proportional costs ``kappa * |trade| * S`` and exponential utility with
absolute risk aversion ``gamma_ra``, the optimal hedge is to do nothing while
the position stays inside ``delta +/- H`` and otherwise trade to the nearest
band edge, where

    H = (3/2 * exp(-r * tau) * kappa * S * Gamma**2 / gamma_ra) ** (1/3).

Larger ``gamma_ra`` gives a narrower band: more trading, lower hedge error.
Sweeping it traces the classical cost-versus-risk frontier.
"""

from __future__ import annotations

import numpy as np

from src.finance.black_scholes import gamma as bs_gamma


def ww_half_width(
    S: np.ndarray | float,
    K: float,
    r: float,
    sigma: np.ndarray | float,
    tau: np.ndarray | float,
    kappa: float,
    gamma_ra: float,
) -> np.ndarray:
    """Return the Whalley-Wilmott band half-width ``H`` (shares per option)."""
    if gamma_ra <= 0:
        raise ValueError(f"gamma_ra must be > 0, got {gamma_ra}.")
    tau_arr = np.asarray(tau, dtype=float)
    g = bs_gamma(S, K, r, sigma, np.maximum(tau_arr, 1e-8))
    width = (1.5 * np.exp(-r * tau_arr) * kappa * np.asarray(S) * g**2 / gamma_ra) ** (
        1.0 / 3.0
    )
    return np.asarray(np.where(tau_arr > 0, width, 0.0), dtype=float)


class WhalleyWilmottPolicy:
    """Trade to the nearest edge of the band ``delta +/- H``; else hold."""

    def __init__(self, K: float, r: float, kappa: float, gamma_ra: float) -> None:
        if gamma_ra <= 0:
            raise ValueError(f"gamma_ra must be > 0, got {gamma_ra}.")
        self.K = float(K)
        self.r = float(r)
        self.kappa = float(kappa)
        self.gamma_ra = float(gamma_ra)
        self.name = f"ww_g{gamma_ra:g}"

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        S = np.array([i["S"] for i in infos], dtype=float)
        delta = np.array([i["bs_delta"] for i in infos], dtype=float)
        pos = np.array([i["hedge_pos"] for i in infos], dtype=float)
        sigma = np.array([i["sigma"] for i in infos], dtype=float)
        tau = np.array([i["tau"] for i in infos], dtype=float)
        h = ww_half_width(S, self.K, self.r, sigma, tau, self.kappa, self.gamma_ra)
        target = np.clip(pos, delta - h, delta + h)
        return np.clip(target, 0.0, 1.0).astype(np.float32)

    def predict(self, obs: np.ndarray, info: dict) -> float:
        return float(self.predict_batch(obs[np.newaxis, :], [info])[0])
