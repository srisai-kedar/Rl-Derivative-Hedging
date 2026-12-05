"""Merton (1976) jump-diffusion call prices by the Poisson-weighted BS series.

    C = sum_n exp(-lam' tau) (lam' tau)^n / n! * BS(S, K, r_n, sigma_n, tau)

with ``m = exp(mu_J + sigma_J^2 / 2) - 1``, ``lam' = lam (1 + m)``,
``sigma_n^2 = sigma^2 + n sigma_J^2 / tau`` and
``r_n = r - lam m + n ln(1 + m) / tau``. Jump risk is assumed unpriced, so the
pricing measure uses the simulator's jump parameters.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from src.finance.black_scholes import call_delta, call_price

_N_TERMS = 40


def _series_terms(
    tau: np.ndarray, sigma: float, lam: float, mu_J: float, sigma_J: float, r: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.exp(mu_J + 0.5 * sigma_J**2) - 1.0
    n = np.arange(_N_TERMS).reshape((-1,) + (1,) * tau.ndim)
    t = np.maximum(tau, 1e-12)
    weights = poisson.pmf(n, lam * (1.0 + m) * t)
    sigma_n = np.sqrt(sigma**2 + n * sigma_J**2 / t)
    r_n = r - lam * m + n * np.log1p(m) / t
    return weights, sigma_n, r_n


def merton_call_price(
    S: np.ndarray | float,
    K: float,
    r: float,
    tau: np.ndarray | float,
    sigma: float,
    lam: float,
    mu_J: float,
    sigma_J: float,
) -> np.ndarray:
    """Merton call price; broadcasts ``S`` and ``tau``."""
    S_b, tau_b = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    w, sig_n, r_n = _series_terms(tau_b, sigma, lam, mu_J, sigma_J, r)
    # BS with rate r_n discounts at r_n; the series form needs exp(-r tau).
    bs = call_price(S_b[None], K, r_n, sig_n, tau_b[None])
    price = (w * bs * np.exp((r_n - r) * tau_b[None])).sum(axis=0)
    return np.asarray(np.where(tau_b > 0, price, np.maximum(S_b - K, 0.0)))


def merton_call_delta(
    S: np.ndarray | float,
    K: float,
    r: float,
    tau: np.ndarray | float,
    sigma: float,
    lam: float,
    mu_J: float,
    sigma_J: float,
) -> np.ndarray:
    """Merton call delta (Poisson-weighted BS deltas)."""
    S_b, tau_b = np.broadcast_arrays(np.asarray(S, float), np.asarray(tau, float))
    w, sig_n, r_n = _series_terms(tau_b, sigma, lam, mu_J, sigma_J, r)
    t = np.maximum(tau_b, 1e-8)
    d = call_delta(S_b[None], K, r_n, sig_n, t[None])
    delta = (w * d * np.exp((r_n - r) * tau_b[None])).sum(axis=0)
    return np.asarray(np.clip(delta, 0.0, 1.0))
