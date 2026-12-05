"""Heston and Merton pricers: limits, parity bounds and Monte Carlo checks."""

from __future__ import annotations

import numpy as np
import pytest

from src.finance.black_scholes import call_delta, call_price
from src.finance.heston import heston_call_delta_vega, heston_call_price
from src.finance.merton import merton_call_delta, merton_call_price

S = np.array([80.0, 90.0, 100.0, 110.0, 120.0])


@pytest.mark.parametrize("tau", [1 / 252, 30 / 252, 1.0])
def test_heston_reduces_to_black_scholes_without_vol_of_vol(tau):
    h = heston_call_price(S, 100.0, 0.05, tau, 0.04, 2.0, 0.04, 1e-4, 0.0)
    assert np.allclose(h, call_price(S, 100.0, 0.05, 0.2, tau), atol=1e-5)


def test_heston_matches_monte_carlo():
    rng = np.random.default_rng(0)
    n, steps, T = 200_000, 200, 30 / 252
    kappa, theta, xi, rho, v0, r = 2.0, 0.04, 0.3, -0.7, 0.04, 0.05
    dt = T / steps
    ln_s = np.full(n, np.log(100.0))
    v = np.full(n, v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0.0)
        ln_s += (r - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = vp + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    for K in (90.0, 100.0, 110.0):
        pay = np.exp(-r * T) * np.maximum(np.exp(ln_s) - K, 0.0)
        se = pay.std() / np.sqrt(n)
        model = float(heston_call_price(100.0, K, r, T, v0, kappa, theta, xi, rho))
        assert abs(model - pay.mean()) < 4 * se


def test_heston_bounds_intrinsic_and_greeks():
    args = (2.0, 0.04, 0.5, -0.7)
    p = heston_call_price(S, 100.0, 0.05, 0.1, 0.04, *args)
    assert np.all(p >= np.maximum(S - 100.0 * np.exp(-0.005), 0.0) - 1e-12)
    assert np.all(p <= S)
    assert np.array_equal(
        heston_call_price(S, 100.0, 0.05, 0.0, 0.04, *args), np.maximum(S - 100.0, 0)
    )
    delta, vega_v = heston_call_delta_vega(S, 100.0, 0.05, 0.1, 0.04, *args)
    assert np.all(np.diff(delta) > 0) and np.all((delta >= 0) & (delta <= 1))
    assert np.all(vega_v > 0)


def test_merton_reduces_to_black_scholes_without_jumps():
    tau = 30 / 252
    m = merton_call_price(S, 100.0, 0.05, tau, 0.2, 0.0, -0.05, 0.1)
    assert np.allclose(m, call_price(S, 100.0, 0.05, 0.2, tau))
    d = merton_call_delta(S, 100.0, 0.05, tau, 0.2, 0.0, -0.05, 0.1)
    assert np.allclose(d, call_delta(S, 100.0, 0.05, 0.2, tau))


def test_merton_matches_monte_carlo():
    rng = np.random.default_rng(1)
    n, T, r = 400_000, 30 / 252, 0.05
    lam, mu_j, s_j, sig = 1.0, -0.05, 0.1, 0.2
    m = np.exp(mu_j + 0.5 * s_j**2) - 1
    k = rng.poisson(lam * T, n)
    jumps = rng.normal(mu_j * k, s_j * np.sqrt(k))
    s_t = 100 * np.exp(
        (r - lam * m - 0.5 * sig**2) * T
        + sig * np.sqrt(T) * rng.standard_normal(n)
        + jumps
    )
    for K in (90.0, 100.0, 110.0):
        pay = np.exp(-r * T) * np.maximum(s_t - K, 0.0)
        model = float(merton_call_price(100.0, K, r, T, sig, lam, mu_j, s_j))
        assert abs(model - pay.mean()) < 4 * pay.std() / np.sqrt(n)
