"""Heston (1993) European call prices by Fourier inversion.

Uses Lewis's (2001) single-integral formula

    C = S - sqrt(S K) e^{-r tau / 2} / pi
          * int_0^inf Re[exp(i u x) psi(u - i/2)] / (u^2 + 1/4) du,

with ``x = ln(S/K) + r tau`` and ``psi`` the characteristic function of
``ln(S_T/S) - r tau`` in Albrecher et al.'s "little trap" form (no branch
cuts). The integral is computed with Gauss-Legendre quadrature after the map
``u = L t / (1 - t)``, where the scale ``L`` adapts to ``sqrt(v tau)`` so very
short maturities stay accurate. Everything is vectorised over ``S``, ``v`` and
``tau`` so whole episode paths are priced in one call.

Variance dynamics are assumed identical under the pricing and real-world
measures (no variance risk premium).
"""

from __future__ import annotations

import numpy as np

_N_NODES = 96
_CHUNK = 20_000  # points priced per vectorised block
_T_NODES, _T_WEIGHTS = np.polynomial.legendre.leggauss(_N_NODES)
_T_NODES = 0.5 * (_T_NODES + 1.0)  # map [-1, 1] -> [0, 1]
_T_WEIGHTS = 0.5 * _T_WEIGHTS


def _psi(
    u: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> np.ndarray:
    """Characteristic function of ln(S_T/S) - r tau (little-trap form)."""
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (iu + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * tau)
    C = (kappa * theta / xi**2) * (
        (b - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g))
    )
    D = ((b - d) / xi**2) * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * v)


def _price_live(
    s: np.ndarray,
    K: float,
    r: float,
    t: np.ndarray,
    var: np.ndarray,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> np.ndarray:
    """Lewis-formula prices for points with ``tau > 0``."""
    # Integration scale ~ 1 / std of log-return over the remaining life.
    vbar = np.maximum(0.5 * (var + theta), 1e-4)
    L = 1.0 / np.sqrt(vbar * t)
    tn = _T_NODES[None, :]
    u = L[:, None] * tn / (1.0 - tn)
    jac = L[:, None] / (1.0 - tn) ** 2
    x = np.log(s / K) + r * t
    psi = _psi(u - 0.5j, var[:, None], t[:, None], kappa, theta, xi, rho)
    integrand = np.real(np.exp(1j * u * x[:, None]) * psi) / (u * u + 0.25)
    integral = (integrand * jac * _T_WEIGHTS[None, :]).sum(axis=1)
    price = s - np.sqrt(s * K) * np.exp(-0.5 * r * t) / np.pi * integral
    lower = np.maximum(s - K * np.exp(-r * t), 0.0)
    return np.asarray(np.clip(price, lower, s))


def heston_call_price(
    S: np.ndarray | float,
    K: float,
    r: float,
    tau: np.ndarray | float,
    v: np.ndarray | float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> np.ndarray:
    """Heston call price; broadcasts ``S``, ``tau`` and ``v`` together."""
    S_b, tau_b, v_b = np.broadcast_arrays(
        np.asarray(S, dtype=float),
        np.asarray(tau, dtype=float),
        np.asarray(v, dtype=float),
    )
    shape = S_b.shape
    S_f, tau_f, v_f = S_b.ravel(), tau_b.ravel(), np.maximum(v_b.ravel(), 0.0)
    out = np.maximum(S_f - K, 0.0)  # tau == 0: intrinsic value
    live = tau_f > 0
    idx = np.flatnonzero(live)
    # Chunk to bound memory: each point needs a row of quadrature nodes.
    for start in range(0, idx.size, _CHUNK):
        sel = idx[start : start + _CHUNK]
        out[sel] = _price_live(
            S_f[sel], K, r, tau_f[sel], v_f[sel], kappa, theta, xi, rho
        )
    return out.reshape(shape)


def heston_call_delta_vega(
    S: np.ndarray | float,
    K: float,
    r: float,
    tau: np.ndarray | float,
    v: np.ndarray | float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference ``dC/dS`` and ``dC/dv`` (variance sensitivity)."""
    S_arr = np.asarray(S, dtype=float)
    v_arr = np.maximum(np.asarray(v, dtype=float), 1e-6)
    hS = 1e-3 * S_arr
    hv = np.maximum(1e-3 * v_arr, 1e-6)
    args = (kappa, theta, xi, rho)
    delta = (
        heston_call_price(S_arr + hS, K, r, tau, v_arr, *args)
        - heston_call_price(S_arr - hS, K, r, tau, v_arr, *args)
    ) / (2.0 * hS)
    vega_v = (
        heston_call_price(S_arr, K, r, tau, v_arr + hv, *args)
        - heston_call_price(S_arr, K, r, tau, v_arr - hv, *args)
    ) / (2.0 * hv)
    return np.clip(delta, 0.0, 1.0), vega_v
