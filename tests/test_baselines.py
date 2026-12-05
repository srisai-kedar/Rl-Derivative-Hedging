"""Whalley-Wilmott no-trade band baseline."""

from __future__ import annotations

import numpy as np
import pytest

from src.baselines.whalley_wilmott import WhalleyWilmottPolicy, ww_half_width
from src.envs.hedging_env import HedgingEnv


def test_half_width_shrinks_with_risk_aversion_and_vanishes_at_expiry():
    widths = [
        ww_half_width(100.0, 100.0, 0.05, 0.2, 0.1, 0.001, g) for g in (0.1, 1, 10)
    ]
    assert widths[0] > widths[1] > widths[2] > 0
    assert float(ww_half_width(100.0, 100.0, 0.05, 0.2, 0.0, 0.001, 1.0)) == 0.0
    assert float(ww_half_width(100.0, 100.0, 0.05, 0.2, 0.1, 0.0, 1.0)) == 0.0


def test_invalid_risk_aversion_rejected():
    with pytest.raises(ValueError):
        WhalleyWilmottPolicy(100.0, 0.05, 0.001, 0.0)
    with pytest.raises(ValueError):
        ww_half_width(100.0, 100.0, 0.05, 0.2, 0.1, 0.001, -1.0)


def test_policy_holds_inside_band_and_snaps_to_edge_outside():
    pol = WhalleyWilmottPolicy(K=100.0, r=0.05, kappa=0.001, gamma_ra=1.0)
    base = {"S": 100.0, "bs_delta": 0.5, "sigma": 0.2, "tau": 0.1}
    h = float(ww_half_width(100.0, 100.0, 0.05, 0.2, 0.1, 0.001, 1.0))
    obs = np.zeros(7, dtype=np.float32)
    assert pol.predict(obs, {**base, "hedge_pos": 0.5 + h / 2}) == pytest.approx(
        0.5 + h / 2, abs=1e-6
    )
    assert pol.predict(obs, {**base, "hedge_pos": 0.9}) == pytest.approx(
        0.5 + h, abs=1e-6
    )
    assert pol.predict(obs, {**base, "hedge_pos": 0.0}) == pytest.approx(
        0.5 - h, abs=1e-6
    )
    assert pol.name == "ww_g1"


def test_band_trades_less_than_delta_in_env():
    env = HedgingEnv(kappa=0.002)
    pol = WhalleyWilmottPolicy(env.K, env.r, env.kappa, gamma_ra=1.0)
    ww_cost, bs_cost = [], []
    for seed in range(30):
        for store, use_ww in ((ww_cost, True), (bs_cost, False)):
            obs, info = env.reset(seed=seed)
            done = False
            while not done:
                a = pol.predict(obs, info) if use_ww else info["bs_delta"]
                obs, _, done, _, info = env.step(np.array([a]))
            store.append(info["total_cost"])
    assert np.mean(ww_cost) < np.mean(bs_cost)
