"""Model-consistent marks and the hedge-option instrument in HedgingEnv."""

from __future__ import annotations

import numpy as np
import pytest

from src.baselines import DeltaGammaPolicy, DeltaVegaPolicy, ModelDeltaPolicy
from src.envs.hedging_env import ConfigurationError, HedgingEnv
from src.evaluation.backtest import run_backtest
from src.finance.heston import heston_call_price
from src.training.hyperparams import EnvironmentConfig

HESTON = {"xi": 0.5}


def _rollout(env, policy, seed):
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, done, _, info = env.step(np.atleast_1d(policy(info)))
        assert env.observation_space.contains(obs)
    return info


def test_gbm_marks_unchanged_by_pricing_mode():
    a, b = HedgingEnv(pricing="model"), HedgingEnv(pricing="bs")
    a.reset(seed=3)
    b.reset(seed=3)
    assert np.array_equal(a._option_values, b._option_values)
    assert np.array_equal(a._model_deltas, a._bs_deltas)


def test_heston_marks_use_heston_price_and_variance_path():
    env = HedgingEnv(market_model="heston", market_model_kwargs=HESTON)
    _, info = env.reset(seed=5)
    p = env._heston_params()
    var = env._last_variance_path
    tau = env.T * env.dt
    expected = heston_call_price(
        env.S0, env.K, env.r, tau, var[0], p["kappa"], p["theta"], p["xi"], p["rho"]
    )
    assert env._option_values[0] == pytest.approx(float(expected))
    assert info["sigma"] == pytest.approx(np.sqrt(var[0]))
    assert env._option_values[-1] == max(env.state.price_path[-1] - env.K, 0.0)


@pytest.mark.parametrize("model", ["gbm", "heston", "merton"])
@pytest.mark.parametrize("hedge_option", [False, True])
def test_cash_account_identity_with_model_marks(model, hedge_option):
    kw = HESTON if model == "heston" else {}
    env = HedgingEnv(
        market_model=model, market_model_kwargs=kw, hedge_option=hedge_option, mu=0.1
    )

    def pol(info):
        return [0.4, 0.5] if hedge_option else [0.6]

    info = _rollout(env, pol, seed=2)
    assert info["terminal_pnl"] == pytest.approx(
        env.state.cash - env.state.option_value, abs=1e-9
    )
    assert env.state.option_pos == (0.5 if hedge_option else 0.0)


def test_hedge_option_spaces_costs_and_validation():
    env = HedgingEnv(hedge_option=True, option_cost=0.02)
    assert env.action_space.shape == (2,)
    assert env.observation_space.shape == (9,)
    _, info = env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([0.0, 1.0]))
    assert info["transaction_cost"] == pytest.approx(0.02 * env._greeks["H"][0])
    with pytest.raises(ValueError):
        env.step(np.array([0.5]))
    with pytest.raises(ConfigurationError):
        HedgingEnv(hedge_option=True, cash_account=False)
    with pytest.raises(ConfigurationError):
        HedgingEnv(pricing="sabr")


def test_greek_policies_and_2d_backtest():
    cfg = EnvironmentConfig(
        market_model="heston", market_model_kwargs=HESTON, hedge_option=True
    )
    res = run_backtest(
        [DeltaVegaPolicy(), DeltaGammaPolicy()], cfg, 20, show_progress=False
    )
    assert set(res.episode_df["agent_type"]) == {"delta_vega", "delta_gamma"}
    stock_cfg = EnvironmentConfig(market_model="heston", market_model_kwargs=HESTON)
    one = run_backtest([ModelDeltaPolicy()], stock_cfg, 20, show_progress=False)
    two = run_backtest([DeltaVegaPolicy()], cfg, 20, show_progress=False)
    # Vega hedging cuts Heston P&L dispersion versus stock-only model delta.
    assert two.episode_df["terminal_pnl"].std() < one.episode_df["terminal_pnl"].std()
    legacy = run_backtest([DeltaVegaPolicy()], cfg, 5, show_progress=False, legacy=True)
    assert np.allclose(
        legacy.episode_df["terminal_pnl"], two.episode_df["terminal_pnl"][:5]
    )
