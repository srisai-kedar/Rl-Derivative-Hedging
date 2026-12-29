"""Cost-aware option hedges and their training-set tuner."""

from __future__ import annotations

import numpy as np
import pytest

from src.baselines import BandedGreekPolicy, DeltaVegaPolicy, StaticOptionPolicy
from src.baselines.tuning import policy_pathwise_pnl, tune_banded_hedges
from src.evaluation.backtest import run_backtest
from src.training.deep_hedging import simulate_model_batch
from src.training.hyperparams import EnvironmentConfig


@pytest.fixture(scope="module")
def env_cfg() -> EnvironmentConfig:
    return EnvironmentConfig(
        mu=0.1,
        market_model="merton",
        hedge_option=True,
        market_model_kwargs={"lam": 1.0, "mu_J": -0.05, "sigma_J": 0.1},
    )


@pytest.fixture(scope="module")
def batch(env_cfg):
    return simulate_model_batch(env_cfg, 400, np.random.default_rng(1))


def test_zero_bands_reproduce_the_daily_delta_vega_hedge(env_cfg):
    policies = [DeltaVegaPolicy(), BandedGreekPolicy("vega", 0.0, 0.0)]
    df = run_backtest(policies, env_cfg, 5, show_progress=False).episode_df
    wide = df.pivot(index="seed", columns="agent_type", values="terminal_pnl")
    assert np.allclose(wide["delta_vega"], wide["delta_vega_band"], atol=1e-4)


@pytest.mark.parametrize(
    "policy", [BandedGreekPolicy("gamma", 0.2, 0.05), StaticOptionPolicy(0.7, 0.05)]
)
def test_pathwise_accounting_matches_the_environment(env_cfg, policy):
    from src.envs.hedging_env import HedgingEnv

    env = HedgingEnv(**env_cfg.as_dict())
    for seed in range(4):
        obs, info = env.reset(seed=seed)
        # Rebuild this episode as a one-path batch from the env's own marks.
        g = env._greeks
        one = {
            "S": env.state.price_path[None],
            "C": env._option_values[None],
            "delta": env._model_deltas[None],
            **{k: v[None] for k, v in g.items()},
        }
        pnl, cost = policy_pathwise_pnl(policy, env_cfg, one)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy.predict(obs, info))
        assert pnl[0] == pytest.approx(info["terminal_pnl"], abs=1e-4)
        assert cost[0] == pytest.approx(info["total_cost"], abs=1e-4)


def test_static_option_position_never_changes(batch):
    pol = StaticOptionPolicy(0.6, 0.1)
    state = {k: np.zeros(3) for k in pol.state_keys}
    assert np.all(pol.targets(state)[1] == 0.6)


def test_tuner_picks_the_best_training_cvar_per_family(env_cfg, batch):
    tuned = tune_banded_hedges(
        env_cfg,
        batch,
        option_bands=(0.0, 0.2),
        stock_bands=(0.0, 0.05),
        static_sizes=(0.5, 1.0),
    )
    assert [p.name for p in tuned.policies] == [
        "delta_vega_band",
        "delta_gamma_band",
        "static_option",
    ]
    chosen = tuned.grid[tuned.grid["selected"]]
    assert len(chosen) == 3
    for name, sub in tuned.grid.groupby("agent_type"):
        top = chosen.loc[chosen["agent_type"] == name, "train_cvar_95"].item()
        assert top == sub["train_cvar_95"].max()
    assert tuned.best in {p.name for p in tuned.policies}


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        BandedGreekPolicy("theta", 0.1, 0.1)
    with pytest.raises(ValueError):
        BandedGreekPolicy("vega", -0.1, 0.1)
    with pytest.raises(ValueError):
        StaticOptionPolicy(3.0, 0.1)
    with pytest.raises(ValueError):
        StaticOptionPolicy(0.5, -0.1)
