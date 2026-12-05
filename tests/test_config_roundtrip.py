"""New environment switches survive YAML -> dataclass -> HedgingEnv."""

from __future__ import annotations

import textwrap

from src.envs.hedging_env import HedgingEnv
from src.training.hyperparams import EnvironmentConfig, load_config


def test_defaults_use_self_financing_accounting():
    cfg = EnvironmentConfig()
    assert (
        cfg.risk_aversion,
        cfg.liquidate_at_expiry,
        cfg.include_financing,
        cfg.cash_account,
        cfg.mu,
    ) == (0.0, True, False, True, None)
    env = HedgingEnv(**cfg.as_dict())
    assert env.risk_aversion == 0.0
    assert env.cash_account and env.liquidate_at_expiry
    assert env.mu == env.r


def test_yaml_values_reach_the_environment(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        textwrap.dedent("""
        run: {name: t, seed: 1, total_timesteps: 10, n_envs: 1}
        environment:
          risk_aversion: 0.5
          liquidate_at_expiry: true
          include_financing: true
          cash_account: false
          mu: 0.12
        callbacks: {eval_seed_base: 10000}
    """)
    )
    cfg = load_config(str(p))
    env = HedgingEnv(**cfg.environment.as_dict())
    assert (env.risk_aversion, env.liquidate_at_expiry, env.include_financing) == (
        0.5,
        True,
        True,
    )
    assert (env.cash_account, env.mu) == (False, 0.12)
    assert cfg.callbacks.eval_seed_base == 10_000
