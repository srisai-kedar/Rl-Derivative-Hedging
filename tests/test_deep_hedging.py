"""Deep hedging: pathwise P&L must match the environment exactly."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.envs.hedging_env import HedgingEnv
from src.training.deep_hedging import (
    DeepHedgeConfig,
    DeepHedgePolicy,
    HedgeNet,
    load_deep_hedger,
    pathwise_pnl,
    risk_loss,
    save_deep_hedger,
    simulate_batch,
    simulate_model_batch,
    train_deep_hedger,
)
from src.training.hyperparams import EnvironmentConfig


@pytest.fixture
def env_cfg() -> EnvironmentConfig:
    return EnvironmentConfig(mu=0.1, kappa=0.002)


@pytest.mark.parametrize("liquidate", [True, False])
def test_pathwise_pnl_matches_environment(env_cfg, liquidate):
    env_cfg.liquidate_at_expiry = liquidate
    torch.manual_seed(0)
    model = HedgeNet(16)
    policy = DeepHedgePolicy(model, env_cfg.K, env_cfg.T, env_cfg.dt, "dh_test")
    env = HedgingEnv(**env_cfg.as_dict())
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, done, _, info = env.step(np.array([policy.predict(obs, info)]))
        batch = {
            "S": env.state.price_path[None, :],
            "C": env._option_values[None, :],
            "delta": env._model_deltas[None, :],
            "vol": env._vols[None, :],
        }
        with torch.no_grad():
            pnl = float(pathwise_pnl(model, env_cfg, batch)[0])
        assert pnl == pytest.approx(info["terminal_pnl"], abs=1e-3)


def test_simulated_paths_have_requested_drift(env_cfg):
    b = simulate_batch(env_cfg, 20000, np.random.default_rng(0))
    log_ret = np.log(b["S"][:, -1] / b["S"][:, 0])
    horizon = env_cfg.T * env_cfg.dt
    expected = (0.1 - 0.5 * env_cfg.sigma**2) * horizon
    assert log_ret.mean() == pytest.approx(expected, abs=0.003)
    assert b["S"].shape == (20000, env_cfg.T + 1)


@pytest.mark.parametrize("objective", ["mean_variance", "cvar"])
def test_short_training_reduces_loss(env_cfg, objective):
    cfg = DeepHedgeConfig(objective=objective, lam=1.0, n_iters=40, batch_size=512)
    model, history = train_deep_hedger(env_cfg, cfg)
    assert np.mean(history[-5:]) < np.mean(history[:5])
    policy = DeepHedgePolicy(model, env_cfg.K, env_cfg.T, env_cfg.dt, "dh")
    infos = [
        {"S": s, "tau": 0.05, "sigma": 0.2, "hedge_pos": 0.3, "model_delta": 0.5}
        for s in (80.0, 100.0, 120.0)
    ]
    out = policy.predict_batch(np.zeros((3, 7)), infos)
    assert out.shape == (3,) and np.all((out >= 0) & (out <= 1))


def test_save_load_roundtrip(tmp_path):
    cfg = DeepHedgeConfig(hidden=8)
    model = HedgeNet(8)
    path = str(tmp_path / "dh.pt")
    save_deep_hedger(model, cfg, path)
    loaded, loaded_cfg = load_deep_hedger(path)
    assert loaded_cfg == cfg
    for a, b in zip(
        model.state_dict().values(), loaded.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)


def test_config_and_env_validation(env_cfg):
    with pytest.raises(ValueError):
        DeepHedgeConfig(objective="sharpe")
    with pytest.raises(ValueError):
        DeepHedgeConfig(alpha=1.5)
    legacy = EnvironmentConfig(cash_account=False)
    with pytest.raises(ValueError):
        train_deep_hedger(legacy, DeepHedgeConfig(n_iters=1))
    with pytest.raises(ValueError):
        simulate_model_batch(
            EnvironmentConfig(randomise_params=True, market_model="heston"),
            4,
            np.random.default_rng(0),
        )
    gbm = simulate_model_batch(
        EnvironmentConfig(randomise_params=True, hedge_option=True),
        4,
        np.random.default_rng(0),
    )
    assert gbm["H"].shape == gbm["S"].shape and gbm["rv"].shape == gbm["S"].shape


@pytest.mark.parametrize("model", ["heston", "merton"])
def test_model_dataset_matches_environment_marks(model):
    kw = {"xi": 0.5} if model == "heston" else {}
    cfg = EnvironmentConfig(
        market_model=model, market_model_kwargs=kw, hedge_option=True
    )
    data = simulate_model_batch(cfg, 64, np.random.default_rng(0))
    assert data["S"].shape == (64, cfg.T + 1) and "H" in data
    assert np.all(np.isfinite(data["C"])) and np.all(np.isfinite(data["H"]))
    assert np.allclose(data["C"][:, -1], np.maximum(data["S"][:, -1] - cfg.K, 0))
    spec = DeepHedgeConfig(n_iters=15, batch_size=64)
    net, hist = train_deep_hedger(cfg, spec, dataset=data)
    assert net.hedge_option and np.isfinite(hist[-1])
    pol = DeepHedgePolicy(net, cfg.K, cfg.T, cfg.dt, "dh2")
    from src.envs.hedging_env import HedgingEnv

    env = HedgingEnv(**cfg.as_dict())
    obs, info = env.reset(seed=0)
    act = pol.predict(obs, info)
    assert np.shape(act) == (2,) and -1 <= act[0] <= 1 and 0 <= act[1] <= 2


def test_cvar_loss_equals_empirical_cvar_of_losses():
    pnl = torch.as_tensor(np.random.default_rng(0).standard_normal(20_000) * 3 - 5)
    loss = float(risk_loss(pnl, DeepHedgeConfig(objective="cvar", lam=0.0)))
    worst = np.sort(pnl.numpy())[:1000]
    assert loss == pytest.approx(-worst.mean(), rel=1e-3)


def test_cvar_gradient_only_flows_through_the_tail():
    pnl = torch.arange(100, dtype=torch.float64, requires_grad=True)
    risk_loss(pnl, DeepHedgeConfig(objective="cvar", lam=0.0)).backward()
    assert pnl.grad is not None
    assert torch.all(pnl.grad[:4] < 0) and torch.all(pnl.grad[6:] == 0)
