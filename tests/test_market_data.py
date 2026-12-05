"""Market data windows, the historical replay env and the block bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baselines import DeltaVegaPolicy, RealizedVolDeltaPolicy
from src.data import load_market_data, make_windows
from src.envs.hedging_env import ConfigurationError, HedgingEnv
from src.envs.historical_env import HistoricalHedgingEnv
from src.evaluation.backtest import BSDeltaPolicy, run_backtest
from src.evaluation.uncertainty import block_bootstrap_diff, stat_mean, stat_std
from src.finance.black_scholes import call_price
from src.training.hyperparams import EnvironmentConfig


@pytest.fixture(scope="module")
def market() -> pd.DataFrame:
    return load_market_data()


def test_bundled_data_is_clean(market):
    assert market.index.is_monotonic_increasing
    assert market.index[0].year == 1999 and market.index[-1].year == 2018
    assert len(market) > 5000
    assert market["vix"].between(5, 100).all()


def test_windows_are_rescaled_and_respect_dates(market):
    w = make_windows(market, T=30, stride=5, start="2009-01-01", end="2010-12-31")
    assert w.prices.shape[1] == 31 and np.allclose(w.prices[:, 0], 100.0)
    assert w.start_dates[0] >= np.datetime64("2009-01-01")
    last_day = market.index.get_loc(pd.Timestamp(w.start_dates[-1])) + 30
    assert market.index[last_day] <= pd.Timestamp("2010-12-31")
    i = market.index.get_loc(pd.Timestamp(w.start_dates[0]))
    assert w.implied_vol[0, 0] == pytest.approx(market["vix"].iloc[i] / 100)
    # Realized vol on the window's first day uses only the prior 20 returns.
    rets = np.log(market["spx"]).diff().iloc[i - 19 : i + 1]
    assert w.realized_vol[0, 0] == pytest.approx(rets.std(ddof=1) * np.sqrt(252))
    with pytest.raises(ValueError):
        make_windows(market, start="2018-12-20")


def test_load_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("date,spx,vix\n2020-01-01,100,-1\n")
    with pytest.raises(ValueError):
        load_market_data(str(p))


def test_historical_env_marks_with_vix_and_keeps_accounting(market):
    w = make_windows(market, T=30, stride=50, start="2009-01-01", end="2012-12-31")
    env = HistoricalHedgingEnv(w, r=0.02, hedge_option=True)
    _, info = env.reset(seed=2)
    tau = env.T * env.dt
    expected = call_price(100.0, env.K, 0.02, w.implied_vol[2, 0], tau)
    assert env._option_values[0] == pytest.approx(float(expected))
    assert info["sigma"] == pytest.approx(w.implied_vol[2, 0])
    assert info["realized_vol"] == pytest.approx(w.realized_vol[2, 0])
    assert np.array_equal(env.state.price_path, w.prices[2])
    done = False
    while not done:
        _, _, done, _, info = env.step(np.array([0.3, 0.4]))
    assert info["terminal_pnl"] == pytest.approx(
        env.state.cash - env.state.option_value
    )
    with pytest.raises(ValueError):
        env.reset(seed=len(w))
    with pytest.raises(ConfigurationError):
        HistoricalHedgingEnv(w, T=10)


def test_backtest_with_env_factory(market):
    w = make_windows(market, T=30, stride=100, start="2009-01-01")
    cfg = EnvironmentConfig(r=0.02)
    res = run_backtest(
        [BSDeltaPolicy(), RealizedVolDeltaPolicy(100.0, 0.02)],
        cfg,
        len(w),
        show_progress=False,
        env_factory=lambda: HistoricalHedgingEnv(w, **cfg.as_dict()),
    )
    cfg2 = EnvironmentConfig(r=0.02, hedge_option=True)
    res2 = run_backtest(
        [DeltaVegaPolicy()],
        cfg2,
        len(w),
        show_progress=False,
        env_factory=lambda: HistoricalHedgingEnv(w, **cfg2.as_dict()),
    )
    assert len(res.episode_df) == 2 * len(w) and len(res2.episode_df) == len(w)
    assert res.episode_df["terminal_pnl"].notna().all()


def test_realized_vol_feature_in_simulated_env():
    env = HedgingEnv(observation_mode="full_rv", sigma=0.25)
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and info["realized_vol"] == pytest.approx(0.25)
    path = env.state.price_path
    _, _, _, _, info = env.step(np.array([0.5]))
    r2 = np.log(path[1] / path[0]) ** 2 / env.dt
    assert info["realized_vol"] == pytest.approx(np.sqrt(0.94 * 0.0625 + 0.06 * r2))


def test_block_bootstrap_diff():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 400)
    ci, p = block_bootstrap_diff(a, 0.5 * a, stat_std, block=6, n_boot=2000)
    assert ci.lo < ci.point < ci.hi and ci.lo > 0 and p < 0.01
    ci0, p0 = block_bootstrap_diff(a, a, stat_mean, block=6, n_boot=500)
    assert ci0.point == 0.0 and p0 == 1.0
    with pytest.raises(ValueError):
        block_bootstrap_diff(a, a[:10])
    with pytest.raises(ValueError):
        block_bootstrap_diff(a, a, block=0)
