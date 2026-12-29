"""Holm correction, paired bootstrap tests and the paired robustness grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.backtest import BSDeltaPolicy, ZeroHedgePolicy
from src.evaluation.robustness import (
    apply_holm,
    paired_tests,
    robustness_paired_tests,
    verdict_counts,
)
from src.evaluation.uncertainty import (
    holm_adjust,
    holm_columns,
    paired_bootstrap_test,
    stat_mean,
    stat_std,
)
from src.training.hyperparams import EnvironmentConfig


def _holm_reference(p: np.ndarray) -> np.ndarray:
    """Textbook step-down Holm, written independently of the implementation."""
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def test_holm_matches_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_reference_and_is_monotone(seed):
    p = np.random.default_rng(seed).uniform(0, 0.2, size=40)
    adj = holm_adjust(p)
    np.testing.assert_allclose(adj, _holm_reference(p))
    assert np.all(adj >= p)
    assert np.all(adj <= 1.0)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-15)


def test_holm_handles_nan_and_validates():
    adj = holm_adjust([0.01, np.nan, 0.02])
    assert np.isnan(adj[1])
    np.testing.assert_allclose(adj[[0, 2]], [0.02, 0.02])
    assert holm_adjust([np.nan]).shape == (1,)
    with pytest.raises(ValueError):
        holm_adjust([0.5, 1.5])
    with pytest.raises(ValueError):
        holm_adjust([[0.1, 0.2]])


def test_holm_controls_fwer_under_global_null():
    rng = np.random.default_rng(0)
    rejections = [
        (holm_adjust(rng.uniform(size=20)) <= 0.05).any() for _ in range(2000)
    ]
    assert np.mean(rejections) <= 0.06


def test_holm_columns_treats_table_as_one_family():
    df = pd.DataFrame({"p_a": [0.01, 0.2], "p_b": [0.02, 0.04]})
    out = holm_columns(df, ["p_a", "p_b"])
    np.testing.assert_allclose(
        out[["p_holm_a", "p_holm_b"]].to_numpy().ravel(),
        holm_adjust(df.to_numpy().ravel()),
    )
    assert holm_columns(df, []).equals(df)


def test_paired_bootstrap_test_detects_shift_and_not_noise():
    rng = np.random.default_rng(1)
    base = rng.normal(size=400)
    shifted = paired_bootstrap_test(base + 0.3, base, stat_mean, n_boot=500)
    assert shifted["diff"] == pytest.approx(0.3)
    assert shifted["p"] < 1e-6
    assert shifted["lo"] < 0.3 < shifted["hi"]
    same = paired_bootstrap_test(base, base, stat_std, n_boot=500)
    assert same["diff"] == 0.0 and same["p"] == 1.0
    noise = paired_bootstrap_test(rng.normal(size=400), base, stat_mean, n_boot=500)
    assert noise["p"] > 0.01
    with pytest.raises(ValueError):
        paired_bootstrap_test(base, base[:-1])


def _episodes(diff_cvar: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 300
    pnl = rng.normal(size=n)
    rows = []
    for agent, scale, cost in (("bs_delta", 1.0, 0.3), ("tight", 0.5, 0.2)):
        for seed in range(n):
            rows.append(
                {
                    "agent_type": agent,
                    "seed": seed,
                    "terminal_pnl": scale * pnl[seed],
                    "total_cost": cost + 0.01 * rng.normal(),
                }
            )
    return pd.DataFrame(rows)


def test_paired_tests_and_verdicts():
    tests = apply_holm(paired_tests(_episodes(), "bs_delta", n_boot=300))
    assert set(tests["metric"]) == {"std_pnl", "cvar_95", "mean_cost"}
    assert (tests["verdict"] == "better").all()
    counts = verdict_counts(tests)
    assert list(counts.columns) == ["agent_type", "metric", "better", "worse", "n.s."]
    assert counts["better"].sum() == 3
    with pytest.raises(ValueError):
        paired_tests(_episodes(), "missing", n_boot=300)
    with pytest.raises(ValueError):
        paired_tests(_episodes(), "bs_delta", metrics=["sharpe"], n_boot=300)


def test_apply_holm_marks_worse_direction():
    df = pd.DataFrame(
        {"p": [1e-6, 1e-6, 0.5], "improves": [1, -1, 1], "metric": ["x"] * 3}
    )
    out = apply_holm(df)
    assert out["verdict"].tolist() == ["better", "worse", "n.s."]


def test_robustness_paired_tests_small_grid():
    base = EnvironmentConfig(mu=0.1)
    tests, episodes = robustness_paired_tests(
        [BSDeltaPolicy(), ZeroHedgePolicy()],
        base,
        kappa_values=[0.0, 0.002],
        sigma_values=[0.2],
        n_episodes=60,
        n_boot=200,
        show_progress=False,
    )
    assert len(tests) == 2 * 3
    assert set(episodes[["sigma", "kappa"]].itertuples(index=False)) == {
        (0.2, 0.0),
        (0.2, 0.002),
    }
    std = tests[tests["metric"] == "std_pnl"]
    assert (std["verdict"] == "worse").all()
    cost0 = tests[(tests["metric"] == "mean_cost") & (tests["kappa"] == 0.0)]
    assert cost0["verdict"].item() == "n.s."


def test_paired_table_compares_each_pair_once_and_adjusts_all_tests():
    from src.evaluation.uncertainty import paired_bootstrap_diff, paired_table

    rng = np.random.default_rng(0)
    base = rng.standard_normal(200)
    frames = [
        pd.DataFrame(
            {
                "agent_type": name,
                "seed": np.arange(200),
                "terminal_pnl": base * scale,
                "total_cost": rng.uniform(size=200),
            }
        )
        for name, scale in (("ref1", 1.0), ("ref2", 2.0), ("x", 0.5))
    ]

    def diff(a, b, fn):
        return paired_bootstrap_diff(a, b, fn, 500)

    table = paired_table(pd.concat(frames), ["ref1", "ref2", "ref1"], diff)
    assert len(table) == 3  # ref1-ref2 once, x-ref1, x-ref2
    x = table[(table["agent_type"] == "x") & (table["versus"] == "ref1")].iloc[0]
    assert x["d_std"] < 0 and x["d_cvar_95"] > 0
    assert (table["p_holm_std"] >= table["p_std"]).all()
    with pytest.raises(ValueError):
        paired_table(pd.concat(frames), ["nope"], diff)
