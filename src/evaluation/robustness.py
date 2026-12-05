"""Paired, multiplicity-corrected comparisons over the volatility/cost grid.

``run_robustness_sweep`` reports point metrics per grid cell, which invites
reading noise as signal: with 36 cells, several policies and several metrics
there are hundreds of implicit comparisons. This module runs every policy on
the same seeds in every cell, tests each candidate against a baseline with a
paired bootstrap, and Holm-adjusts the whole family so that a "significant"
cell survives a family-wise error rate of ``alpha``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.evaluation.backtest import HedgingPolicy, run_backtest
from src.evaluation.uncertainty import (
    StatFn,
    holm_adjust,
    make_stat_cvar,
    paired_bootstrap_test,
    stat_mean,
    stat_std,
)
from src.training.hyperparams import EnvironmentConfig

# metric -> (episode column, statistic, +1 if higher is better else -1)
TEST_METRICS: dict[str, tuple[str, StatFn, int]] = {
    "std_pnl": ("terminal_pnl", stat_std, -1),
    "cvar_95": ("terminal_pnl", make_stat_cvar(0.05), +1),
    "mean_cost": ("total_cost", stat_mean, -1),
}


def _paired_columns(
    episode_df: pd.DataFrame, agent: str, baseline: str, column: str
) -> tuple[np.ndarray, np.ndarray]:
    wide = episode_df.pivot(index="seed", columns="agent_type", values=column)
    wide = wide[[agent, baseline]].dropna()
    return wide[agent].to_numpy(), wide[baseline].to_numpy()


def paired_tests(
    episode_df: pd.DataFrame,
    baseline: str,
    metrics: Sequence[str] = tuple(TEST_METRICS),
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Test every other policy in ``episode_df`` against ``baseline``.

    Rows hold ``diff = stat(agent) - stat(baseline)``, its CI, SE and raw
    two-sided p-value. ``improves`` is +1 when the difference points in the
    better direction for that metric and -1 otherwise.
    """
    unknown = set(metrics) - set(TEST_METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics {sorted(unknown)}; use {list(TEST_METRICS)}")
    agents = [a for a in episode_df["agent_type"].unique() if a != baseline]
    if baseline not in set(episode_df["agent_type"]):
        raise ValueError(f"Baseline '{baseline}' not in episode_df")
    rows = []
    for agent in agents:
        for metric in metrics:
            column, fn, sign = TEST_METRICS[metric]
            a, b = _paired_columns(episode_df, agent, baseline, column)
            res = paired_bootstrap_test(a, b, fn, n_boot, alpha, seed)
            rows.append(
                {
                    "agent_type": agent,
                    "versus": baseline,
                    "metric": metric,
                    **res,
                    "improves": int(np.sign(res["diff"]) * sign),
                    "n": a.size,
                }
            )
    return pd.DataFrame(rows)


def apply_holm(tests: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Add ``p_holm`` and a ``verdict`` (better / worse / n.s.) column.

    The whole table is one family. That is deliberately conservative: a cell
    counts as a win only if it would survive every comparison reported.
    """
    out = tests.copy()
    out["p_holm"] = holm_adjust(out["p"].to_numpy())
    sig = out["p_holm"] <= alpha
    out["verdict"] = np.where(
        ~sig, "n.s.", np.where(out["improves"] > 0, "better", "worse")
    )
    return out


def robustness_paired_tests(
    policies: list[HedgingPolicy],
    base_config: EnvironmentConfig,
    kappa_values: Sequence[float],
    sigma_values: Sequence[float],
    baseline: str = "bs_delta",
    n_episodes: int = 500,
    metrics: Sequence[str] = tuple(TEST_METRICS),
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed_offset: int = 0,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired tests vs ``baseline`` in every (sigma, kappa) cell, Holm-adjusted.

    Returns ``(tests, episodes)``: the long test table with ``p_holm`` and
    ``verdict``, and the concatenated episode data tagged with the cell.
    """
    cells = [(s, k) for s in sigma_values for k in kappa_values]
    test_frames, episode_frames = [], []
    for sigma, kappa in tqdm(
        cells, desc="Paired robustness", disable=not show_progress
    ):
        cfg = EnvironmentConfig(
            **{
                **base_config.as_dict(),
                "sigma": sigma,
                "kappa": kappa,
                "randomise_params": False,
            }
        )
        ep = run_backtest(
            policies, cfg, n_episodes, show_progress=False, seed_offset=seed_offset
        ).episode_df
        tests = paired_tests(ep, baseline, metrics, n_boot, alpha)
        tests.insert(0, "kappa", kappa)
        tests.insert(0, "sigma", sigma)
        test_frames.append(tests)
        episode_frames.append(ep.assign(sigma=sigma, kappa=kappa))
    tests = apply_holm(pd.concat(test_frames, ignore_index=True), alpha)
    return tests, pd.concat(episode_frames, ignore_index=True)


def verdict_counts(tests: pd.DataFrame) -> pd.DataFrame:
    """Cells per (agent, metric) that are better / worse / not significant."""
    counts = (
        tests.groupby(["agent_type", "metric", "verdict"]).size().unstack(fill_value=0)
    )
    for col in ("better", "worse", "n.s."):
        if col not in counts:
            counts[col] = 0
    return counts[["better", "worse", "n.s."]].reset_index()
