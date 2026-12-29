"""Tune the cost-aware option hedges on training paths.

A learned hedger is only impressive if it beats a *sensible* rule-based hedge.
The textbook delta-vega hedge rebalances both legs every day whatever it
costs, so it is an easy target. This module picks the no-trade bands (and the
size of a buy-and-hold option hedge) that maximise CVaR on the same training
paths the deep hedger sees. The test set is never used.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.baselines.greek_hedges import (
    BandedGreekPolicy,
    StaticOptionPolicy,
    _BandedOptionPolicy,
)
from src.evaluation.metrics import compute_cvar
from src.training.hyperparams import EnvironmentConfig

OPTION_BANDS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
STOCK_BANDS = (0.0, 0.025, 0.05, 0.1, 0.15)
STATIC_SIZES = (0.25, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 1.75, 2.0)


@dataclass(frozen=True)
class TunedHedges:
    """Best policy per family, and the best of those, by training CVaR."""

    policies: list[_BandedOptionPolicy]
    best: str
    grid: pd.DataFrame


def policy_pathwise_pnl(
    policy: _BandedOptionPolicy,
    env: EnvironmentConfig,
    batch: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Terminal P&L and total cost per path, by ``HedgingEnv``'s accounting."""
    S, H = batch["S"], batch["H"]
    growth = math.exp(env.r * env.dt)
    cash = np.array(batch["C"][:, 0], dtype=float)
    cost = np.zeros_like(cash)
    pos, opt = np.zeros_like(cash), np.zeros_like(cash)
    names = {"model_delta": "delta"}
    path_keys = [k for k in policy.state_keys if k not in ("hedge_pos", "option_pos")]
    for t in range(int(env.T)):
        state = {k: batch[names.get(k, k)][:, t] for k in path_keys}
        shares, options = policy.targets({**state, "hedge_pos": pos, "option_pos": opt})
        fee = env.kappa * np.abs(shares - pos) * S[:, t]
        fee = fee + env.option_cost * np.abs(options - opt) * H[:, t]
        cash = (
            cash - (shares - pos) * S[:, t] - (options - opt) * H[:, t] - fee
        ) * growth
        cost += fee
        pos, opt = shares, options
    if env.liquidate_at_expiry:
        fee = env.kappa * np.abs(pos) * S[:, -1] + env.option_cost * opt * H[:, -1]
        cash, cost = cash - fee, cost + fee
    pnl = cash + pos * S[:, -1] + opt * H[:, -1] - np.maximum(S[:, -1] - env.K, 0.0)
    return pnl, cost


def tune_banded_hedges(
    env: EnvironmentConfig,
    batch: Mapping[str, np.ndarray],
    alpha: float = 0.05,
    option_bands: Sequence[float] = OPTION_BANDS,
    stock_bands: Sequence[float] = STOCK_BANDS,
    static_sizes: Sequence[float] = STATIC_SIZES,
) -> TunedHedges:
    """Grid-search each family on training paths; highest CVaR wins."""
    candidates: list[_BandedOptionPolicy] = [
        BandedGreekPolicy(greek, ob, sb)
        for greek, ob, sb in itertools.product(
            ("vega", "gamma"), option_bands, stock_bands
        )
    ]
    candidates += [
        StaticOptionPolicy(n, sb)
        for n, sb in itertools.product(static_sizes, stock_bands)
    ]
    rows = []
    for policy in candidates:
        pnl, cost = policy_pathwise_pnl(policy, env, batch)
        rows.append(
            {
                "agent_type": policy.name,
                "option_band": getattr(policy, "option_band", np.nan),
                "n_options": getattr(policy, "n_options", np.nan),
                "stock_band": policy.stock_band,
                "train_cvar_95": compute_cvar(pd.Series(pnl), alpha),
                "train_std": float(pnl.std(ddof=1)),
                "train_cost": float(cost.mean()),
            }
        )
    grid = pd.DataFrame(rows)
    winners = grid.groupby("agent_type", sort=False)["train_cvar_95"].idxmax()
    grid["selected"] = grid.index.isin(winners)
    best = str(grid.loc[grid["train_cvar_95"].idxmax(), "agent_type"])
    return TunedHedges([candidates[i] for i in winners], best, grid)
