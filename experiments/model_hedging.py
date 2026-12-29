"""Hedging under Heston and Merton with model-consistent option marks.

For each market model the target option is marked with that model's own
price (``pricing="model"``). Policies:

* stock only: BS delta at the current volatility, model delta, no hedge,
  Whalley-Wilmott bands, deep hedging (mean-variance and CVaR);
* stock + a 60-day ATM call: delta-gamma, delta-vega, their tuned no-trade-band
  versions, a tuned buy-and-hold option hedge, deep hedging.

Stock-only and stock+option policies run in separate environments built from
the same config and seeds, so every policy sees identical price paths.

Example::

    python -m experiments.model_hedging --models heston merton \
        --n-episodes 1000 --output results/model_hedging
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os

import pandas as pd

from src.baselines import (
    DeltaGammaPolicy,
    DeltaVegaPolicy,
    ModelDeltaPolicy,
    WhalleyWilmottPolicy,
)
from src.baselines.tuning import tune_banded_hedges
from src.evaluation.backtest import (
    BSDeltaPolicy,
    HedgingPolicy,
    ZeroHedgePolicy,
    run_backtest,
)
from src.evaluation.frontier import pareto_mask, plot_frontier, summarize
from src.evaluation.plots import save_figure
from src.evaluation.uncertainty import paired_bootstrap_diff, paired_table
from src.training.deep_hedging import (
    DeepHedgeConfig,
    DeepHedgePolicy,
    save_deep_hedger,
    simulate_model_batch,
    train_deep_hedger,
)
from src.training.hyperparams import EnvironmentConfig, load_config

logger = logging.getLogger(__name__)

MODEL_KWARGS = {
    "heston": {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "xi": 0.5, "rho": -0.7},
    "merton": {"lam": 1.0, "mu_J": -0.05, "sigma_J": 0.10},
}


def run_model(
    base: EnvironmentConfig, model: str, args: argparse.Namespace
) -> pd.DataFrame:
    out_dir = os.path.join(args.output, model)
    os.makedirs(out_dir, exist_ok=True)
    env1 = dataclasses.replace(
        base,
        market_model=model,
        market_model_kwargs=MODEL_KWARGS[model],
        pricing="model",
        randomise_params=False,
        hedge_option=False,
    )
    env2 = dataclasses.replace(env1, hedge_option=True)

    import numpy as np

    logger.info("[%s] pricing %d training paths", model, args.train_paths)
    data = simulate_model_batch(
        env2, args.train_paths, np.random.default_rng(args.seed)
    )

    specs = [
        DeepHedgeConfig(lam=3.0, n_iters=args.deep_iters, seed=args.seed),
        DeepHedgeConfig(
            objective="cvar", lam=0.0, n_iters=args.deep_iters, seed=args.seed
        ),
    ]
    stock_only: list[HedgingPolicy] = [
        BSDeltaPolicy(),
        ModelDeltaPolicy(),
        ZeroHedgePolicy(),
        *(WhalleyWilmottPolicy(env1.K, env1.r, env1.kappa, g) for g in (10.0, 100.0)),
    ]
    # Bands and static size are chosen on the deep hedgers' training paths.
    tuned = tune_banded_hedges(env2, data)
    tuned.grid.to_csv(os.path.join(out_dir, "tuning.csv"), index=False)
    logger.info("[%s] best rule-based option hedge: %s", model, tuned.best)
    with_option: list[HedgingPolicy] = [
        DeltaGammaPolicy(),
        DeltaVegaPolicy(),
        *tuned.policies,
    ]
    for spec in specs:
        tag = "cvar" if spec.objective == "cvar" else f"mv{spec.lam:g}"
        for env_cfg, prefix, bucket in (
            (env1, "dh", stock_only),
            (env2, "dh2", with_option),
        ):
            logger.info("[%s] training %s_%s", model, prefix, tag)
            net, _ = train_deep_hedger(env_cfg, spec, dataset=data)
            save_deep_hedger(net, spec, os.path.join(out_dir, f"{prefix}_{tag}.pt"))
            bucket.append(
                DeepHedgePolicy(
                    net, env_cfg.K, env_cfg.T, env_cfg.dt, f"{prefix}_{tag}"
                )
            )

    r1 = run_backtest(stock_only, env1, args.n_episodes, seed_offset=args.seed_offset)
    r2 = run_backtest(with_option, env2, args.n_episodes, seed_offset=args.seed_offset)
    episodes = pd.concat([r1.episode_df, r2.episode_df], ignore_index=True)
    episodes.to_csv(os.path.join(out_dir, "episode_data.csv"), index=False)
    table = summarize(episodes)
    table["neg_cvar"] = -table["cvar_95"]
    table["pareto_std"] = pareto_mask(table, risk_col="std_pnl")
    table["pareto_cvar"] = pareto_mask(table, risk_col="neg_cvar")
    table.insert(0, "market_model", model)
    table.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    refs = ["bs_delta", "delta_vega", "delta_gamma", tuned.best]
    paired = paired_table(
        episodes,
        refs,
        lambda a, b, fn: paired_bootstrap_diff(a, b, fn, 20_000, seed=args.seed),
    )
    paired.to_csv(os.path.join(out_dir, "paired_ci.csv"), index=False)

    # Training-seed sensitivity of the headline hedger.
    if args.extra_seeds:
        extra: list[HedgingPolicy] = []
        for seed in args.extra_seeds:
            spec = dataclasses.replace(specs[-1], seed=seed)
            logger.info("[%s] training dh2_cvar, seed %d", model, seed)
            net, _ = train_deep_hedger(env2, spec, dataset=data)
            extra.append(
                DeepHedgePolicy(net, env2.K, env2.T, env2.dt, f"dh2_cvar_s{seed}")
            )
        r3 = run_backtest(extra, env2, args.n_episodes, seed_offset=args.seed_offset)
        main_run = r2.episode_df[r2.episode_df["agent_type"] == "dh2_cvar"]
        seeds = summarize(pd.concat([main_run, r3.episode_df], ignore_index=True))
        seeds.insert(0, "seed", [args.seed, *args.extra_seeds])
        seeds.to_csv(os.path.join(out_dir, "seeds.csv"), index=False)

    plots = os.path.join(out_dir, "plots")
    title = f"{model.capitalize()}: cost versus risk (dark ring = Pareto-efficient)"
    save_figure(plot_frontier(table, "std_pnl", title=title), plots, "frontier_std")
    save_figure(plot_frontier(table, "neg_cvar", title=title), plots, "frontier_cvar")
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--models", nargs="+", default=["heston", "merton"])
    ap.add_argument("--n-episodes", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--train-paths", type=int, default=16384)
    ap.add_argument("--deep-iters", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--output", default="results/model_hedging")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    base = load_config(args.config).eval_environment
    tables = [run_model(base, m, args) for m in args.models]
    full = pd.concat(tables, ignore_index=True)
    full.to_csv(os.path.join(args.output, "summary.csv"), index=False)
    with open(os.path.join(args.output, "run.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "model_kwargs": MODEL_KWARGS}, f, indent=2)
    print(full.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
