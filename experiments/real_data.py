"""Out-of-sample hedging backtest on S&P 500 / VIX history.

Episodes are 30-trading-day windows of the S&P 500 index, rescaled to start
at 100, hedging a short 30-day ATM call marked with Black-Scholes at VIX / 100.
Deep hedgers are trained either on simulated GBM paths or on 1999-2008
windows, then everything is tested on 2009-2018 windows that no hedger saw
during training. Test windows start every ``--test-stride`` days and overlap,
so paired confidence intervals use a circular block bootstrap. Rule-based
option hedges with no-trade bands are tuned on the training windows, so the
learned hedger faces cost-aware competition as well as daily Greek hedges.

Example::

    python -m experiments.real_data --output results/real_data
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os

import numpy as np
import pandas as pd

from src.baselines import (
    DeltaGammaPolicy,
    DeltaVegaPolicy,
    RealizedVolDeltaPolicy,
    WhalleyWilmottPolicy,
)
from src.baselines.tuning import tune_banded_hedges
from src.data import load_market_data, make_windows
from src.envs.historical_env import HistoricalHedgingEnv
from src.evaluation.backtest import (
    BSDeltaPolicy,
    HedgingPolicy,
    ZeroHedgePolicy,
    run_backtest,
)
from src.evaluation.frontier import pareto_mask, plot_frontier, summarize
from src.evaluation.metrics import compute_cvar
from src.evaluation.plots import save_figure
from src.evaluation.uncertainty import block_bootstrap_diff, paired_table
from src.training.deep_hedging import (
    DeepHedgeConfig,
    DeepHedgePolicy,
    historical_batch,
    save_deep_hedger,
    simulate_model_batch,
    train_deep_hedger,
)
from src.training.hyperparams import load_config

logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--data", default="data/market/spx_vix.csv")
    ap.add_argument("--train-end", default="2008-12-31")
    ap.add_argument("--test-start", default="2009-01-01")
    ap.add_argument("--test-stride", type=int, default=5)
    ap.add_argument("--rate", type=float, default=0.02)
    ap.add_argument("--deep-iters", type=int, default=1500)
    ap.add_argument("--sim-paths", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-seeds", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--output", default="results/real_data")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.makedirs(args.output, exist_ok=True)

    base = dataclasses.replace(
        load_config(args.config).eval_environment, r=args.rate, randomise_params=False
    )
    env1 = dataclasses.replace(base, hedge_option=False)
    env2 = dataclasses.replace(base, hedge_option=True)
    sim_env = dataclasses.replace(
        load_config(args.config).environment, r=args.rate, hedge_option=True
    )

    df = load_market_data(args.data)
    train_w = make_windows(df, T=base.T, stride=1, end=args.train_end, S0=base.S0)
    test_w = make_windows(
        df, T=base.T, stride=args.test_stride, start=args.test_start, S0=base.S0
    )
    logger.info("train windows %d, test windows %d", len(train_w), len(test_w))

    rng = np.random.default_rng(args.seed)
    datasets = {
        "sim": simulate_model_batch(sim_env, args.sim_paths, rng),
        "hist": historical_batch(train_w, env2),
    }
    stock: list[HedgingPolicy] = [
        BSDeltaPolicy(),
        RealizedVolDeltaPolicy(base.K, base.r),
        ZeroHedgePolicy(),
        WhalleyWilmottPolicy(base.K, base.r, base.kappa, 10.0),
        WhalleyWilmottPolicy(base.K, base.r, base.kappa, 100.0),
    ]
    # Bands and static size are chosen on the training windows only.
    tuned = tune_banded_hedges(env2, datasets["hist"])
    tuned.grid.to_csv(os.path.join(args.output, "tuning.csv"), index=False)
    logger.info("best rule-based option hedge on training data: %s", tuned.best)
    option: list[HedgingPolicy] = [
        DeltaGammaPolicy(),
        DeltaVegaPolicy(),
        *tuned.policies,
    ]
    runs = [("sim", False), ("hist", False), ("hist", True)]
    for source, use_rv in runs:
        for env_cfg, prefix, bucket in ((env1, "dh", stock), (env2, "dh2", option)):
            tag = f"{prefix}_{source}{'_rv' if use_rv else ''}"
            spec = DeepHedgeConfig(
                objective="cvar",
                lam=0.0,
                n_iters=args.deep_iters,
                seed=args.seed,
                realized_vol=use_rv,
            )
            # Simulated sigma is randomised per path; the train env must say so.
            train_env = (
                dataclasses.replace(sim_env, hedge_option=env_cfg.hedge_option)
                if source == "sim"
                else env_cfg
            )
            logger.info("training %s", tag)
            net, _ = train_deep_hedger(train_env, spec, dataset=datasets[source])
            save_deep_hedger(net, spec, os.path.join(args.output, f"{tag}.pt"))
            bucket.append(DeepHedgePolicy(net, base.K, base.T, base.dt, tag))

    def factory(cfg):  # type: ignore[no-untyped-def]
        return lambda: HistoricalHedgingEnv(test_w, **cfg.as_dict())

    n = len(test_w)
    r1 = run_backtest(stock, env1, n, env_factory=factory(env1))
    r2 = run_backtest(option, env2, n, env_factory=factory(env2))
    episodes = pd.concat([r1.episode_df, r2.episode_df], ignore_index=True)
    episodes["start_date"] = pd.to_datetime(test_w.start_dates[episodes["seed"]])
    episodes.to_csv(os.path.join(args.output, "episode_data.csv"), index=False)

    table = summarize(episodes.drop(columns="start_date"))
    table["neg_cvar"] = -table["cvar_95"]
    table["pareto_std"] = pareto_mask(table, risk_col="std_pnl")
    table["pareto_cvar"] = pareto_mask(table, risk_col="neg_cvar")
    table.to_csv(os.path.join(args.output, "summary.csv"), index=False)

    # Paired block-bootstrap CIs versus the textbook references and the best
    # rule-based option hedge (chosen on training windows).
    def diff(a, b, fn):  # type: ignore[no-untyped-def]
        return block_bootstrap_diff(a, b, fn, block=6, n_boot=20_000, seed=args.seed)

    refs = ["bs_delta", "delta_vega", tuned.best]
    paired = paired_table(episodes, refs, diff)
    paired.to_csv(os.path.join(args.output, "paired_ci.csv"), index=False)

    # Training-seed sensitivity of the headline hedger.
    if args.extra_seeds:
        extra: list[HedgingPolicy] = []
        for seed in args.extra_seeds:
            spec = DeepHedgeConfig(
                objective="cvar", lam=0.0, n_iters=args.deep_iters, seed=seed
            )
            logger.info("training dh2_hist, seed %d", seed)
            net, _ = train_deep_hedger(env2, spec, dataset=datasets["hist"])
            extra.append(
                DeepHedgePolicy(net, base.K, base.T, base.dt, f"dh2_hist_s{seed}")
            )
        r3 = run_backtest(extra, env2, n, env_factory=factory(env2)).episode_df
        main_run = r2.episode_df[r2.episode_df["agent_type"] == "dh2_hist"]
        seeds = summarize(pd.concat([main_run, r3], ignore_index=True))
        seeds.insert(0, "seed", [args.seed, *args.extra_seeds])
        seeds.to_csv(os.path.join(args.output, "seeds.csv"), index=False)

    # Worst historical episodes (crisis windows) per policy.
    crisis = (
        episodes.groupby("agent_type")["terminal_pnl"]
        .apply(lambda x: compute_cvar(x, 0.01))
        .rename("cvar_99")
    )
    crisis.to_csv(os.path.join(args.output, "cvar_99.csv"))

    title = "S&P 500 2009-2018, out of sample: cost versus tail risk"
    plots = os.path.join(args.output, "plots")
    for risk, name in (("neg_cvar", "frontier_cvar"), ("std_pnl", "frontier_std")):
        fig = plot_frontier(table, risk, title=title, connect=False)
        save_figure(fig, plots, name)
    with open(os.path.join(args.output, "run.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                **vars(args),
                "n_train_windows": len(train_w),
                "n_test_windows": n,
                "test_first": str(test_w.start_dates[0])[:10],
                "test_last": str(test_w.start_dates[-1])[:10],
            },
            f,
            indent=2,
        )
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
