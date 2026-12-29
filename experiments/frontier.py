"""Build the cost-versus-risk frontier for SAC, deep hedging, WW and BS delta.

Example::

    python -m experiments.frontier \
        --sac 0=checkpoints/sac_p0_x --sac 0.3=checkpoints/sac_ra0p3_x \
        --deep-lams 0.03 0.3 3 --deep-cvar \
        --ww-gammas 0.01 0.1 1 10 100 \
        --n-episodes 1000 --output results/frontier

Every policy is evaluated with the shared-seed backtester on the
``eval_environment`` of ``--config`` (raw P&L; the risk-aversion setting only
shapes training rewards). Outputs: ``episode_data.csv``, ``frontier.csv``,
``frontier.json`` and ``plots/frontier_{std,cvar}.{html,png}``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
from stable_baselines3 import SAC

from src.baselines.whalley_wilmott import WhalleyWilmottPolicy
from src.evaluation.backtest import (
    BSDeltaPolicy,
    HedgingPolicy,
    RLAgentPolicy,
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
    train_deep_hedger,
)
from src.training.env_factory import load_env_for_inference
from src.training.hyperparams import load_config

logger = logging.getLogger(__name__)


class NamedPolicy:
    """Give a wrapped policy a distinct ``agent_type`` label."""

    def __init__(self, inner: HedgingPolicy, name: str) -> None:
        self.inner = inner
        self.name = name

    def predict(self, obs: np.ndarray, info: dict) -> float:
        return self.inner.predict(obs, info)

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        return self.inner.predict_batch(obs_batch, infos)


def _parse_sac(spec: str) -> tuple[str, str]:
    lam, _, run_dir = spec.partition("=")
    if not run_dir:
        raise argparse.ArgumentTypeError("--sac expects LAMBDA=CHECKPOINT_DIR")
    return lam, run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--sac", type=_parse_sac, action="append", default=[])
    ap.add_argument("--deep-lams", type=float, nargs="*", default=[])
    ap.add_argument("--deep-cvar", action="store_true")
    ap.add_argument("--deep-iters", type=int, default=1500)
    ap.add_argument("--ww-gammas", type=float, nargs="*", default=[])
    ap.add_argument("--n-episodes", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--output", default="results/frontier")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    env = cfg.eval_environment
    os.makedirs(args.output, exist_ok=True)
    policies: list[HedgingPolicy] = [BSDeltaPolicy(), ZeroHedgePolicy()]
    closers = []

    for lam, run_dir in args.sac:
        vn = load_env_for_inference(
            env,
            os.path.join(run_dir, "best_vecnorm.pkl"),
            checkpoint_path=os.path.join(run_dir, "best_model.zip"),
        )
        closers.append(vn)
        model = SAC.load(os.path.join(run_dir, "best_model.zip"))
        policies.append(
            NamedPolicy(
                RLAgentPolicy(model, vn, observation_mode=env.observation_mode),
                f"rl_ra{lam}",
            )
        )

    deep_specs = [
        DeepHedgeConfig(lam=lam, n_iters=args.deep_iters) for lam in args.deep_lams
    ]
    if args.deep_cvar:
        deep_specs.append(
            DeepHedgeConfig(objective="cvar", lam=0.0, n_iters=args.deep_iters)
        )
    for spec in deep_specs:
        tag = "cvar" if spec.objective == "cvar" else f"mv{spec.lam:g}"
        logger.info("Training deep hedger %s", tag)
        model_dh, _ = train_deep_hedger(cfg.environment, spec)
        save_deep_hedger(model_dh, spec, os.path.join(args.output, f"dh_{tag}.pt"))
        policies.append(DeepHedgePolicy(model_dh, env.K, env.T, env.dt, f"dh_{tag}"))

    policies.extend(
        WhalleyWilmottPolicy(env.K, env.r, env.kappa, g) for g in args.ww_gammas
    )

    try:
        results = run_backtest(
            policies, env, args.n_episodes, seed_offset=args.seed_offset
        )
    finally:
        for vn in closers:
            vn.close()

    results.episode_df.to_csv(
        os.path.join(args.output, "episode_data.csv"), index=False
    )
    table = summarize(results.episode_df)
    table["neg_cvar"] = -table["cvar_95"]
    table["pareto_std"] = pareto_mask(table, risk_col="std_pnl")
    table["pareto_cvar"] = pareto_mask(table, risk_col="neg_cvar")
    table.to_csv(os.path.join(args.output, "frontier.csv"), index=False)
    paired_table(
        results.episode_df,
        ["bs_delta"],
        lambda a, b, fn: paired_bootstrap_diff(a, b, fn, 10_000),
    ).to_csv(os.path.join(args.output, "paired_ci.csv"), index=False)
    with open(os.path.join(args.output, "frontier.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": args.config,
                "n_episodes": args.n_episodes,
                "seed_offset": args.seed_offset,
                "rows": table.to_dict("records"),
            },
            f,
            indent=2,
            default=str,
        )
    plots = os.path.join(args.output, "plots")
    save_figure(plot_frontier(table, "std_pnl"), plots, "frontier_std")
    save_figure(plot_frontier(table, "neg_cvar"), plots, "frontier_cvar")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
