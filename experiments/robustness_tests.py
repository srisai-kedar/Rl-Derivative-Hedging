"""Holm-corrected paired tests against BS delta over the sigma x kappa grid.

Example::

    python -m experiments.robustness_tests \
        --deep results/frontier/dh_mv0.3.pt results/frontier/dh_cvar.pt \
        --ww-gamma 10 --sac 0=checkpoints/sac_p0_x \
        --n-episodes 500 --output results/robustness_tests

Each cell of the grid runs every policy on the same seeds, so all comparisons
are paired. Every candidate is tested against ``bs_delta`` on P&L std,
CVaR 95% and mean cost. The whole table is one Holm family. Policies keep
the parameters they were built with (e.g. WW's band uses the nominal kappa),
so off-nominal cells measure robustness to misspecification.

Outputs: ``tests.csv`` (one row per cell x policy x metric), ``counts.csv``
(better / worse / n.s. cells per policy and metric), ``episode_data.csv``,
``run.json`` and ``plots/verdicts_<metric>.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import SAC

from experiments.frontier import NamedPolicy, _parse_sac
from src.baselines.whalley_wilmott import WhalleyWilmottPolicy
from src.evaluation.backtest import BSDeltaPolicy, HedgingPolicy, RLAgentPolicy
from src.evaluation.evaluate import DEFAULT_KAPPA_GRID, DEFAULT_SIGMA_GRID
from src.evaluation.plots import save_figure
from src.evaluation.robustness import robustness_paired_tests, verdict_counts
from src.training.deep_hedging import DeepHedgePolicy, load_deep_hedger
from src.training.env_factory import load_env_for_inference
from src.training.hyperparams import load_config

logger = logging.getLogger(__name__)

# Diverging: worse (orange) - n.s. (neutral gray) - better (blue).
_VERDICT_COLORS = {-1: "#f47230", 0: "#d9d9d9", 1: "#257de0"}
_VERDICT_TEXT = {-1: "worse", 0: "n.s.", 1: "better"}


def plot_verdicts(tests, metric: str) -> go.Figure:
    """One small heatmap per policy: Holm verdict per (sigma, kappa) cell."""
    data = tests[tests["metric"] == metric]
    agents = list(dict.fromkeys(data["agent_type"]))
    fig = make_subplots(
        rows=1,
        cols=len(agents),
        subplot_titles=agents,
        shared_yaxes=True,
        horizontal_spacing=0.03,
    )
    code = {"better": 1, "n.s.": 0, "worse": -1}
    scale = [
        [0.0, _VERDICT_COLORS[-1]],
        [0.333, _VERDICT_COLORS[-1]],
        [0.333, _VERDICT_COLORS[0]],
        [0.667, _VERDICT_COLORS[0]],
        [0.667, _VERDICT_COLORS[1]],
        [1.0, _VERDICT_COLORS[1]],
    ]
    for j, agent in enumerate(agents, start=1):
        sub = data[data["agent_type"] == agent].copy()
        sub["code"] = sub["verdict"].map(code)
        z = sub.pivot(index="sigma", columns="kappa", values="code")
        diff = sub.pivot(index="sigma", columns="kappa", values="diff")
        fig.add_trace(
            go.Heatmap(
                z=z.values,
                x=[f"{k:g}" for k in z.columns],
                y=[f"{s:g}" for s in z.index],
                zmin=-1,
                zmax=1,
                colorscale=scale,
                showscale=False,
                xgap=2,
                ygap=2,
                text=diff.values.round(3),
                texttemplate="%{text}",
                customdata=z.values,
                hovertemplate=(
                    f"{agent}<br>sigma=%{{y}} kappa=%{{x}}<br>"
                    f"diff vs BS=%{{text}}<extra></extra>"
                ),
            ),
            row=1,
            col=j,
        )
        fig.update_xaxes(title_text="kappa", type="category", row=1, col=j)
    fig.update_yaxes(title_text="sigma", type="category", row=1, col=1)
    fig.update_layout(
        title=(
            f"{metric}: difference vs BS delta per cell "
            "(blue = Holm-significant better, orange = worse, gray = n.s.)"
        ),
        template="plotly_white",
        width=330 * len(agents) + 80,
        height=430,
        font={"size": 11},
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--deep", nargs="*", default=[], help="deep hedger .pt files")
    ap.add_argument("--ww-gamma", type=float, nargs="*", default=[])
    ap.add_argument("--sac", type=_parse_sac, action="append", default=[])
    ap.add_argument("--kappas", type=float, nargs="*", default=DEFAULT_KAPPA_GRID)
    ap.add_argument("--sigmas", type=float, nargs="*", default=DEFAULT_SIGMA_GRID)
    ap.add_argument("--n-episodes", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--output", default="results/robustness_tests")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = load_config(args.config)
    env = cfg.eval_environment
    os.makedirs(args.output, exist_ok=True)
    policies: list[HedgingPolicy] = [BSDeltaPolicy()]
    closers = []
    for path in args.deep:
        model, _ = load_deep_hedger(path)
        name = os.path.splitext(os.path.basename(path))[0]
        policies.append(DeepHedgePolicy(model, env.K, env.T, env.dt, name))
    policies.extend(
        WhalleyWilmottPolicy(env.K, env.r, env.kappa, g) for g in args.ww_gamma
    )
    for lam, run_dir in args.sac:
        vn = load_env_for_inference(
            env,
            os.path.join(run_dir, "best_vecnorm.pkl"),
            checkpoint_path=os.path.join(run_dir, "best_model.zip"),
        )
        closers.append(vn)
        model_sac = SAC.load(os.path.join(run_dir, "best_model.zip"))
        policies.append(
            NamedPolicy(
                RLAgentPolicy(model_sac, vn, observation_mode=env.observation_mode),
                f"rl_ra{lam}",
            )
        )
    try:
        tests, episodes = robustness_paired_tests(
            policies,
            env,
            args.kappas,
            args.sigmas,
            baseline="bs_delta",
            n_episodes=args.n_episodes,
            n_boot=args.n_boot,
            alpha=args.alpha,
            seed_offset=args.seed_offset,
        )
    finally:
        for vn in closers:
            vn.close()

    tests.to_csv(os.path.join(args.output, "tests.csv"), index=False)
    episodes.to_csv(os.path.join(args.output, "episode_data.csv"), index=False)
    counts = verdict_counts(tests)
    counts.to_csv(os.path.join(args.output, "counts.csv"), index=False)
    with open(os.path.join(args.output, "run.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                **{k: v for k, v in vars(args).items() if k != "sac"},
                "sac": [list(s) for s in args.sac],
                "n_tests": len(tests),
                "family": "all cells x policies x metrics (one Holm family)",
            },
            f,
            indent=2,
        )
    plots = os.path.join(args.output, "plots")
    for metric in tests["metric"].unique():
        save_figure(plot_verdicts(tests, metric), plots, f"verdicts_{metric}")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
