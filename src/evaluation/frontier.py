"""Cost-versus-risk frontier across hedging policy families.

Each evaluated policy becomes one point: mean transaction cost (x) against a
risk measure of terminal P&L (y: standard deviation, or minus CVaR). A point
is Pareto-efficient when no other policy has both lower cost and lower risk.
Families (SAC, deep hedging, Whalley-Wilmott) contribute one point per
risk-aversion setting, so each family traces its own curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.evaluation.metrics import compute_cvar

# Categorical slots 1-8 of the validated light palette, fixed order, plus a
# neutral gray for the tuned rule-based hedges.
FAMILY_STYLE: dict[str, dict[str, str]] = {
    "sac": {"label": "SAC (RL)", "color": "#257de0", "symbol": "circle"},
    "deep_hedge": {"label": "Deep hedging", "color": "#f47230", "symbol": "diamond"},
    "whalley_wilmott": {
        "label": "Whalley-Wilmott band",
        "color": "#00b894",
        "symbol": "square",
    },
    "bs_delta": {"label": "BS delta", "color": "#f2a600", "symbol": "star"},
    "zero_hedge": {"label": "No hedge", "color": "#ee7fac", "symbol": "x"},
    "model_delta": {
        "label": "Model / realized-vol delta",
        "color": "#008a17",
        "symbol": "triangle-up",
    },
    "greek_option": {
        "label": "Delta-vega / delta-gamma (stock + option)",
        "color": "#6a4ce2",
        "symbol": "hexagon",
    },
    "banded_option": {
        "label": "Tuned banded / static option hedge",
        "color": "#6b7280",
        "symbol": "hexagon2",
    },
    "deep_hedge_option": {
        "label": "Deep hedging (stock + option)",
        "color": "#ec4647",
        "symbol": "diamond-wide",
    },
}
_PREFIXES = {
    "rl": "sac",
    "dh": "deep_hedge",
    "dh2": "deep_hedge_option",
    "ww": "whalley_wilmott",
}
# Families whose points are one policy at several risk-aversion settings.
_SWEEP_FAMILIES = {"sac", "deep_hedge", "deep_hedge_option", "whalley_wilmott"}
_EXACT = {
    "bs_delta": "bs_delta",
    "zero_hedge": "zero_hedge",
    "model_delta": "model_delta",
    "rv_delta": "model_delta",
    "delta_gamma": "greek_option",
    "delta_vega": "greek_option",
    "delta_vega_band": "banded_option",
    "delta_gamma_band": "banded_option",
    "static_option": "banded_option",
}


def family_of(agent_type: str) -> str:
    """Map an ``agent_type`` such as ``ww_g1`` or ``rl_ra0.3`` to its family."""
    if agent_type in _EXACT:
        return _EXACT[agent_type]
    return _PREFIXES.get(agent_type.split("_", 1)[0], "other")


def summarize(episode_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """One row per policy: mean/std/CVaR of terminal P&L and mean cost."""
    rows = []
    for agent, g in episode_df.groupby("agent_type", sort=False):
        pnl = g["terminal_pnl"]
        rows.append(
            {
                "agent_type": agent,
                "family": family_of(str(agent)),
                "mean_pnl": float(pnl.mean()),
                "std_pnl": float(pnl.std(ddof=1)),
                "cvar_95": compute_cvar(pnl, alpha),
                "mean_cost": float(g["total_cost"].mean()),
                "n_episodes": len(g),
            }
        )
    return pd.DataFrame(rows)


def pareto_mask(
    df: pd.DataFrame, cost_col: str = "mean_cost", risk_col: str = "std_pnl"
) -> np.ndarray:
    """True where no other row is <= on both axes and < on at least one."""
    cost = df[cost_col].to_numpy(dtype=float)
    risk = df[risk_col].to_numpy(dtype=float)
    mask = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        dominated = (
            (cost <= cost[i])
            & (risk <= risk[i])
            & ((cost < cost[i]) | (risk < risk[i]))
        )
        mask[i] = not dominated.any()
    return mask


def plot_frontier(
    summary: pd.DataFrame,
    risk_col: str = "std_pnl",
    title: str | None = None,
    connect: bool = True,
) -> go.Figure:
    """Scatter of cost vs risk, one trace per family, Pareto points ringed.

    ``connect`` joins a family's points with a line; use it only when they
    are one policy at several risk-aversion settings.
    """
    risk_label = {
        "std_pnl": "Std dev of terminal P&L (lower is better)",
        "neg_cvar": "Expected shortfall, -CVaR 95% (lower is better)",
    }.get(risk_col, risk_col)
    df = summary.copy()
    if risk_col == "neg_cvar" and "neg_cvar" not in df:
        df["neg_cvar"] = -df["cvar_95"]
    df["pareto"] = pareto_mask(df, risk_col=risk_col)

    fig = go.Figure()
    for family, style in FAMILY_STYLE.items():
        # Order by decreasing risk: roughly increasing risk aversion.
        sub = df[df["family"] == family].sort_values(risk_col, ascending=False)
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["mean_cost"],
                y=sub[risk_col],
                mode="lines+markers"
                if connect and len(sub) > 1 and family in _SWEEP_FAMILIES
                else "markers",
                name=style["label"],
                line={"color": style["color"], "width": 2},
                marker={
                    "color": style["color"],
                    "symbol": style["symbol"],
                    "size": 14 if style["symbol"] == "star" else 11,
                    "line": {
                        "color": np.where(sub["pareto"], "#1f2937", "#ffffff"),
                        "width": np.where(sub["pareto"], 2.5, 2),
                    },
                },
                customdata=np.stack(
                    [sub["agent_type"], sub["mean_pnl"], sub["cvar_95"]], axis=-1
                ),
                hovertemplate=(
                    "%{customdata[0]}<br>cost %{x:.3f}<br>risk %{y:.3f}"
                    "<br>mean P&L %{customdata[1]:.3f}"
                    "<br>CVaR 95% %{customdata[2]:.3f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=title
        or "Cost versus risk (dark ring = Pareto-efficient; lines join one family's settings)",
        xaxis_title="Mean transaction cost per episode",
        yaxis_title=risk_label,
        template="plotly_white",
        font={"family": "Inter, system-ui, sans-serif", "size": 13, "color": "#111827"},
        legend={"orientation": "h", "y": -0.18},
        margin={"l": 70, "r": 40, "t": 60, "b": 90},
        width=900,
        height=560,
    )
    fig.update_xaxes(gridcolor="#eef0f3", zeroline=False)
    fig.update_yaxes(gridcolor="#eef0f3", zeroline=False, type="log")
    return fig
