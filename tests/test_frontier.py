"""Cost-versus-risk frontier helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.evaluation.frontier import family_of, pareto_mask, plot_frontier, summarize


def test_family_mapping():
    assert family_of("rl_ra0.3") == "sac"
    assert family_of("dh_mv1") == "deep_hedge"
    assert family_of("ww_g10") == "whalley_wilmott"
    assert family_of("bs_delta") == "bs_delta"
    assert family_of("mystery") == "other"


def test_pareto_mask_marks_non_dominated_points():
    df = pd.DataFrame(
        {"mean_cost": [0.1, 0.2, 0.3, 0.25], "std_pnl": [2.0, 1.0, 0.5, 1.5]}
    )
    assert pareto_mask(df).tolist() == [True, True, True, False]


def test_summarize_and_plot():
    rng = np.random.default_rng(0)
    rows = []
    for agent, scale, cost in (
        ("bs_delta", 0.4, 0.28),
        ("ww_g1", 0.6, 0.2),
        ("ww_g10", 0.5, 0.24),
    ):
        for _ in range(200):
            rows.append(
                {
                    "agent_type": agent,
                    "terminal_pnl": rng.normal(0, scale),
                    "total_cost": cost,
                }
            )
    table = summarize(pd.DataFrame(rows))
    assert set(table["family"]) == {"bs_delta", "whalley_wilmott"}
    assert (table["cvar_95"] < table["mean_pnl"]).all()
    for risk in ("std_pnl", "neg_cvar"):
        fig = plot_frontier(table, risk_col=risk)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        assert "lines" in fig.data[0].mode
    loose = plot_frontier(table, connect=False)
    assert all(trace.mode == "markers" for trace in loose.data)
