"""Analytical and model-based hedging baselines."""

from src.baselines.whalley_wilmott import WhalleyWilmottPolicy, ww_half_width

__all__ = ["WhalleyWilmottPolicy", "ww_half_width"]
