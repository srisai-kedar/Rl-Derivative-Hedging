"""Deep hedging (Buehler et al., 2019): a policy trained pathwise on risk.

A small MLP maps ``(log(S/K), tau/T, vol, previous position, model delta)``
to the target number of shares in ``[0, 1]``. With ``hedge_option=True`` it
also sees the previous hedge-option position and that option's delta, and
outputs ``(shares in [-1, 1], options in [0, 2])``. The terminal P&L of the short call
is computed with the same self-financing cash account, proportional costs and
liquidation at expiry as ``HedgingEnv``, so it is differentiable in the
network weights and the risk measure can be minimised directly by gradient
descent on simulated paths.

Objectives
----------
``mean_variance``  loss = -E[PnL] + lam * Var[PnL]
``cvar``           loss = CVaR_alpha(-PnL) via Rockafellar-Uryasev, with the
                   inner minimum over the VaR level solved exactly on each
                   batch, plus ``lam * -E[PnL]`` as an optional tie-breaker.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from src.data.market import MarketWindows
from src.finance.black_scholes import call_delta, call_price
from src.training.hyperparams import EnvironmentConfig, load_config

logger = logging.getLogger(__name__)

N_FEATURES = 5
N_FEATURES_OPTION = 7


@dataclass
class DeepHedgeConfig:
    """Training hyperparameters for the deep hedger."""

    objective: str = "mean_variance"  # or "cvar"
    lam: float = 1.0
    alpha: float = 0.05
    n_iters: int = 1500
    batch_size: int = 8192
    learning_rate: float = 1e-3
    hidden: int = 64
    seed: int = 0
    n_paths: int = 16384  # fixed dataset size for Heston/Merton (priced once)
    realized_vol: bool = False  # add the realized-vol feature

    def __post_init__(self) -> None:
        if self.objective not in {"mean_variance", "cvar"}:
            raise ValueError(f"Unknown objective {self.objective!r}.")
        if self.lam < 0 or not 0 < self.alpha < 1:
            raise ValueError("lam must be >= 0 and alpha in (0, 1).")


class HedgeNet(nn.Module):
    """Time-shared feed-forward hedging network."""

    def __init__(
        self, hidden: int = 64, hedge_option: bool = False, realized_vol: bool = False
    ) -> None:
        super().__init__()
        self.hedge_option = hedge_option
        self.realized_vol = realized_vol
        n_in = (N_FEATURES_OPTION if hedge_option else N_FEATURES) + int(realized_vol)
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 if hedge_option else 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if not self.hedge_option:
            return torch.sigmoid(out).squeeze(-1)
        stock = torch.tanh(out[..., 0])
        options = 2.0 * torch.sigmoid(out[..., 1])
        return torch.stack([stock, options], dim=-1)


def features(
    S: np.ndarray | torch.Tensor,
    K: float,
    tau_frac: np.ndarray | torch.Tensor,
    sigma: np.ndarray | torch.Tensor,
    prev_pos: np.ndarray | torch.Tensor,
    delta: np.ndarray | torch.Tensor,
    prev_opt: np.ndarray | torch.Tensor | None = None,
    opt_delta: np.ndarray | torch.Tensor | None = None,
    realized_vol: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Stack the network inputs; all arguments broadcast to shape ``(B,)``."""
    cols = [
        torch.log(torch.as_tensor(S, dtype=torch.float32) / K),
        torch.as_tensor(tau_frac, dtype=torch.float32),
        torch.as_tensor(sigma, dtype=torch.float32),
        torch.as_tensor(prev_pos, dtype=torch.float32),
        torch.as_tensor(delta, dtype=torch.float32),
    ]
    if prev_opt is not None and opt_delta is not None:
        cols += [
            torch.as_tensor(prev_opt, dtype=torch.float32),
            torch.as_tensor(opt_delta, dtype=torch.float32),
        ]
    if realized_vol is not None:
        cols.append(torch.as_tensor(realized_vol, dtype=torch.float32))
    return torch.stack(torch.broadcast_tensors(*cols), dim=-1)


def simulate_batch(
    env: EnvironmentConfig, n_paths: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """GBM paths with per-path sigma, plus BS marks and deltas at every date."""
    T, dt = int(env.T), float(env.dt)
    mu = env.r if env.mu is None else env.mu
    if env.randomise_params:
        sigma = rng.uniform(env.sigma_range[0], env.sigma_range[1], size=n_paths)
    else:
        sigma = np.full(n_paths, env.sigma)
    Z = rng.standard_normal((n_paths, T))
    incr = (mu - 0.5 * sigma[:, None] ** 2) * dt + sigma[:, None] * math.sqrt(dt) * Z
    S = env.S0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), incr.cumsum(1)], 1))
    tau = (T - np.arange(T + 1)) * dt
    sig = sigma[:, None]
    C = call_price(S, env.K, env.r, sig, tau[None, :])
    D = call_delta(S, env.K, env.r, sig, np.maximum(tau, 1e-8)[None, :])
    vol = np.broadcast_to(sigma[:, None], S.shape)
    rv = ewma_realized_vol(S, sigma, dt)
    return {
        "S": S,
        "C": C,
        "delta": D,
        "sigma": sigma,
        "vol": vol,
        "rv": rv,
        "tau": tau,
    }


def simulate_model_batch(
    env: EnvironmentConfig, n_paths: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Heston/Merton paths marked exactly as ``HedgingEnv`` marks them.

    Uses a ``HedgingEnv`` built from ``env`` for its pricing helpers, so marks,
    deltas and the hedge option match evaluation. Expensive (Fourier pricing),
    so it is called once to build a fixed training set.
    """
    from src.envs.hedging_env import HedgingEnv

    if env.randomise_params and env.market_model != "gbm":
        raise ValueError("Model-priced deep hedging needs randomise_params=False.")
    henv = HedgingEnv(**env.as_dict())
    T, dt = int(env.T), float(env.dt)
    mu = env.r if env.mu is None else env.mu
    S = np.empty((n_paths, T + 1))
    S[:, 0] = env.S0
    if env.market_model == "heston":
        p = henv._heston_params()
        var = np.empty((n_paths, T + 1))
        var[:, 0] = p["v0"]
        z1 = rng.standard_normal((n_paths, T))
        z2 = p["rho"] * z1 + np.sqrt(1 - p["rho"] ** 2) * rng.standard_normal(
            (n_paths, T)
        )
        for t in range(T):
            vp = np.maximum(var[:, t], 0.0)
            var[:, t + 1] = np.maximum(
                vp
                + p["kappa"] * (p["theta"] - vp) * dt
                + p["xi"] * np.sqrt(vp * dt) * z2[:, t],
                0.0,
            )
            S[:, t + 1] = S[:, t] * np.exp(
                (mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1[:, t]
            )
        vol_state = np.maximum(var, 1e-8)
        vol = np.sqrt(vol_state)
    elif env.market_model == "merton":
        p = henv._merton_params()
        kbar = np.exp(p["mu_J"] + 0.5 * p["sigma_J"] ** 2) - 1.0
        n_j = rng.poisson(p["lam"] * dt, (n_paths, T))
        jumps = rng.normal(p["mu_J"] * n_j, p["sigma_J"] * np.sqrt(n_j))
        incr = (
            (mu - p["lam"] * kbar - 0.5 * env.sigma**2) * dt
            + env.sigma * math.sqrt(dt) * rng.standard_normal((n_paths, T))
            + jumps
        )
        S[:, 1:] = env.S0 * np.exp(incr.cumsum(1))
        vol_state = np.full_like(S, env.sigma)
        vol = vol_state
    else:
        g = simulate_batch(env, n_paths, rng)
        S = g["S"]
        vol_state = np.array(g["vol"])
        vol = vol_state
    tau = (T - np.arange(T + 1)) * dt
    tau2 = np.broadcast_to(np.maximum(tau, 1e-8)[None, :], S.shape)
    g = henv._fd_greeks(S, env.K, tau2, vol_state)
    C = g["price"].copy()
    C[:, -1] = np.maximum(S[:, -1] - env.K, 0.0)
    D = g["delta"].copy()
    D[:, -1] = (S[:, -1] > env.K).astype(float)
    out = {
        "S": S,
        "C": C,
        "delta": D,
        "vol": vol,
        "rv": ewma_realized_vol(S, vol[:, 0], dt),
        "tau": tau,
    }
    if env.hedge_option:
        h_tau = np.broadcast_to(
            (tau + env.hedge_option_extra_steps * dt)[None, :], S.shape
        )
        hg = henv._fd_greeks(S, env.S0, h_tau, vol_state)
        out["H"] = hg["price"]
        out["H_delta"] = hg["delta"]
        # Greeks for tuning the rule-based hedges (src/baselines/tuning.py).
        out |= {f"H_{k}": hg[k] for k in ("gamma", "vega")}
        out |= {f"C_{k}": g[k] for k in ("gamma", "vega")}
    return out


def _take(batch: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Rows ``idx`` of every per-path array (``tau`` is shared by all paths)."""
    return {k: (v if k == "tau" else v[idx]) for k, v in batch.items()}


def ewma_realized_vol(S: np.ndarray, vol0: np.ndarray, dt: float) -> np.ndarray:
    """EWMA realized vol per path, as ``HedgingEnv._realized_vol_path``."""
    from src.envs.hedging_env import _EWMA_LAMBDA

    r2 = np.diff(np.log(S), axis=1) ** 2 / dt
    var = np.empty_like(S)
    var[:, 0] = np.asarray(vol0, dtype=float) ** 2
    for t in range(S.shape[1] - 1):
        var[:, t + 1] = _EWMA_LAMBDA * var[:, t] + (1.0 - _EWMA_LAMBDA) * r2[:, t]
    return np.sqrt(var)


def historical_batch(
    windows: MarketWindows, env: EnvironmentConfig
) -> dict[str, np.ndarray]:
    """Training set from market windows, marked as ``HistoricalHedgingEnv`` does."""
    from src.envs.historical_env import HistoricalHedgingEnv

    henv = HistoricalHedgingEnv(windows, **env.as_dict())
    T, dt = int(henv.T), float(env.dt)
    S = np.asarray(windows.prices, dtype=float)
    iv = np.asarray(windows.implied_vol, dtype=float)
    tau = (T - np.arange(T + 1)) * dt
    tau2 = np.broadcast_to(tau[None, :], S.shape)
    out = {
        "S": S,
        "C": np.asarray(call_price(S, env.K, env.r, iv, tau2), dtype=float),
        "delta": np.asarray(call_delta(S, env.K, env.r, iv, np.maximum(tau2, 1e-8))),
        "vol": iv,
        "rv": np.asarray(windows.realized_vol, dtype=float),
        "tau": tau,
    }
    if env.hedge_option:
        h_tau = tau2 + env.hedge_option_extra_steps * dt
        hg = henv._fd_greeks(S, env.S0, h_tau, iv)
        cg = henv._fd_greeks(S, env.K, np.maximum(tau2, 1e-8), iv)
        out["H"] = hg["price"]
        out["H_delta"] = hg["delta"]
        # Greeks for tuning the rule-based hedges (src/baselines/tuning.py).
        out |= {f"H_{k}": hg[k] for k in ("gamma", "vega")}
        out |= {f"C_{k}": cg[k] for k in ("gamma", "vega")}
    return out


def pathwise_pnl(
    model: nn.Module, env: EnvironmentConfig, batch: dict[str, np.ndarray]
) -> torch.Tensor:
    """Terminal P&L per path, matching ``HedgingEnv``'s cash-account rules."""
    S = torch.as_tensor(batch["S"], dtype=torch.float32)
    D = torch.as_tensor(batch["delta"], dtype=torch.float32)
    vol = torch.as_tensor(
        np.array(np.broadcast_to(batch["vol"], batch["S"].shape)), dtype=torch.float32
    )
    use_opt = bool(getattr(model, "hedge_option", False))
    rv = (
        torch.as_tensor(np.array(batch["rv"]), dtype=torch.float32)
        if getattr(model, "realized_vol", False)
        else None
    )
    if use_opt:
        H = torch.as_tensor(batch["H"], dtype=torch.float32)
        HD = torch.as_tensor(batch["H_delta"], dtype=torch.float32)
    T = int(env.T)
    growth = math.exp(env.r * env.dt)
    cash = torch.as_tensor(batch["C"][:, 0], dtype=torch.float32)
    pos = torch.zeros(S.shape[0])
    opt = torch.zeros(S.shape[0])
    for t in range(T):
        if use_opt:
            x = features(
                S[:, t],
                env.K,
                (T - t) / T,
                vol[:, t],
                pos,
                D[:, t],
                opt,
                HD[:, t],
                None if rv is None else rv[:, t],
            )
            out = model(x)
            target, target_opt = out[:, 0], out[:, 1]
        else:
            x = features(
                S[:, t],
                env.K,
                (T - t) / T,
                vol[:, t],
                pos,
                D[:, t],
                realized_vol=None if rv is None else rv[:, t],
            )
            target = model(x)
        trade = target - pos
        cash = cash - trade * S[:, t] - env.kappa * trade.abs() * S[:, t]
        if use_opt:
            otrade = target_opt - opt
            cash = cash - otrade * H[:, t] - env.option_cost * otrade.abs() * H[:, t]
            opt = target_opt
        cash = cash * growth
        pos = target
    S_T = S[:, T]
    if env.liquidate_at_expiry:
        cash = cash + pos * S_T - env.kappa * pos.abs() * S_T
        if use_opt:
            cash = cash + opt * H[:, T] - env.option_cost * opt * H[:, T]
    else:
        cash = cash + pos * S_T + (opt * H[:, T] if use_opt else 0.0)
    return cash - torch.clamp(S_T - env.K, min=0.0)


def risk_loss(pnl: torch.Tensor, cfg: DeepHedgeConfig) -> torch.Tensor:
    """Loss to minimise for the configured objective.

    CVaR uses ``min_w w + E[(L - w)^+] / alpha`` with ``L = -PnL``. The
    minimiser ``w`` is the batch VaR, so it is computed directly rather than
    learned: a learned ``w`` moves at most ``learning_rate`` per Adam step and
    can stop far short of the VaR, which silently trains on a wider tail than
    ``alpha``. By the envelope theorem ``w`` needs no gradient.
    """
    if cfg.objective == "mean_variance":
        return -pnl.mean() + cfg.lam * pnl.var()
    loss = -pnl
    w = torch.quantile(loss.detach(), 1.0 - cfg.alpha)
    cvar = w + torch.relu(loss - w).mean() / cfg.alpha
    return cvar - cfg.lam * pnl.mean()


def train_deep_hedger(
    env: EnvironmentConfig,
    cfg: DeepHedgeConfig,
    dataset: dict[str, np.ndarray] | None = None,
) -> tuple[HedgeNet, list[float]]:
    """Train a ``HedgeNet``.

    GBM without a hedge option draws fresh paths every iteration. Heston,
    Merton or a hedge option use a fixed, pre-priced training set (pass
    ``dataset`` from :func:`simulate_model_batch` to reuse one).
    """
    if not env.cash_account:
        raise ValueError("Deep hedging is defined for cash_account=True only.")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = HedgeNet(
        cfg.hidden, hedge_option=env.hedge_option, realized_vol=cfg.realized_vol
    )
    if dataset is None and (env.market_model != "gbm" or env.hedge_option):
        logger.info("Pricing a fixed training set of %d paths", cfg.n_paths)
        dataset = simulate_model_batch(env, cfg.n_paths, rng)
    elif env.pricing != "model":
        raise ValueError("GBM deep hedging uses BS marks; pricing must be 'model'.")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.n_iters)
    history: list[float] = []
    for it in range(cfg.n_iters):
        if dataset is None:
            batch = simulate_batch(env, cfg.batch_size, rng)
        else:
            n_data = dataset["S"].shape[0]
            idx = rng.integers(0, n_data, size=min(cfg.batch_size, n_data))
            batch = _take(dataset, idx)
        loss = risk_loss(pathwise_pnl(model, env, batch), cfg)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        sched.step()
        history.append(float(loss.detach()))
        if it % 250 == 0:
            logger.info("iter %d | loss %.4f", it, history[-1])
    return model, history


class DeepHedgePolicy:
    """Evaluate a trained ``HedgeNet`` inside the standard backtester."""

    def __init__(self, model: HedgeNet, K: float, T: int, dt: float, name: str):
        self.model = model.eval()
        self.K = float(K)
        self.horizon = float(T) * float(dt)
        self.name = name

    def predict_batch(self, obs_batch: np.ndarray, infos: list[dict]) -> np.ndarray:
        use_opt = self.model.hedge_option
        x = features(
            np.array([i["S"] for i in infos]),
            self.K,
            np.array([i["tau"] for i in infos]) / self.horizon,
            np.array([i["sigma"] for i in infos]),
            np.array([i["hedge_pos"] for i in infos]),
            np.array([i["model_delta"] for i in infos]),
            np.array([i["option_pos"] for i in infos]) if use_opt else None,
            np.array([i["H_delta"] for i in infos]) if use_opt else None,
            np.array([i["realized_vol"] for i in infos])
            if self.model.realized_vol
            else None,
        )
        with torch.no_grad():
            out = self.model(x).numpy()
        return out.astype(np.float32)

    def predict(self, obs: np.ndarray, info: dict) -> float | np.ndarray:
        out = self.predict_batch(obs[np.newaxis, :], [info])[0]
        return out if self.model.hedge_option else float(out)


def save_deep_hedger(model: HedgeNet, cfg: DeepHedgeConfig, path: str) -> None:
    """Save weights and the training config side by side."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump({**asdict(cfg), "hedge_option": model.hedge_option}, f, indent=2)


def load_deep_hedger(path: str) -> tuple[HedgeNet, DeepHedgeConfig]:
    """Load weights saved by :func:`save_deep_hedger` (weights only)."""
    with open(path + ".json", encoding="utf-8") as f:
        raw = json.load(f)
    hedge_option = bool(raw.pop("hedge_option", False))
    cfg = DeepHedgeConfig(**raw)
    model = HedgeNet(
        cfg.hidden, hedge_option=hedge_option, realized_vol=cfg.realized_vol
    )
    model.load_state_dict(torch.load(path, weights_only=True))
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--objective", default="mean_variance")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-iters", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    env = load_config(args.config).environment
    cfg = DeepHedgeConfig(
        objective=args.objective,
        lam=args.lam,
        alpha=args.alpha,
        n_iters=args.n_iters,
        seed=args.seed,
    )
    model, _ = train_deep_hedger(env, cfg)
    save_deep_hedger(model, cfg, args.output)


if __name__ == "__main__":
    main()
