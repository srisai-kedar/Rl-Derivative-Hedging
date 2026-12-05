"""Deep hedging (Buehler et al., 2019): a policy trained pathwise on risk.

A small MLP maps ``(log(S/K), tau/T, sigma, previous position, BS delta)`` to
the target number of shares in ``[0, 1]``. The terminal P&L of the short call
is computed with the same self-financing cash account, proportional costs and
liquidation at expiry as ``HedgingEnv``, so it is differentiable in the
network weights and the risk measure can be minimised directly by gradient
descent on simulated paths.

Objectives
----------
``mean_variance``  loss = -E[PnL] + lam * Var[PnL]
``cvar``           loss = CVaR_alpha(-PnL) via Rockafellar-Uryasev, plus
                   ``lam * -E[PnL]`` as an optional tie-breaker.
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

from src.finance.black_scholes import call_delta, call_price
from src.training.hyperparams import EnvironmentConfig, load_config

logger = logging.getLogger(__name__)

N_FEATURES = 5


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

    def __post_init__(self) -> None:
        if self.objective not in {"mean_variance", "cvar"}:
            raise ValueError(f"Unknown objective {self.objective!r}.")
        if self.lam < 0 or not 0 < self.alpha < 1:
            raise ValueError("lam must be >= 0 and alpha in (0, 1).")


class HedgeNet(nn.Module):
    """Time-shared feed-forward hedging network."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def features(
    S: np.ndarray | torch.Tensor,
    K: float,
    tau_frac: np.ndarray | torch.Tensor,
    sigma: np.ndarray | torch.Tensor,
    prev_pos: np.ndarray | torch.Tensor,
    delta: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Stack the network inputs; all arguments broadcast to shape ``(B,)``."""
    cols = [
        torch.log(torch.as_tensor(S, dtype=torch.float32) / K),
        torch.as_tensor(tau_frac, dtype=torch.float32),
        torch.as_tensor(sigma, dtype=torch.float32),
        torch.as_tensor(prev_pos, dtype=torch.float32),
        torch.as_tensor(delta, dtype=torch.float32),
    ]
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
    return {"S": S, "C": C, "delta": D, "sigma": sigma, "tau": tau}


def pathwise_pnl(
    model: nn.Module, env: EnvironmentConfig, batch: dict[str, np.ndarray]
) -> torch.Tensor:
    """Terminal P&L per path, matching ``HedgingEnv``'s cash-account rules."""
    S = torch.as_tensor(batch["S"], dtype=torch.float32)
    D = torch.as_tensor(batch["delta"], dtype=torch.float32)
    sigma = torch.as_tensor(batch["sigma"], dtype=torch.float32)
    T = int(env.T)
    growth = math.exp(env.r * env.dt)
    cash = torch.as_tensor(batch["C"][:, 0], dtype=torch.float32)
    pos = torch.zeros(S.shape[0])
    for t in range(T):
        x = features(S[:, t], env.K, (T - t) / T, sigma, pos, D[:, t])
        target = model(x)
        trade = target - pos
        cash = (cash - trade * S[:, t] - env.kappa * trade.abs() * S[:, t]) * growth
        pos = target
    S_T = S[:, T]
    if env.liquidate_at_expiry:
        cash = cash + pos * S_T - env.kappa * pos * S_T
    else:
        cash = cash + pos * S_T
    return cash - torch.clamp(S_T - env.K, min=0.0)


def risk_loss(
    pnl: torch.Tensor, cfg: DeepHedgeConfig, w: torch.Tensor | None = None
) -> torch.Tensor:
    """Loss to minimise for the configured objective."""
    if cfg.objective == "mean_variance":
        return -pnl.mean() + cfg.lam * pnl.var()
    if w is None:
        raise ValueError("CVaR objective needs the auxiliary VaR variable w.")
    cvar = w + torch.relu(-pnl - w).mean() / cfg.alpha
    return cvar - cfg.lam * pnl.mean()


def train_deep_hedger(
    env: EnvironmentConfig, cfg: DeepHedgeConfig
) -> tuple[HedgeNet, list[float]]:
    """Train a ``HedgeNet`` on fresh simulated paths each iteration."""
    if not env.cash_account:
        raise ValueError("Deep hedging is defined for cash_account=True only.")
    if env.market_model != "gbm":
        raise ValueError("Deep hedging training currently simulates GBM only.")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = HedgeNet(cfg.hidden)
    w = torch.zeros((), requires_grad=True)
    params = list(model.parameters()) + ([w] if cfg.objective == "cvar" else [])
    opt = torch.optim.Adam(params, lr=cfg.learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.n_iters)
    history: list[float] = []
    for it in range(cfg.n_iters):
        batch = simulate_batch(env, cfg.batch_size, rng)
        loss = risk_loss(pathwise_pnl(model, env, batch), cfg, w)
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
        x = features(
            np.array([i["S"] for i in infos]),
            self.K,
            np.array([i["tau"] for i in infos]) / self.horizon,
            np.array([i["sigma"] for i in infos]),
            np.array([i["hedge_pos"] for i in infos]),
            np.array([i["bs_delta"] for i in infos]),
        )
        with torch.no_grad():
            out = self.model(x).numpy()
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def predict(self, obs: np.ndarray, info: dict) -> float:
        return float(self.predict_batch(obs[np.newaxis, :], [info])[0])


def save_deep_hedger(model: HedgeNet, cfg: DeepHedgeConfig, path: str) -> None:
    """Save weights and the training config side by side."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)


def load_deep_hedger(path: str) -> tuple[HedgeNet, DeepHedgeConfig]:
    """Load weights saved by :func:`save_deep_hedger` (weights only)."""
    with open(path + ".json", encoding="utf-8") as f:
        cfg = DeepHedgeConfig(**json.load(f))
    model = HedgeNet(cfg.hidden)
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
