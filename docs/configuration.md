# Configuration reference

`configs/training.yaml` is parsed into typed training and environment
configuration. `eval_environment` inherits the main `environment` block and
then applies its own keys.

## Environment switches

- `risk_aversion: 0.0` applies the step-reward penalty
  `raw_pnl - risk_aversion * raw_pnl**2`; metrics continue to use raw P&L.
- `cash_account: true` uses self-financing accounting. The premium received
  for the short call starts a cash account that accrues `exp(r*dt)` per step;
  stock purchases and transaction costs are paid from it. Step P&L is the
  change in `cash + shares * S - C`, so holding stock earns no free drift.
  `info["financing_cost"]` reports minus the step's interest.
- `liquidate_at_expiry: true` charges the final position-closing trade.
- `mu: null` is the real-world drift of the simulated underlying (`null`
  means `r`). `configs/training.yaml` uses `mu: 0.10`; option marks and
  `bs_delta` always use the risk-neutral rate `r`.
- `include_financing: false` is a legacy switch that deducts `r*dt*a*S` without
  crediting the premium. It requires `cash_account: false`.
- Legacy accounting (results before 2026-12-05) is
  `cash_account: false, liquidate_at_expiry: false, mu: null`.
- `market_model: gbm` selects `gbm`, `heston`, or `merton`.
- `market_model_kwargs: {}` contains validated model-specific parameters.
- `observation_mode: full` selects the feature subset below.

## Pricing and information convention

GBM is the default and preserves the published behavior. Heston uses
full-truncation Euler variance dynamics; Merton uses a compensated jump-
diffusion.

- `pricing: model` (default) marks the option with the market model's own
  price: Black-Scholes for GBM, Heston by Fourier inversion
  (`src/finance/heston.py`) at the current variance `v_t`, Merton by its
  Poisson-weighted series (`src/finance/merton.py`). `info["model_delta"]` is
  that model's delta. `bs_delta` and the observed `sigma` use the current
  volatility (`sqrt(v_t)` under Heston). Jump and variance risk are assumed
  unpriced, so the pricing measure uses the simulator's parameters.
- `pricing: bs` restores the legacy marks: Black-Scholes at the configured
  `sigma` in every model (results before 2026-12-05).
- `hedge_option: false` adds a second hedging instrument when true: an ATM
  call (strike `S0`) expiring `hedge_option_extra_steps: 30` steps after the
  target option, traded at `option_cost: 0.01` of its premium. The action
  becomes `(shares in [-1, 1], options in [0, 2])` and the observation gains
  the option position and the hedge option's delta.

The top-level `kappa` is transaction cost; Heston mean reversion uses
`market_model_kwargs.kappa`.

The action is the target number of underlying shares held per option in
`[0, 1]`; it is not a fraction of delta. `hedge_pos` uses the same
shares-per-option unit.

## Realized volatility

`info["realized_vol"]` is an EWMA (lambda 0.94) of squared daily log returns,
annualised, starting from the observed volatility on day 0, so it uses no
future data. `HistoricalHedgingEnv` replaces it with the trailing 20-day
close-to-close volatility from the full price history. Observation mode
`full_rv` adds it as an 8th feature.

## Observation modes

| Mode | Index list | Keys | Dimension |
|---|---|---|---:|
| `full` | `[0,1,2,3,4,5,6]` | price, time, sigma, rate, strike, hedge position, BS delta | 7 |
| `no_greeks` | `[0,1,3,4,5]` | price, time, rate, strike, hedge position | 5 |
| `price_only` | `[0,1,5]` | price, time, hedge position | 3 |
| `no_bs_delta` | `[0,1,2,3,4,5]` | full without BS delta | 6 |
| `full_rv` | `[0,1,2,3,4,5,6,7]` | full plus realized volatility | 8 |
| `no_bs_delta_no_sigma` | `[0,1,3,4,5]` | full without BS delta or sigma | 5 |

Observation dimension must match the SAC model and VecNormalize statistics.
Changing this setting requires a checkpoint trained with the same mode; it is
not a post-processing switch for a legacy 7-dimensional model.

## Evaluation seeds

`callbacks.eval_seed_base` controls fixed callback evaluation seeds. For final
evaluation, `--seed-offset` selects the first shared seed, with default seeds
`0..n-1`. HPO uses a separate held-out block beginning at `10000` by default.
