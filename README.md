# RL Derivative Hedging

Reinforcement learning agent for hedging a short European call option under
discrete rebalancing and proportional transaction costs. The SAC policy is
benchmarked against Black-Scholes delta hedging and a zero-hedge baseline.

## The Problem

When a desk sells a call option, it takes on exposure to the underlying asset.
Black-Scholes delta hedging gives the number of shares to hold under idealised
assumptions: continuous rebalancing, zero transaction costs, and constant
volatility.

The environment action is the target number of underlying shares held per
option, in `[0, 1]`. It is an absolute position, not a fraction of the
Black-Scholes delta. The BS-delta policy uses the current delta as its target;
the RL action has the same shares-per-option interpretation.

This project relaxes those assumptions. The agent hedges at discrete time steps,
pays transaction costs, observes a simulated market state, and is rewarded by
the P&L of the hedged short-option portfolio after costs.

## Key Results

**Real data, out of sample.** Trained on 1999-2008 S&P 500 / VIX history and
tested on 2009-2018, a deep hedger using the stock and a 60-day option cuts
the 95% CVaR loss to 0.47, versus 0.75 for delta-vega and 1.27 for BS delta,
at 44% lower transaction cost than delta-vega. Both gains survive a Holm
correction over all 72 paired block-bootstrap tests. Adding a realized-vol
feature lowers the loss further, to 0.42, but that version's edge over
delta-vega does not clear the Holm bar (adjusted p = 0.08). The same network
trained on simulated paths does not transfer. Details:
[RESULTS.md](RESULTS.md#real-data-backtest-sp-500-and-vix-2009-2018-out-of-sample-2026-12-05).

![Out-of-sample frontier](docs/figures/real_data_frontier_cvar.png)

**Robustness, corrected for multiple testing.** Over a 6 x 6 grid of
volatility (10-40%) and cost rate (0-1%), with 540 paired tests against BS
delta Holm-corrected as one family, the CVaR-trained deep hedger and a
Whalley-Wilmott band are never significantly worse on 95% CVaR. They beat BS
delta on CVaR in 10 cells each, all at cost rates of 0.2% or more, and cut
transaction cost in all 30 cells with non-zero costs. Risk-averse SAC is worse
on P&L std in 32 of 36 cells. Details:
[RESULTS.md](RESULTS.md#multiple-testing-and-reproducibility-2026-12-05).

![Holm verdicts over the grid](docs/figures/robustness_holm_cvar.png)

**Stochastic volatility and jumps (model-consistent pricing).** With the
option marked under its own model and a 60-day ATM call available as a second
instrument, a deep-hedging policy cuts the 95% CVaR loss versus Black-Scholes
delta from 1.95 to 0.79 under Heston and from 6.34 to 0.86 under Merton jumps,
at lower transaction cost, and beats delta-vega hedging on tail risk and cost
in both. Details:
[RESULTS.md](RESULTS.md#model-consistent-pricing-and-option-hedging-2026-12-05).

**Cost-versus-risk frontier (1,000 shared episodes, self-financing accounting).**
A Whalley-Wilmott no-trade band and a deep-hedging policy trained pathwise on
CVaR both cut transaction cost versus Black-Scholes delta (by 24% and 10%) at a
95% CVaR that is statistically indistinguishable from it. SAC with a
risk-averse reward cuts its own P&L std by 68% but is still dominated. Details:
[RESULTS.md](RESULTS.md#cost-versus-risk-frontier-2026-12-05).

![Cost versus risk frontier](docs/figures/frontier_std.png)

> **Accounting fix (2026-12-05).** Earlier results used P&L that let the hedger
> earn the stock's drift for free (no funding cost, no interest on the premium)
> and skipped the closing trade at expiry. The environment now uses a
> self-financing cash account, liquidates at expiry, simulates a real-world
> drift `mu = 0.10`, and trains SAC with `gamma = 1.0`. Re-evaluated numbers
> are in [RESULTS.md](RESULTS.md#accounting-fix-2026-12-05). The table below is
> the legacy-accounting result and is kept for reference.

Full evaluation run: `results/phase6_eval_1000/`, 1,000 shared-seed episodes per
policy using checkpoint `checkpoints/sac_hedging_20260721_002714/best_model.zip`.

| Metric | RL Agent | BS Delta | Zero Hedge |
|--------|----------|----------|------------|
| P&L Std Dev (lower is better) | 2.563 | 0.449 | 4.552 |
| CVaR @ 95% (higher is better) | -6.815 | -0.939 | -13.156 |
| Mean Tx Cost (lower is better) | 0.192 | 0.224 | 0.000 |
| Improvement vs BS | -470.7% std | baseline | n/a |

![P&L distribution](docs/figures/pnl_distribution_phase6.png)

The current SAC checkpoint reduces average transaction cost by 14.4% versus
Black-Scholes delta, but it does not beat the analytical baseline on P&L
variance or tail risk. The agent has learned to trade less aggressively, but the
reduced trading cost is not enough to offset the larger hedge error.

See [RESULTS.md](RESULTS.md) for the full comparison and robustness tables.

## Architecture

```text
Simulation (GBM) -> Gymnasium Env -> SAC Agent -> Evaluation -> Dashboard
      |                 |                            |
Black-Scholes      Reward: P&L             RL vs BS Comparison
Greeks             minus tx cost           Robustness Tests
                                           Plotly Charts
```

Two separations are intentional:

- Finance utilities are pure NumPy/SciPy code and do not depend on RL modules.
- The Gymnasium environment is consumed by training and evaluation, but does not
  know about Stable-Baselines3 configuration.

## Setup

Requirements: Python 3.11+ and pip.

```bash
git clone https://github.com/srisai-kedar/Rl-Derivative-Hedging
cd Rl-Derivative-Hedging
pip install -e .
pip install -r requirements-dev.txt
```

For reproducible runtime installs, use the hashed lockfile matching the Python
minor version: `pip install -r requirements-py311.lock.txt` or
`pip install -r requirements-py312.lock.txt`.

## Reproduce every result

```bash
make reproduce
```

This downloads the trained SAC checkpoints from the
[v1.0.0 release](https://github.com/srisai-kedar/Rl-Derivative-Hedging/releases/tag/v1.0.0)
(skipped if they are already under `checkpoints/`), checks every file against
the SHA-256 values in [`release/MANIFEST.json`](release/MANIFEST.json), then
regenerates each headline table and compares it with
[`reference_results/`](reference_results/). The steps are the SAC evaluation,
the frontier, Heston/Merton, the real-data backtest and the Holm-corrected
grid. Deep hedgers are retrained from fixed seeds, so on a CPU the full run
can take an hour or more. On the same machine the regenerated tables are
bit-identical to the reference. `make verify` re-runs only the comparison.
To retrain SAC as well, use `python -m src.training.train --config
configs/release/<run>.yaml` for each run.

## Configuration

The YAML file has `environment` and `eval_environment` blocks. The evaluation
block inherits unspecified environment values. Supported environment keys are:

| Key | Meaning | Default |
|---|---|---:|
| `risk_aversion` | Reward penalty `raw_pnl - lambda * raw_pnl**2` | `0.0` |
| `cash_account` | Self-financing cash account: premium earns `r`, stock is funded | `true` |
| `liquidate_at_expiry` | Charge the final position-closing trade | `true` |
| `mu` | Real-world drift of the underlying (`null` means `r`) | `null` |
| `include_financing` | Legacy: deduct `r*dt*a*S` (requires `cash_account: false`) | `false` |
| `market_model` | `gbm`, `heston`, or `merton` | `gbm` |
| `market_model_kwargs` | Validated model-specific parameters | `{}` |
| `observation_mode` | Observation ablation mode | `full` |

`kappa` at the top level remains the proportional transaction-cost coefficient.
Heston's variance mean-reversion speed uses the backward-compatible
`market_model_kwargs.kappa` key. The callback block supports `eval_seed_base`
for fixed-seed callback evaluation.

### Observation modes

| Mode | Features | Dimension |
|---|---|---:|
| `full` | price ratio, time remaining, sigma, rate, strike ratio, hedge position, BS delta | 7 |
| `no_greeks` | price ratio, time remaining, rate, strike ratio, hedge position | 5 |
| `price_only` | price ratio, time remaining, hedge position | 3 |
| `no_bs_delta` | full mode without BS delta | 6 |
| `no_bs_delta_no_sigma` | full mode without BS delta or sigma | 5 |

Observation dimensions are part of the trained SAC model and VecNormalize
state. Changing `observation_mode` requires retraining with that mode; an
incompatible checkpoint is rejected during evaluation.

## Usage

### 1. Train

```bash
python -m src.training.train --config configs/training.yaml
tensorboard --logdir results/
```

Checkpoints are saved under `checkpoints/<run>/`; TensorBoard logs are saved
under `results/<run>/`.

### 2. Evaluate

```bash
python -m src.evaluation.evaluate \
    --checkpoint checkpoints/<run>/best_model.zip \
    --vecnorm checkpoints/<run>/best_vecnorm.pkl \
    --config configs/training.yaml \
    --n-episodes 1000 \
    --seed-offset 0 \
    --n-boot 10000
```

Other evaluation flags include `--robustness-episodes`, `--kappa-grid`,
`--sigma-grid`, `--market-model gbm|heston|merton`,
`--market-model-kwargs '{"kappa": 1.5}'`, `--legacy-backtest`, and
`--skip-robustness`. Integrity controls are `--require-manifest`,
`--allow-unverified`, `--allow-manifest-mismatch`, and repeatable
`--expected-sha256 FILE=HASH` anchors.

Evaluation outputs include `episode_data.csv`, `step_data.csv`, `metrics.json`,
`robustness.csv`, and Plotly HTML/PNG charts under `results/<evaluation_run>/`.

### 3. Dashboard

```bash
streamlit run src/dashboard/app.py
```

Open `http://localhost:8501`, select a saved evaluation run, and inspect the
overview, P&L analysis, episode replay, experiment table, and training logs.

### 4. Hyperparameter Search

```bash
python -m src.training.hpo --trials 20 --storage sqlite:///hpo.db
```

The HPO module uses Optuna with a TPE sampler and median pruner. Each trial
trains SAC for a reduced budget and evaluates the resulting policy.

HPO defaults use a held-out evaluation block beginning at seed `10000`. Use
`--seeds-per-trial`, `--objective mean_reward|mean_minus_lambda_std|cvar`,
`--risk-lambda`, `--search-risk-aversion`, and
`--search-observation-mode` to expand the search. The
`--legacy-seed-behavior` flag restores the historical seed policy. Persistent
SQLite studies receive a `.metadata.json` sidecar with seeds, search space,
objective, and a manifest.

### 5. Cost-versus-risk frontier

```bash
python -m src.training.deep_hedging --objective cvar --lam 0 --output results/dh_cvar.pt
make frontier SAC="0=checkpoints/sac_p0_20261205_100650 3=checkpoints/sac_ra3_20261205_110303"
```

`experiments/frontier.py` evaluates BS delta, no hedge, SAC checkpoints,
deep hedgers (`src/training/deep_hedging.py`) and Whalley-Wilmott bands
(`src/baselines/whalley_wilmott.py`) on shared seeds, then writes
`frontier.csv` and the frontier plots.

### 6. Heston and Merton with an option hedge

```bash
make model-hedging
```

`experiments/model_hedging.py` prices the option under each model, trains
deep hedgers with and without the hedge option, and compares them with BS
delta, model delta, Whalley-Wilmott, delta-gamma and delta-vega hedges.

### 7. Real-data backtest

```bash
make real-data
```

`experiments/real_data.py` cuts `data/market/spx_vix.csv` into 30-day
windows, trains deep hedgers on 1999-2008 (or on simulation) and tests every
policy on 2009-2018 with `HistoricalHedgingEnv`.

### 8. Holm-corrected robustness grid

```bash
make robustness-tests SAC="3=checkpoints/sac_ra3_20261205_110303"
```

`experiments/robustness_tests.py` runs every policy on shared seeds in each
(sigma, kappa) cell and tests each one against BS delta on P&L std, 95% CVaR
and mean cost with a paired bootstrap. It then Holm-adjusts all the p-values
as one family (`src/evaluation/robustness.py`), and writes `tests.csv`,
`counts.csv` and one verdict heatmap per metric.

### 9. Experiment framework

```bash
python -m experiments.runner --experiment experiments/baseline_multiseed.yaml --dry-run
python -m experiments.runner --experiment experiments/baseline_multiseed.yaml --smoke
python -m experiments.runner --experiment experiments/baseline_multiseed.yaml --resume
python -m experiments.report --root results/experiments/baseline_multiseed \
    --output report.md --json-output report.json
```

Smoke outputs are labelled `SMOKE: not a result`; reports print `NOT RUN` for
missing inputs.

## Project Structure

```text
rl-derivative-hedging/
|-- configs/              YAML training configuration (release/: the published runs)
|-- src/
|   |-- finance/          Black-Scholes, Heston and Merton pricing, Greeks, costs
|   |-- simulation/       GBM, Heston, and Merton price-path generators
|   |-- baselines/        Whalley-Wilmott band, model delta, delta-gamma/vega
|   |-- data/             S&P 500 / VIX loader and episode windows
|   |-- envs/             Gymnasium hedging environment and historical replay
|   |-- training/         SAC training, deep hedging, env factory, callbacks, HPO
|   |-- evaluation/       Backtest, metrics, robustness, Plotly charts
|   `-- dashboard/        Streamlit dashboard
|-- experiments/          Frontier, model, real-data and robustness experiments
|-- scripts/              Reproduce, release packaging, verified fetch, data build
|-- reference_results/    Published summary tables that make reproduce checks
|-- release/              MANIFEST.json: SHA-256 of every release artifact
|-- tests/                Pytest suite with coverage gate
|-- notebooks/            Mathematical exploration notebook
|-- checkpoints/          Saved models and VecNormalize stats, git-ignored
`-- results/              Evaluation outputs and plots, git-ignored
```

## Design Decisions

**SAC over PPO:** SAC handles continuous actions directly and uses replay-buffer
sample reuse, which is useful for a low-dimensional continuous-control problem.

**VecNormalize saved with every model:** Observation and reward normalisation are
part of the trained policy state. Evaluation loads matching VecNormalize stats
alongside the SAC checkpoint.

**Shared seeds for baseline comparison:** RL, Black-Scholes delta, and zero hedge
are evaluated on identical price paths for each episode seed.

**Seeding contract:** `reset(seed=s)` is deterministic. A seedless `reset()`
draws a fresh path seed from the Gymnasium RNG instead of silently repeating
the constructor seed. See [ADR-0001](docs/adr/0001-seeding-contract.md).

**Market-model convention:** `market_model="gbm"` remains the default and
preserves the existing GBM behaviour. `heston` uses full-truncation Euler and
`merton` uses an exact-conditional jump-diffusion step. With the default
`pricing: model`, the option is marked with each model's own price (Heston by
Fourier inversion at the current variance, Merton by its series formula) and
`info["model_delta"]` carries the model delta; `pricing: bs` restores the
legacy fixed-sigma Black-Scholes marks. `hedge_option: true` adds a 60-day ATM
call as a second hedging instrument. The environment's top-level `kappa` is the transaction-cost rate.
Heston's variance mean-reversion speed is configured separately, using the
backward-compatible `market_model_kwargs["kappa"]` key. When Heston `xi` is
omitted, the environment derives `min(0.3, sqrt(2*kappa*theta))` to satisfy
the Feller condition; explicit `xi` values are honoured with full truncation.

**Checkpoint integrity:** Training and evaluation write `run_manifest.json`
with configuration and checkpoint hashes. Evaluation verifies it before loading
model and VecNormalize files. Use `--require-manifest` for strict mode or
`--expected-sha256 FILE=HASH` for an out-of-band trust anchor. SAC archives and
VecNormalize pickles can execute arbitrary code during deserialization; never
load untrusted files. See [Manifest and integrity usage](docs/integrity.md).

**Streamlit over React:** The dashboard is a local analysis tool. Streamlit and
Plotly keep the project Python-native while still supporting interactive charts.

## Known Limitations

- The option tested is a European call on a single underlying.
- Real-data tests mark options at VIX on a flat surface rather than at traded
  option quotes, and use the S&P 500 index (1999-2018) rather than SPY.
- The current SAC checkpoint is undertrained relative to the analytical baseline
  on risk metrics; more training or HPO is needed before claiming improvement.
- Transaction costs are proportional only and do not include nonlinear market
  impact.

## Project Status

- Phase 0: project skeleton and tooling
- Phase 1: Black-Scholes pricing, Greeks, and GBM simulation
- Phase 2: Gymnasium hedging environment
- Phase 3: SAC training pipeline
- Phase 4: evaluation and robustness pipeline
- Phase 5: Streamlit dashboard
- Phase 6: HPO, quality gates, documentation, and notebook polish
- Phase 7: self-financing accounting, deep hedging and Whalley-Wilmott
  baselines, Heston/Merton pricing with option hedges, a real-data backtest,
  Holm-corrected tests, and a one-command reproduction from released checkpoints

## References

- Whalley and Wilmott (1997), transaction-cost option hedging
- Halperin (2020), QLBS: Q-Learner in the Black-Scholes Worlds
- Kolm and Ritter (2019), dynamic replication and hedging with RL
- Cao et al. (2020), Deep Hedging of Derivatives Using Reinforcement Learning
- Haarnoja et al. (2018), Soft Actor-Critic
