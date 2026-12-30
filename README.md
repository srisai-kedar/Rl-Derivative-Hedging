# RL Derivative Hedging

Hedging a short option under transaction costs, stochastic volatility, jumps
and S&P 500 / VIX history. The project compares **deep hedging**, **model-free
RL (SAC)**, the **Whalley-Wilmott** no-trade band, **Greek hedges** (delta,
delta-gamma, delta-vega) and **cost-aware option hedges tuned on training
data**. All of them run in one self-financing
environment, on shared paths, with paired and multiplicity-corrected
statistics, and every number can be regenerated with `make reproduce`.

**Paper:** [Learning to Hedge Under Frictions](docs/paper/paper.pdf)
(7 pages; source in [`docs/paper/`](docs/paper/paper.md)).

## Headline results

95% CVaR of terminal P&L (closer to zero is better) and mean transaction cost
per episode for a short 30-day ATM call. The stock costs 0.1% to trade and the
60-day hedge option 1% of its premium. Each cell is CVaR / cost.

| Setting | BS delta | Best daily Greek hedge | Best tuned rule | Deep hedging | Deep hedging vs best tuned rule |
|---|---|---|---|---|---|
| GBM, stock only | -1.28 / 0.282 | (BS delta) | WW band γ=100 (untuned): -1.25 / 0.243 | -1.33 / 0.250 | no gain: WW is near-optimal here |
| Heston, stock + option | -1.95 / 0.291 | delta-vega: -1.26 / 0.309 | static option: -1.05 / 0.155 | **-0.77** / 0.161 | 27% smaller tail loss (Holm p = 0.007), 4% higher cost |
| Merton jumps, stock + option | -6.34 / 0.281 | delta-gamma: -2.71 / 0.570 | static option: -0.96 / 0.241 | **-0.76** / 0.227 | 20% smaller tail loss (Holm p = 0.007), 6% lower cost |
| S&P 500 / VIX, 2009-2018, out of sample (VIX-implied option prices) | -1.27 / 0.270 | delta-vega: -0.75 / 0.282 | static option: -0.61 / 0.154 | **-0.47** / 0.157 | 22% smaller tail loss, **not significant** after Holm (p = 0.42) |

The *static option* rule buys a fixed number of options on day 0, never trades
them, and hedges the remaining delta with a no-trade band. Its size and band,
like those of the banded Greek hedges, are chosen on training paths only
([`src/baselines/tuning.py`](src/baselines/tuning.py)). The WW band is not
tuned: γ=100 is one point of a fixed sweep, shown because it matches BS delta's
tail loss at lower cost. Simulated settings use
1,000 shared episodes; the market-data row uses 498 overlapping test windows
and models trained only on 1999-2008. In that row the index and VIX are real,
but **the option prices are computed from VIX, not traded quotes**.

![Out-of-sample frontier on S&P 500 / VIX data](docs/figures/real_data_frontier_cvar.png)

### What the results say

- **Most of the gain over textbook Greeks comes from trading less.** Daily
  delta-vega is an easy target. A tuned buy-and-hold option hedge already
  closes much of the gap to deep hedging, at about the same cost.
- **Deep hedging still adds something under Heston and jumps.** Greeks are
  local; deep hedging optimises the whole P&L distribution, sizes both legs
  jointly and learns when a trade is not worth its cost. That is worth another
  20-27% of tail loss over the best tuned rule. Its P&L spread is not always
  smaller: under Heston it is wider than delta-vega's (0.45 versus 0.39).
- **On market data the evidence is suggestive, not conclusive.** The point
  estimate favours deep hedging for all five training seeds, and its cost
  saving over delta-vega (44%) is significant. Its tail-loss edge is not, after
  a Holm correction: p = 0.056 versus delta-vega and 0.42 versus the static
  rule.
- **Risk-averse SAC roughly rediscovers delta hedging.** With λ = 3 it reaches
  std 0.47 and CVaR -1.36 at BS delta's cost (0.433, -1.28), slightly but
  significantly worse. It does not find the cheaper no-trade region.
  The budgets are very different: SAC sees 300k environment steps, while each
  deep hedger sees about 369 million simulated steps (1,500 batches of 8,192
  paths of 30 days), plus exact gradients through the P&L.

See [Known Limitations](#known-limitations) and the
[2026-12-29 corrections](RESULTS.md#corrections-and-stronger-baselines-2026-12-29).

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

## Key Results in detail

**S&P 500 / VIX, out of sample.** Trained on 1999-2008 and tested on
2009-2018, a deep hedger using the stock and a 60-day option has a 95% CVaR
loss of 0.47, versus 0.61 for the best tuned rule, 0.75 for delta-vega and 1.27
for BS delta. Over the 126 paired block-bootstrap tests, the gain over BS delta
survives a Holm correction; the gains over delta-vega (p = 0.056) and the tuned
rule (p = 0.42) do not. Five training seeds give losses between 0.46 and 0.50.
The same network trained on simulated paths does not transfer.

**Robustness, corrected for multiple testing.** Over a 6 x 6 grid of
volatility (10-40%) and cost rate (0-1%), with 540 paired tests against BS
delta Holm-corrected as one family:

| Policy | CVaR better / worse / n.s. | Std better / worse / n.s. | Cheaper cells |
|---|---|---|---|
| Deep hedge (CVaR) | 10 / 0 / 26 | 6 / **21** / 9 | 30 of 30 |
| WW band, γ=100 | 10 / 0 / 26 | 3 / 9 / 24 | 30 of 30 |
| SAC, λ=3 | 2 / 12 / 22 | 1 / 27 / 8 | 10 of 30 |

The deep hedger and the WW band protect the tail at least as well as BS delta
everywhere, and better at cost rates of 0.5% and above. The price is a wider
P&L spread: the deep hedger's std is significantly *worse* in 21 of 36 cells.

![Holm verdicts over the grid](docs/figures/robustness_holm_cvar.png)

**Stochastic volatility and jumps (model-consistent pricing).** With the
option marked under its own model and a 60-day ATM call as a second
instrument, deep hedging cuts the 95% CVaR loss versus BS delta from 1.95 to
0.77 under Heston and from 6.34 to 0.76 under Merton jumps. Against the best
tuned rule the gain is 27% and 20%.

**Cost-versus-risk frontier (GBM, 1,000 shared episodes).** The WW band
(γ=10) and a CVaR-trained deep hedger cut transaction cost versus BS delta by
24% and 12% at a 95% CVaR that is statistically indistinguishable from it.

Details for all of these: [RESULTS.md](RESULTS.md#corrections-and-stronger-baselines-2026-12-29).

![Cost versus risk frontier](docs/figures/frontier_std.png)

> **Accounting fix (2026-12-05).** Earlier results used P&L that let the hedger
> earn the stock's drift for free and skipped the closing trade at expiry. The
> environment now uses a self-financing cash account, liquidates at expiry and
> simulates a real-world drift `mu = 0.10`. The legacy SAC-only results are
> kept in [RESULTS.md](RESULTS.md#main-comparison) for reference.

## Architecture

```text
Simulation (GBM, Heston, Merton)  --\
                                     >-- HedgingEnv (self-financing P&L)
S&P 500 / VIX windows             --/            |
                                                 |
   Deep hedging (pathwise gradients) --\         |
   SAC (Stable-Baselines3)           ---+-- policies --> shared-seed backtest
   WW band, Greeks, tuned rules      --/                      |
                                          paired bootstrap + Holm, frontier
                                          plots, Streamlit dashboard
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

On Linux the default PyPI `torch` wheel includes CUDA. For the smaller CPU
build, run `pip install torch --index-url https://download.pytorch.org/whl/cpu`
first.

For reproducible runtime installs (CPU `torch`), use the hashed lockfile matching the Python
minor version: `pip install -r requirements-py311.lock.txt` or
`pip install -r requirements-py312.lock.txt`.

## Reproduce every result

```bash
make reproduce
```

This unpacks the trained SAC checkpoints from the tarball in
[`release/`](release/) (skipped if they are already under `checkpoints/`), checks every file against
the SHA-256 values in [`release/MANIFEST.json`](release/MANIFEST.json), then
regenerates each headline table and compares it with
[`reference_results/`](reference_results/). The steps are the SAC evaluation,
the frontier, Heston/Merton, the real-data backtest and the Holm-corrected
grid. Deep hedgers are retrained from fixed seeds, so on a CPU the full run
can take a few hours. With the same machine and thread count the regenerated
tables are bit-identical to the reference; otherwise expect small differences. `make verify` re-runs only the comparison.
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
for fixed-seed callback evaluation. `best_model.zip` is the checkpoint with the
highest mean *training objective* (`eval/mean_objective`) on those paths; raw
P&L is logged as `eval/mean_reward`.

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
make frontier SAC="0=checkpoints/sac_p0_<stamp> 3=checkpoints/sac_ra3_<stamp>"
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
delta, model delta, Whalley-Wilmott, delta-gamma, delta-vega and the tuned
banded and static option hedges. It writes `summary.csv`, paired CIs with Holm
p-values (`paired_ci.csv`), the tuning grid (`tuning.csv`) and results for
extra training seeds (`seeds.csv`).

### 7. Real-data backtest

```bash
make real-data
```

`experiments/real_data.py` cuts `data/market/spx_vix.csv` into 30-day
windows, trains deep hedgers on 1999-2008 (or on simulation) and tests every
policy on 2009-2018 with `HistoricalHedgingEnv`.

### 8. Holm-corrected robustness grid

```bash
make robustness-tests SAC="3=checkpoints/sac_ra3_<stamp>"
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
|   |-- baselines/        Whalley-Wilmott band, Greek hedges, tuned banded/static hedges
|   |-- data/             S&P 500 / VIX loader and episode windows
|   |-- envs/             Gymnasium hedging environment and historical replay
|   |-- training/         SAC training, deep hedging, env factory, callbacks, HPO
|   |-- evaluation/       Backtest, metrics, robustness, Plotly charts
|   `-- dashboard/        Streamlit dashboard
|-- experiments/          Frontier, model, real-data and robustness experiments
|-- scripts/              Reproduce, release packaging, verified unpack, data build
|-- reference_results/    Published summary tables that make reproduce checks
|-- release/              Trained checkpoints (tarball) and their SHA-256 manifest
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
- The market-data backtest is semi-synthetic: the index and VIX are real, but
  options are marked at VIX on a flat surface rather than at traded quotes. It
  uses the S&P 500 index (1999-2018), not SPY.
- SAC uses one training seed and 300k steps per setting. A larger budget or a
  terminal-risk formulation may do better.
- The Heston and Merton hedgers know the true model parameters.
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
