# Results

All main comparison results were produced with:

```bash
python -m src.evaluation.evaluate \
    --checkpoint checkpoints/sac_hedging_20260721_002714/best_model.zip \
    --vecnorm checkpoints/sac_hedging_20260721_002714/best_vecnorm.pkl \
    --n-episodes 1000 \
    --output-dir results/phase6_eval_1000
```

Training config: `configs/training.yaml`  
Checkpoint: `checkpoints/sac_hedging_20260721_002714/best_model.zip`  
Training duration represented by checkpoint: 300,000 environment steps  
Evaluation episodes: 1,000 shared seeds per policy  
Robustness sweep: 200 episodes per `(kappa, sigma)` pair

## Corrections and stronger baselines (2026-12-29)

This section holds the **current results**. An audit found the problems below,
so every experiment was re-run. The sections further down dated 2026-12-05 or
earlier are kept as a record; where they disagree, this section is right.

### What changed

1. **SAC checkpoint selection.** `best_model.zip` was chosen on raw mean P&L,
   even for risk-averse runs. With `mu > r`, unhedged stock earns more on
   average, so this favoured policies that hedge less. The published λ = 0.3
   and λ = 3 models were from step 50,000 of 300,000. Checkpoints are now
   chosen on the training objective, on 200 fixed validation paths that are
   disjoint from the test seeds, every 25,000 steps. SAC was retrained: the
   λ = 3 std falls from 0.84 to 0.47.
2. **CVaR training.** The Rockafellar-Uryasev VaR level was a learned scalar
   starting at 0 with learning rate 1e-3. It could not travel far enough (about
   0.63 against a true VaR of 1.30 under GBM), so training weighted a wider
   tail than 5%. The level is now the exact batch VaR.
3. **Cost-aware option baselines.** Daily delta-vega and delta-gamma pay to
   rebalance two instruments every day. The new rules add no-trade bands, or
   buy a fixed number of options once and never trade them. Bands and sizes are
   grid-searched for CVaR on training paths only (`src/baselines/tuning.py`,
   `tuning.csv`).
4. **Merton comparison.** The best daily Greek hedge under Merton is
   delta-gamma (-2.71), not delta-vega (-4.65) as the README stated.
5. **Reporting.** Paired CIs, Holm p-values and extra training seeds are now
   written by the experiments themselves.

### GBM frontier (stock only)

| Policy | Mean P&L | Std P&L | CVaR 95% | Mean cost |
|---|---:|---:|---:|---:|
| BS delta | -0.267 | 0.433 | -1.278 | 0.282 |
| No hedge | -0.442 | 4.778 | -13.831 | 0.000 |
| SAC, λ=0 | -0.098 | 2.673 | -7.002 | 0.250 |
| SAC, λ=0.03 | -0.168 | 2.136 | -5.753 | 0.294 |
| SAC, λ=0.3 | -0.240 | 0.632 | -1.573 | 0.234 |
| SAC, λ=3 | -0.270 | 0.466 | -1.362 | 0.282 |
| Deep hedging, MV λ=0.03 | -0.075 | 1.486 | -3.884 | 0.196 |
| Deep hedging, MV λ=0.3 | -0.202 | 0.517 | -1.423 | 0.238 |
| Deep hedging, stock, MV λ=3 | -0.237 | 0.470 | -1.311 | 0.263 |
| Deep hedging, stock, CVaR | -0.233 | 0.521 | -1.330 | 0.250 |
| WW band, γ=0.01 | -0.225 | 1.798 | -3.451 | 0.130 |
| WW band, γ=0.1 | -0.177 | 0.950 | -1.936 | 0.154 |
| WW band, γ=1 | -0.178 | 0.634 | -1.534 | 0.181 |
| WW band, γ=10 | -0.200 | 0.500 | -1.320 | 0.214 |
| WW band, γ=100 | -0.227 | 0.451 | -1.254 | 0.243 |
| WW band, γ=1000 | -0.246 | 0.437 | -1.256 | 0.262 |

Against BS delta (paired bootstrap, 45 tests in one Holm family):

| Policy | Versus | Δ std | Δ CVaR 95% | Δ cost | Holm p (CVaR) |
|---|---|---|---|---|---:|
| WW band, γ=10 | BS delta | +0.067 [0.052, 0.083] | -0.042 [-0.114, 0.025] | -0.068 [-0.070, -0.066] | 1.000 |
| WW band, γ=100 | BS delta | +0.018 [0.010, 0.027] | +0.024 [-0.018, 0.066] | -0.039 [-0.040, -0.038] | 1.000 |
| Deep hedging, stock, CVaR | BS delta | +0.088 [0.068, 0.110] | -0.052 [-0.157, 0.048] | -0.032 [-0.033, -0.032] | 1.000 |
| Deep hedging, stock, MV λ=3 | BS delta | +0.037 [0.023, 0.052] | -0.032 [-0.103, 0.035] | -0.019 [-0.020, -0.018] | 1.000 |
| SAC, λ=0.3 | BS delta | +0.199 [0.172, 0.226] | -0.295 [-0.412, -0.179] | -0.048 [-0.050, -0.047] | 0.005 |
| SAC, λ=3 | BS delta | +0.033 [0.023, 0.043] | -0.084 [-0.137, -0.032] | -0.000 [-0.001, 0.001] | 0.018 |

- WW is still the frontier. The CVaR deep hedger is 12% cheaper than BS delta
  at an equal tail, with a wider spread.
- Risk-averse SAC now lands close to BS delta: slightly but significantly
  worse on std and CVaR, at the same cost. The earlier conclusion that SAC
  fails to hedge was mostly a checkpoint-selection artefact. It still does not
  find the no-trade region, and it uses one seed and 300k environment steps
  (each deep hedger sees about 369 million simulated steps).

### Heston (stock + option)

| Policy | Mean P&L | Std P&L | CVaR 95% | Mean cost |
|---|---:|---:|---:|---:|
| BS delta | -0.301 | 0.692 | -1.951 | 0.291 |
| Model delta | -0.286 | 0.768 | -2.096 | 0.294 |
| No hedge | -0.613 | 4.079 | -10.594 | 0.000 |
| WW band, γ=10 | -0.239 | 0.720 | -1.901 | 0.224 |
| WW band, γ=100 | -0.263 | 0.700 | -1.913 | 0.253 |
| Deep hedging, stock, MV λ=3 | -0.308 | 0.682 | -1.945 | 0.261 |
| Deep hedging, stock, CVaR | -0.297 | 0.705 | -1.860 | 0.246 |
| Delta-gamma, daily | -0.676 | 1.225 | -2.976 | 0.669 |
| Delta-vega, daily | -0.311 | 0.388 | -1.262 | 0.309 |
| Delta-vega, tuned band | -0.230 | 0.404 | -1.135 | 0.225 |
| Delta-gamma, tuned band | -0.251 | 0.751 | -1.684 | 0.260 |
| Static option, tuned | -0.167 | 0.499 | -1.046 | 0.155 |
| Deep hedging, stock + option, MV λ=3 | -0.164 | 0.363 | -0.937 | 0.196 |
| **Deep hedging, stock + option, CVaR** | -0.128 | 0.450 | -0.766 | 0.161 |

| Policy | Versus | Δ std | Δ CVaR 95% | Δ cost | Holm p (CVaR) |
|---|---|---|---|---|---:|
| Deep hedging, stock + option, CVaR | BS delta | -0.242 [-0.286, -0.200] | +1.186 [1.018, 1.362] | -0.130 [-0.133, -0.126] | 0.007 |
| Deep hedging, stock + option, CVaR | Delta-vega, daily | +0.062 [0.034, 0.089] | +0.496 [0.381, 0.611] | -0.148 [-0.154, -0.142] | 0.007 |
| Deep hedging, stock + option, CVaR | Delta-gamma, daily | -0.775 [-0.824, -0.728] | +2.210 [1.997, 2.418] | -0.508 [-0.533, -0.484] | 0.007 |
| Deep hedging, stock + option, CVaR | Static option, tuned | -0.049 [-0.066, -0.032] | +0.280 [0.220, 0.344] | +0.006 [0.005, 0.007] | 0.007 |

Training-seed sensitivity of the CVaR deep hedger:

| Training seed | Std P&L | CVaR 95% | Mean cost |
|---:|---:|---:|---:|
| 0 | 0.450 | -0.766 | 0.161 |
| 1 | 0.448 | -0.763 | 0.160 |
| 2 | 0.448 | -0.760 | 0.162 |

### Merton jumps (stock + option)

| Policy | Mean P&L | Std P&L | CVaR 95% | Mean cost |
|---|---:|---:|---:|---:|
| BS delta | -0.328 | 1.632 | -6.343 | 0.281 |
| Model delta | -0.321 | 1.629 | -6.354 | 0.277 |
| No hedge | -0.399 | 5.198 | -15.276 | 0.000 |
| WW band, γ=10 | -0.255 | 1.624 | -6.151 | 0.214 |
| WW band, γ=100 | -0.286 | 1.628 | -6.258 | 0.243 |
| Deep hedging, stock, MV λ=3 | -0.299 | 1.537 | -5.711 | 0.239 |
| Deep hedging, stock, CVaR | -0.289 | 1.735 | -5.132 | 0.197 |
| Delta-gamma, daily | -0.624 | 0.948 | -2.711 | 0.570 |
| Delta-vega, daily | -0.352 | 1.275 | -4.654 | 0.304 |
| Delta-vega, tuned band | -0.248 | 1.169 | -4.046 | 0.199 |
| Delta-gamma, tuned band | -0.345 | 0.681 | -1.928 | 0.304 |
| Static option, tuned | -0.241 | 0.475 | -0.955 | 0.241 |
| Deep hedging, stock + option, MV λ=3 | -0.205 | 0.410 | -1.063 | 0.206 |
| **Deep hedging, stock + option, CVaR** | -0.233 | 0.472 | -0.762 | 0.227 |

| Policy | Versus | Δ std | Δ CVaR 95% | Δ cost | Holm p (CVaR) |
|---|---|---|---|---|---:|
| Deep hedging, stock + option, CVaR | BS delta | -1.160 [-1.442, -0.863] | +5.581 [4.059, 6.924] | -0.054 [-0.059, -0.048] | 0.007 |
| Deep hedging, stock + option, CVaR | Delta-vega, daily | -0.804 [-1.075, -0.514] | +3.892 [2.676, 5.072] | -0.077 [-0.083, -0.071] | 0.007 |
| Deep hedging, stock + option, CVaR | Delta-gamma, daily | -0.476 [-0.730, -0.224] | +1.949 [1.141, 2.889] | -0.343 [-0.356, -0.330] | 0.007 |
| Deep hedging, stock + option, CVaR | Static option, tuned | -0.004 [-0.038, 0.031] | +0.193 [0.114, 0.284] | -0.014 [-0.014, -0.013] | 0.007 |

Training-seed sensitivity of the CVaR deep hedger:

| Training seed | Std P&L | CVaR 95% | Mean cost |
|---:|---:|---:|---:|
| 0 | 0.472 | -0.762 | 0.227 |
| 1 | 0.481 | -0.753 | 0.227 |
| 2 | 0.470 | -0.751 | 0.230 |

Each model's paired table is one Holm family of 138 tests. The best rule on
training paths is the static option in both models. Deep hedging beats it on
CVaR by 27% (Heston) and 20% (Merton). Under Heston its std is wider than daily
delta-vega's.

### S&P 500 / VIX, 2009-2018 (out of sample, VIX-implied option prices)

| Policy | Mean P&L | Std P&L | CVaR 95% | Mean cost |
|---|---:|---:|---:|---:|
| BS delta | 0.281 | 0.593 | -1.267 | 0.270 |
| BS delta (realized vol) | 0.212 | 0.657 | -1.418 | 0.299 |
| No hedge | 0.095 | 2.754 | -6.798 | 0.000 |
| WW band, γ=10 | 0.362 | 0.662 | -1.425 | 0.201 |
| WW band, γ=100 | 0.327 | 0.619 | -1.340 | 0.228 |
| Deep hedging, stock, trained on simulation | 0.338 | 0.643 | -1.462 | 0.242 |
| Deep hedging, stock, trained on 1999-2008 | 0.336 | 0.785 | -1.733 | 0.189 |
| Deep hedging, stock, 1999-2008 + realized vol | 0.360 | 0.712 | -1.368 | 0.186 |
| Delta-gamma, daily | -0.500 | 1.141 | -2.732 | 0.463 |
| Delta-vega, daily | 0.082 | 0.383 | -0.749 | 0.282 |
| Delta-vega, tuned band | 0.151 | 0.382 | -0.595 | 0.210 |
| Delta-gamma, tuned band | -0.028 | 0.629 | -1.368 | 0.182 |
| Static option, tuned | 0.124 | 0.392 | -0.612 | 0.154 |
| Deep hedging, stock + option, trained on simulation | -0.110 | 0.658 | -1.504 | 0.162 |
| **Deep hedging, stock + option, trained on 1999-2008** | 0.155 | 0.360 | -0.475 | 0.157 |
| Deep hedging, stock + option, 1999-2008 + realized vol | 0.199 | 0.378 | -0.447 | 0.157 |

| Policy | Versus | Δ std | Δ CVaR 95% | Δ cost | Holm p (CVaR) |
|---|---|---|---|---|---:|
| Deep hedging, stock + option, trained on 1999-2008 | BS delta | -0.234 [-0.309, -0.152] | +0.793 [0.392, 1.041] | -0.113 [-0.120, -0.107] | 0.006 |
| Deep hedging, stock + option, trained on 1999-2008 | Delta-vega, daily | -0.023 [-0.056, 0.010] | +0.275 [0.094, 0.443] | -0.125 [-0.134, -0.115] | 0.056 |
| Deep hedging, stock + option, trained on 1999-2008 | Static option, tuned | -0.032 [-0.058, -0.006] | +0.137 [0.017, 0.264] | +0.003 [0.001, 0.005] | 0.422 |
| Deep hedging, stock + option, 1999-2008 + realized vol | BS delta | -0.215 [-0.296, -0.129] | +0.821 [0.396, 1.105] | -0.114 [-0.120, -0.107] | 0.006 |
| Deep hedging, stock + option, 1999-2008 + realized vol | Delta-vega, daily | -0.004 [-0.040, 0.033] | +0.303 [0.070, 0.508] | -0.125 [-0.134, -0.116] | 0.267 |
| Deep hedging, stock + option, 1999-2008 + realized vol | Static option, tuned | -0.014 [-0.045, 0.020] | +0.165 [-0.014, 0.323] | +0.003 [0.001, 0.004] | 0.987 |

Training-seed sensitivity of the deep hedger trained on 1999-2008:

| Training seed | Std P&L | CVaR 95% | Mean cost |
|---:|---:|---:|---:|
| 0 | 0.360 | -0.475 | 0.157 |
| 1 | 0.360 | -0.462 | 0.155 |
| 2 | 0.362 | -0.494 | 0.156 |
| 3 | 0.363 | -0.472 | 0.159 |
| 4 | 0.365 | -0.499 | 0.157 |

- **The tail-loss gain over delta-vega is no longer significant after Holm**
  (adjusted p = 0.056 over 126 tests; it was 0.03 over 72). The 44% cost
  saving is.
- **Against the static option rule the gain is 22%, with adjusted p = 0.42**,
  at almost the same cost. Read it as suggestive.
- All five training seeds beat every rule, so the uncertainty comes from the
  test sample, not from training luck.

### Robustness grid

Better / worse / not significant versus BS delta in 36 cells (540 tests, one
Holm family):

| Policy | CVaR 95% | P&L std | Mean cost |
|---|---|---|---|
| Deep hedging, stock, CVaR | 10 / 0 / 26 | 6 / 21 / 9 | 30 / 0 / 6 |
| Deep hedging, stock, MV λ=3 | 5 / 0 / 31 | 3 / 14 / 19 | 30 / 0 / 6 |
| WW band, γ=100 | 10 / 0 / 26 | 3 / 9 / 24 | 30 / 0 / 6 |
| WW band, γ=10 | 9 / 2 / 25 | 1 / 24 / 11 | 30 / 0 / 6 |
| SAC, λ=3 | 2 / 12 / 22 | 1 / 27 / 8 | 10 / 0 / 26 |

The CVaR deep hedger and the γ = 100 band are never significantly worse on
CVaR and better in 10 cells, all at cost rates of 0.5% or more. The deep
hedger's std is significantly **worse in 21 cells**: it trades spread for tail
protection and cost.

## Main Comparison

| Metric | RL Agent | BS Delta | Zero Hedge | RL vs BS |
|--------|----------|----------|------------|----------|
| P&L Std Dev | 2.563 | 0.449 | 4.552 | -470.7% |
| Mean P&L | 0.307 | 0.102 | -0.122 | +199.6% |
| CVaR @ 95% | -6.815 | -0.939 | -13.156 | -625.6% |
| Mean Tx Cost | 0.192 | 0.224 | 0.000 | +14.4% |
| Cost Efficiency | 13.379 | 2.007 | Inf | -566.5% |

## Robustness: Volatility Regime

Testing at fixed `kappa=0.001`, varying `sigma`. The model was trained with
volatility randomisation in `[0.10, 0.40]`.

| Sigma | RL Std | BS Std | Improvement |
|-------|--------|--------|-------------|
| 0.10 | 1.659 | 0.277 | -499.0% |
| 0.15 | 2.378 | 0.375 | -533.3% |
| 0.20 | 2.704 | 0.485 | -457.2% |
| 0.25 | 3.288 | 0.600 | -448.2% |
| 0.30 | 3.409 | 0.713 | -378.0% |
| 0.40 | 6.547 | 0.939 | -597.5% |

## Robustness: Transaction Cost Regime

Testing at fixed `sigma=0.20`, varying `kappa`.

| Kappa | RL Std | BS Std | Improvement |
|-------|--------|--------|-------------|
| 0.000 | 2.689 | 0.472 | -469.9% |
| 0.001 | 2.704 | 0.485 | -457.2% |
| 0.002 | 2.722 | 0.506 | -438.4% |
| 0.005 | 2.792 | 0.599 | -366.0% |
| 0.010 | 2.959 | 0.822 | -260.1% |

## Interpretation

The SAC checkpoint trades less than the Black-Scholes delta baseline and reduces
mean transaction cost from 0.224 to 0.192. That is a real cost improvement, but
the policy currently accepts much larger hedge error. Its P&L standard deviation
is 2.563 versus 0.449 for BS delta, and its 95% CVaR is materially worse.

The robustness sweep shows the same pattern across volatility and transaction
cost regimes: BS delta remains a much stronger risk hedge, while the RL policy
only has a cost advantage. The gap narrows at high transaction costs, but not
enough for the current checkpoint to outperform BS on P&L variance.

The honest conclusion is that the pipeline is working, but this checkpoint is
not yet a better hedging policy. Phase 6 therefore documents a reproducible
baseline for future HPO or longer training rather than claiming a false win.

## Reproduction

```bash
# Train
python -m src.training.train --config configs/training.yaml

# Evaluate
python -m src.evaluation.evaluate \
    --checkpoint checkpoints/sac_p0_20261205_100650/best_model.zip \
    --vecnorm checkpoints/sac_p0_20261205_100650/best_vecnorm.pkl \
    --n-episodes 1000
```

Evaluation outputs are written to `results/evaluation_<timestamp>/` unless
`--output-dir` is provided.

## Experiment checkpoint (2026-11-06)

This dated section is appended to preserve the generated E0, E1, and E6
experiment artifacts. Existing RESULTS.md numbers above are unchanged. The
paste-ready values and source paths are in
`docs/experiments/E7_results_tables.md`; the Word-report figure/table list is
in `docs/experiments/E7_word_figures_tables.md`.

### Completed experiments

- E0 checkpoint reevaluation completed with both batched and legacy
  backtesters. Sources: `results/E0_batched_1000/` and
  `results/E0_legacy_1000/`.
- E1 five-seed, 300,000-step baseline completed for seeds 0--4. Source:
  `results/experiments/baseline_multiseed_e1/`.
- E6 Heston/Merton evaluation completed for the five E1 checkpoints. No
  retraining was performed. Source:
  `results/experiments/e6_market_robustness/`.

### NOT RUN experiments

- E2: five-seed 2,000,000-step training — NOT RUN. No long-budget result or
  plateau conclusion is supported.
- E3: multi-seed risk-aversion sweep — NOT RUN. No risk-aversion effect is
  supported.
- E4: fixed HPO and best-configuration retraining — NOT RUN. No HPO selection-
  bias estimate is supported.
- E5: observation-mode ablation — NOT RUN. No conclusion about BS-delta or
  sigma leakage is supported.

These NOT RUN statuses remain limitations for the report.

## Accounting fix (2026-12-05)

### What changed

The legacy environment let a hedger earn the stock's drift for free: stock was
held without a funding cost, the premium received for the short call earned no
interest, the path drift equalled `r`, and the closing trade at expiry was not
charged. Under that accounting a frictionless BS-delta hedge earned about
+0.32 per episode (3,000-path check, `kappa=0`), and fully hedging earned more.

The environment now:

- keeps a self-financing cash account (`cash_account: true`): it starts at the
  premium `C0`, pays for each trade and its cost, and grows by `exp(r*dt)` per
  step;
- charges the closing trade at expiry (`liquidate_at_expiry: true`);
- simulates the underlying with a real-world drift (`mu: 0.10`), while option
  marks and `bs_delta` still use the risk-neutral `r`;
- trains SAC with `gamma: 1.0`, matching the undiscounted 30-step terminal
  objective.

With the cash account, frictionless BS-delta hedging has mean P&L of about
zero for any drift (+0.005 at `mu=0.10` over 3,000 paths, versus +0.32 under
the legacy accounting). This is covered by `test_cash_account_removes_free_drift`
and the exact identity in `test_cash_account_identity`.

### Re-evaluation

New SAC run: `configs/training.yaml` with `total_timesteps: 300_000` (same
budget as the legacy checkpoint), seed 42, best-model checkpoint. Evaluation:
1,000 shared-seed episodes, 10,000 bootstrap resamples, 200 episodes per
robustness cell. Outputs: `results/p0_eval_1000/` (git-ignored).

| Metric | RL Agent | BS Delta | Zero Hedge |
|--------|---------:|---------:|-----------:|
| Mean P&L | -0.005 | -0.267 | -0.442 |
| P&L Std Dev | 2.617 | 0.433 | 4.778 |
| CVaR @ 95% | -7.218 | -1.278 | -13.831 |
| Mean Tx Cost | 0.228 | 0.282 | 0.000 |

Paired bootstrap 95% CIs for RL minus BS: mean P&L +0.262 [0.099, 0.425];
std P&L +2.18 [2.03, 2.34]; CVaR -5.94 [-6.46, -5.32].

Robustness, std P&L:

| Sigma (`kappa=0.001`) | RL | BS Delta |
|---:|---:|---:|
| 0.10 | 1.378 | 0.244 |
| 0.15 | 2.022 | 0.350 |
| 0.20 | 2.758 | 0.464 |
| 0.25 | 2.376 | 0.583 |
| 0.30 | 2.841 | 0.706 |
| 0.40 | 5.904 | 0.949 |

| Kappa (`sigma=0.20`) | RL | BS Delta |
|---:|---:|---:|
| 0.0000 | 2.756 | 0.446 |
| 0.0005 | 2.757 | 0.453 |
| 0.0010 | 2.758 | 0.464 |
| 0.0020 | 2.760 | 0.492 |
| 0.0050 | 2.766 | 0.622 |
| 0.0100 | 2.779 | 0.918 |

### Interpretation

BS delta now shows its true cost of hedging (mean -0.267, almost all of it
transaction cost including the closing trade) instead of a spurious profit.
The RL agent is still far behind on risk. Its average position is 0.85 shares
against an average delta of 0.55, and its positions correlate only 0.41 with
delta. With `risk_aversion = 0` the reward is expected P&L, so the agent is
doing what it is asked: it is long the stock to collect the 5% equity premium
(`mu - r`), not hedging. The higher mean P&L is a risk premium, not hedging
skill.

The next step is therefore to train with a risk objective (risk-aversion sweep
or CVaR) and compare policies on a cost-versus-risk frontier.

## Cost-versus-risk frontier (2026-12-05)

> **Superseded** by [Corrections and stronger baselines](#corrections-and-stronger-baselines-2026-12-29).
> Kept as a record; the numbers below predate the fixes.

### Setup

All policies run on the same 1,000 shared-seed episodes of the
`eval_environment` in `configs/training.yaml` (GBM, `sigma=0.20`, `mu=0.10`,
`kappa=0.001`, self-financing cash account, liquidation at expiry).
Reproduce with `make frontier SAC="0=<run> 0.03=<run> 0.3=<run> 3=<run>"`;
outputs are in `results/frontier/` (git-ignored).

- **SAC (RL):** per-step reward `pnl - lambda * pnl**2`, `lambda` in
  {0, 0.03, 0.3, 3}, 300k steps each, seed 42, one run per `lambda`.
- **Deep hedging:** MLP trained pathwise on 1,500 batches of 8,192 fresh GBM
  paths, minimising `-E[PnL] + lambda * Var[PnL]` (`lambda` in {0.03, 0.3, 3})
  or CVaR 95% of the loss (Rockafellar-Uryasev). Its pathwise P&L reproduces
  `HedgingEnv` exactly (`tests/test_deep_hedging.py`).
- **Whalley-Wilmott:** no-trade band `delta +/- H`,
  `H = (1.5 e^{-r tau} kappa S Gamma^2 / gamma)^{1/3}`,
  `gamma` in {0.01, 0.1, 1, 10, 100, 1000}.

![Cost versus risk frontier](docs/figures/frontier_std.png)

| Policy | Mean P&L | Std P&L | CVaR 95% | Mean cost | Pareto (std) |
|---|---:|---:|---:|---:|:---:|
| BS delta | -0.267 | 0.433 | -1.278 | 0.282 | yes |
| No hedge | -0.442 | 4.778 | -13.831 | 0.000 | yes |
| SAC, λ=0 | -0.005 | 2.617 | -7.218 | 0.228 | |
| SAC, λ=0.03 | -0.100 | 1.841 | -5.291 | 0.249 | |
| SAC, λ=0.3 | -0.190 | 1.073 | -2.716 | 0.192 | |
| SAC, λ=3 | -0.225 | 0.838 | -2.246 | 0.219 | |
| Deep hedging, MV λ=0.03 | -0.075 | 1.486 | -3.884 | 0.196 | |
| Deep hedging, MV λ=0.3 | -0.202 | 0.517 | -1.423 | 0.238 | |
| Deep hedging, MV λ=3 | -0.237 | 0.470 | -1.311 | 0.263 | |
| Deep hedging, CVaR 95% | -0.231 | 0.471 | -1.270 | 0.255 | |
| WW, γ=0.01 | -0.225 | 1.798 | -3.452 | 0.130 | yes |
| WW, γ=0.1 | -0.177 | 0.950 | -1.936 | 0.154 | yes |
| WW, γ=1 | -0.178 | 0.634 | -1.534 | 0.181 | yes |
| WW, γ=10 | -0.200 | 0.500 | -1.320 | 0.214 | yes |
| WW, γ=100 | -0.227 | 0.451 | -1.254 | 0.243 | yes |
| WW, γ=1000 | -0.246 | 0.437 | -1.256 | 0.262 | yes |

Paired bootstrap 95% CIs against BS delta (5,000 resamples, same seeds):

| Policy | Δ cost | Δ CVaR 95% | Δ std |
|---|---|---|---|
| WW, γ=10 | -0.068 [-0.070, -0.066] | -0.042 [-0.114, 0.025] | +0.067 [0.052, 0.083] |
| WW, γ=100 | -0.039 [-0.040, -0.038] | +0.024 [-0.018, 0.066] | +0.018 [0.010, 0.027] |
| Deep hedging, CVaR | -0.027 [-0.028, -0.026] | +0.008 [-0.066, 0.077] | +0.038 [0.024, 0.054] |
| Deep hedging, MV λ=3 | -0.019 [-0.020, -0.018] | -0.032 [-0.103, 0.035] | +0.037 [0.023, 0.052] |
| SAC, λ=3 | -0.063 [-0.065, -0.062] | -0.968 [-1.210, -0.727] | +0.405 [0.357, 0.452] |

### Interpretation

- **Cost-aware hedging beats BS delta on cost at the same tail risk.** The
  WW band at γ=10 cuts mean cost by 24% and the deep hedger (CVaR objective)
  by 10%, with 95% CVaR statistically indistinguishable from BS delta. The
  price is a small rise in P&L standard deviation (+4% to +15%).
- **WW is the efficient frontier here.** Under GBM with proportional costs and
  a known sigma it is the near-optimal asymptotic solution, so it is the right
  bar to beat. Deep hedging gets within a few percent of it without being told
  the structure of the solution.
- **A risk objective fixes most of SAC's problem, but not all of it.**
  Raising λ from 0 to 3 cuts SAC's P&L std by 68% (2.62 to 0.84) and lifts its
  CVaR from -7.2 to -2.2. It remains dominated by both WW and deep hedging.
  The per-step reward gives SAC noisy, delayed credit for a terminal risk
  measure, while deep hedging differentiates the terminal risk directly.
- **Caveats:** one training seed per SAC setting and 300k steps; GBM with a
  known sigma, where WW is close to optimal. The interesting tests for learned
  hedgers are model misspecification (Heston, jumps) and real data, which are
  the next steps.

## Model-consistent pricing and option hedging (2026-12-05)

> **Superseded** by [Corrections and stronger baselines](#corrections-and-stronger-baselines-2026-12-29).
> Kept as a record; the numbers below predate the fixes.

### What changed

Earlier Heston and Merton runs (E6) marked the option with Black-Scholes at a
fixed sigma, so part of the measured P&L was a mismatch between the price path
and the mark rather than hedging error. Now:

- **Heston** options are priced by Fourier inversion (Lewis formula,
  `src/finance/heston.py`) at the current variance `v_t`; **Merton** options by
  the Poisson-weighted Black-Scholes series (`src/finance/merton.py`). Both are
  checked against Black-Scholes limits and Monte Carlo
  (`tests/test_model_pricing.py`).
- `HedgingEnv(pricing="model")` (default) uses these marks and exposes
  `model_delta`; `pricing="bs"` restores the legacy marks. GBM is unchanged.
- `hedge_option=True` adds a second instrument: an ATM call with 60 days to
  expiry at the start, traded at 1% of its premium. The action becomes
  `(shares, options)`.
- New baselines: model delta, delta-gamma and delta-vega
  (`src/baselines/greek_hedges.py`). Deep hedging now trains on a fixed set of
  16,384 model-priced paths and can use the option.

### Results

1,000 shared-seed episodes per policy, `mu = 0.10`, stock cost 0.1%, option
cost 1% of premium. Heston: `kappa=2, theta=v0=0.04, xi=0.5, rho=-0.7`.
Merton: `lam=1, mu_J=-0.05, sigma_J=0.10, sigma=0.20`. Reproduce with
`make model-hedging`; outputs in `results/model_hedging/` (git-ignored).

| Policy | Heston std | Heston CVaR 95% | Heston cost | Merton std | Merton CVaR 95% | Merton cost |
|---|---:|---:|---:|---:|---:|---:|
| BS delta (current vol) | 0.692 | -1.951 | 0.291 | 1.632 | -6.343 | 0.281 |
| Model delta | 0.768 | -2.096 | 0.294 | 1.629 | -6.354 | 0.277 |
| WW band, γ=10 | 0.720 | -1.901 | 0.224 | 1.624 | -6.151 | 0.214 |
| Deep hedging, stock only, CVaR | 0.684 | -1.902 | 0.250 | 1.571 | -5.983 | 0.246 |
| Delta-gamma (stock + option) | 1.225 | -2.976 | 0.669 | 0.948 | -2.711 | 0.570 |
| Delta-vega (stock + option) | 0.388 | -1.262 | 0.309 | 1.275 | -4.654 | 0.304 |
| **Deep hedging, stock + option, MV λ=3** | **0.363** | -0.937 | 0.196 | **0.410** | -1.063 | **0.206** |
| **Deep hedging, stock + option, CVaR** | 0.408 | **-0.789** | **0.170** | 0.424 | **-0.860** | 0.226 |
| No hedge | 4.079 | -10.594 | 0.000 | 5.198 | -15.276 | 0.000 |

![Heston frontier](docs/figures/heston_frontier_cvar.png)

![Merton frontier](docs/figures/merton_frontier_cvar.png)

Paired bootstrap 95% CIs (5,000 resamples, same seeds) for the deep hedger
with the option (CVaR objective) minus the best classical policy:

| Model | Versus | Δ std | Δ CVaR 95% | Δ cost |
|---|---|---|---|---|
| Heston | delta-vega | +0.020 [-0.005, 0.043] | +0.474 [0.371, 0.578] | -0.140 [-0.145, -0.134] |
| Heston | BS delta | -0.285 [-0.325, -0.246] | +1.163 [1.006, 1.337] | -0.121 [-0.124, -0.118] |
| Merton | delta-vega | -0.851 [-1.114, -0.558] | +3.794 [2.613, 4.938] | -0.078 [-0.084, -0.072] |
| Merton | BS delta | -1.208 [-1.491, -0.908] | +5.483 [3.958, 6.788] | -0.055 [-0.060, -0.049] |

(Positive Δ CVaR means a smaller expected loss in the worst 5% of episodes.)

### Interpretation

- **Stock-only hedging cannot remove volatility or jump risk.** Under Heston
  and Merton every stock-only policy, learned or analytical, sits at about the
  same risk. The model delta is no better than the BS delta at the current
  volatility; under Heston with `rho = -0.7` it is slightly worse, a known
  effect (the minimum-variance delta differs from the model delta).
- **The option hedge matters, and learning how to use it matters more.**
  Under Heston, delta-vega cuts std from 0.69 to 0.39, and the deep hedger with
  the same two instruments matches that spread while cutting the 95% CVaR loss
  by a further 38% (-1.26 to -0.79) and cost by 45% (0.31 to 0.17).
- **Under jumps the learned hedger wins by a wide margin.** Greek hedges are
  local and cannot anticipate a jump; delta-gamma helps but trades
  expensively. The deep hedger with the option cuts the Merton 95% CVaR loss
  from 6.34 (BS delta) and 4.65 (delta-vega) to 0.86, with lower cost.
- **Caveats:** one training seed per deep hedger; parameters are known to the
  pricer (no calibration error); volatility and jump risk are unpriced; the
  hedge option is marked at model value with a flat 1% cost. Real-data
  backtesting is the next step.

## Real-data backtest: S&P 500 and VIX, 2009-2018 out of sample (2026-12-05)

> **Superseded** by [Corrections and stronger baselines](#corrections-and-stronger-baselines-2026-12-29).
> Kept as a record; the numbers below predate the fixes.

### Setup

- **Data:** S&P 500 index daily closes and CBOE VIX, 1999-2018
  (`data/market/`, provenance in its README). SPY itself could not be
  downloaded from the build environment; VIX is defined on the index, so the
  pair is consistent.
- **Episodes:** 30-trading-day windows rescaled to start at 100, hedging a
  short 30-day ATM call. The option, and the 60-day ATM hedge option, are
  marked with Black-Scholes at VIX / 100 on each date (flat implied-vol
  surface). Flat 2% rate, stock cost 0.1%, option cost 1% of premium.
- **Split:** deep hedgers train on the 2,464 windows that end by 2008-12-31
  (including the 2008 crisis) or on simulated GBM paths. **Everything is
  tested on 498 windows starting 2009-01-02 to 2018-11-14**, one every 5
  trading days, which no hedger saw during training.
- **Realized volatility:** trailing 20-day close-to-close volatility, available
  to `rv_delta` (BS delta at realized vol) and to the `_rv` deep hedgers.
- **Statistics:** test windows overlap, so paired CIs use a circular block
  bootstrap (blocks of 6 windows, 5,000 resamples).

Reproduce with `make real-data`; outputs in `results/real_data/` (git-ignored).

### Results (test period 2009-2018)

| Policy | Mean P&L | Std P&L | CVaR 95% | CVaR 99% | Mean cost |
|---|---:|---:|---:|---:|---:|
| BS delta (VIX) | 0.281 | 0.593 | -1.267 | -1.630 | 0.270 |
| BS delta (realized vol) | 0.212 | 0.657 | -1.418 | -2.014 | 0.299 |
| WW band, γ=10 | 0.362 | 0.662 | -1.425 | -1.857 | 0.201 |
| Deep hedging, stock, trained on simulation | 0.329 | 0.635 | -1.425 | -1.815 | 0.250 |
| Deep hedging, stock, trained on 1999-2008 | 0.309 | 0.656 | -1.332 | -1.867 | 0.205 |
| Deep hedging, stock, 1999-2008 + realized vol | 0.354 | 0.614 | -0.940 | -1.438 | 0.207 |
| Delta-gamma (stock + option) | -0.500 | 1.141 | -2.732 | -3.708 | 0.463 |
| Delta-vega (stock + option) | 0.082 | 0.383 | -0.749 | -1.154 | 0.282 |
| Deep hedging, stock + option, trained on simulation | -0.090 | 0.618 | -1.413 | -1.743 | 0.160 |
| Deep hedging, stock + option, trained on 1999-2008 | 0.173 | 0.354 | -0.472 | -0.680 | 0.159 |
| **Deep hedging, stock + option, 1999-2008 + realized vol** | 0.203 | 0.373 | **-0.424** | -0.730 | **0.159** |
| No hedge | 0.095 | 2.754 | -6.798 | -10.983 | 0.000 |

![Out-of-sample frontier](docs/figures/real_data_frontier_cvar.png)

Block-bootstrap 95% CIs, deep hedger minus reference. The last column is the
Holm-adjusted p-value for Δ CVaR, with all 72 tests in `paired_ci.csv`
(24 comparisons x 3 metrics) treated as one family:

| Policy | Versus | Δ std | Δ CVaR 95% | Δ cost | Holm p (CVaR) |
|---|---|---|---|---|---:|
| Stock + option, 1999-2008 | delta-vega | -0.029 [-0.061, 0.003] | +0.277 [0.106, 0.440] | -0.123 [-0.131, -0.113] | 0.030 |
| Stock + option, 1999-2008 + RV | delta-vega | -0.010 [-0.045, 0.026] | +0.326 [0.101, 0.520] | -0.123 [-0.132, -0.114] | 0.079 |
| Stock + option, 1999-2008 + RV | BS delta | -0.220 [-0.301, -0.135] | +0.844 [0.423, 1.120] | -0.112 [-0.118, -0.105] | 0.014 |
| Stock + option, simulation | delta-vega | +0.235 [0.169, 0.301] | -0.663 [-0.865, -0.412] | -0.122 [-0.133, -0.111] | 0.014 |
| Stock only, 1999-2008 + RV | BS delta | +0.021 [-0.045, 0.093] | +0.327 [0.015, 0.570] | -0.063 [-0.067, -0.060] | 0.451 |
| Stock only, 1999-2008 | BS delta | +0.062 [-0.011, 0.148] | -0.064 [-0.340, 0.167] | -0.066 [-0.069, -0.063] | 1.000 |

(Positive Δ CVaR means a smaller loss in the worst 5% of episodes. Every Δ cost
above survives Holm with adjusted p = 0.014. That is the smallest value
possible here: 5,000 replicates floor each raw p at 0.0002.)

### Interpretation

- **The result holds out of sample on real prices.** Trained only on
  1999-2008, the deep hedger with the option has the same P&L spread as
  delta-vega on 2009-2018, a 43% smaller 95% CVaR loss (0.42 versus 0.75) and
  44% lower cost (0.159 versus 0.282). Against BS delta the CVaR loss falls by
  two thirds.
- **Simulation-trained hedgers do not transfer.** The deep hedger trained on
  GBM paths is no better than BS delta on real data and, with the option, is
  clearly worse than delta-vega. Training on history matters more than the
  network.
- **Realized volatility helps where the hedger has least information.** For
  stock-only hedging it turns a history-trained policy that merely matched BS
  delta into one with a 26% smaller CVaR loss at 23% lower cost. With the
  option available its effect is small and not significant.
- **After a Holm correction (added later the same day),** the stock + option
  hedger trained on 1999-2008 still beats delta-vega on CVaR (adjusted
  p = 0.03) and on cost. The realized-vol variant's CVaR edge over delta-vega
  (adjusted p = 0.08) and the stock-only realized-vol gain over BS delta
  (0.45) are no longer significant. Read them as suggestive, not established.
- **All policies earn a positive mean P&L** because the option is sold at VIX,
  which on average exceeded subsequent realized volatility (the variance risk
  premium); the comparison is about risk and cost, not that premium.
- **Caveats:** options are marked at VIX on a flat surface, not at traded
  quotes, so skew and term-structure effects are missing; adjusted index
  closes without dividends; a flat 2% rate; one training seed; overlapping
  test windows (handled with a block bootstrap).


## Multiple testing and reproducibility (2026-12-05)

> **Superseded** by [Corrections and stronger baselines](#corrections-and-stronger-baselines-2026-12-29).
> Kept as a record; the numbers below predate the fixes.

### Holm-corrected robustness grid

Earlier robustness tables reported point metrics per cell. With 36
(sigma, kappa) cells, several policies and three metrics, some cells will
look significant by chance. `experiments/robustness_tests.py` now:

1. runs every policy on the same 500 seeds in each cell;
2. tests each policy against BS delta on P&L std, 95% CVaR and mean cost with
   a paired bootstrap (2,000 replicates, normal-approximation p-value, so
   p-values are not floored at 1/2,000);
3. Holm-adjusts all 540 p-values (36 cells x 5 policies x 3 metrics) as a
   single family, controlling the family-wise error rate at 5%.

Policies keep the parameters they were trained or built with: the deep
hedgers were trained at kappa = 0.1% with sigma drawn from 10-40%, and the WW
bands use kappa = 0.1%. Off-nominal cells therefore also test robustness to a
misspecified cost rate.

Cells where each policy is significantly better / worse / not different from
BS delta, after Holm:

| Policy | CVaR 95% | P&L std | Mean cost |
|---|---|---|---|
| Deep hedge, CVaR objective | 10 / 0 / 26 | 6 / 14 / 16 | 30 / 0 / 6 |
| Deep hedge, mean-variance (λ = 3) | 5 / 0 / 31 | 3 / 15 / 18 | 30 / 0 / 6 |
| Whalley-Wilmott, γ = 100 | 10 / 0 / 26 | 3 / 9 / 24 | 30 / 0 / 6 |
| Whalley-Wilmott, γ = 10 | 9 / 2 / 25 | 1 / 24 / 11 | 30 / 0 / 6 |
| SAC, risk aversion 3 | 1 / 18 / 17 | 0 / 32 / 4 | 30 / 0 / 6 |

![Holm verdicts, CVaR](docs/figures/robustness_holm_cvar.png)

(Each cell shows the CVaR difference versus BS delta; blue is a significant
improvement after Holm, orange is a significant deterioration and gray is not
significant. Mean-cost "n.s." cells are the six zero-cost cells, where every
policy pays nothing.)

**Interpretation**

- The CVaR-trained deep hedger and the γ = 100 band are **never significantly
  worse than BS delta on tail risk anywhere on the grid**. They are
  significantly better in 10 cells each, all at cost rates of 0.2% or more,
  where rebalancing every step is expensive. They cut transaction cost in
  every cell with non-zero costs.
- At low cost rates (0-0.1%) both trade a little P&L std for that saving.
  That is the expected price of a no-trade region when trading is nearly
  free.
- Risk-averse SAC is significantly worse than BS delta on P&L std in 32 of 36
  cells and on CVaR in 18. That confirms the frontier result: the
  model-free RL policy is dominated.
- The real-data paired tests are Holm-adjusted too (`paired_ci.csv`, columns
  `p_holm_*`). That correction changes two step-4 claims; see the
  Interpretation section of the real-data backtest above.

### One-command reproduction

- `make reproduce` unpacks the v1.1.0 artifacts from `release/` if they are
  missing and verifies each file's SHA-256 against `release/MANIFEST.json`. It then
  regenerates every table in this file from 2026-12-05 onward and compares
  them with `reference_results/` (`scripts/verify_results.py`, relative
  tolerance 5%; text columns such as Holm verdicts must match exactly).
- The SAC checkpoints are loaded, not retrained. Their training configs are
  in `configs/release/`. Deep hedgers are retrained from fixed seeds.
- `make release VERSION=vX.Y.Z` rebuilds the release. It writes a
  deterministic tarball to `release/`, the manifest, and the refreshed
  reference tables.

