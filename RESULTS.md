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
    --checkpoint checkpoints/<your-run>/best_model.zip \
    --vecnorm checkpoints/<your-run>/best_vecnorm.pkl \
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
