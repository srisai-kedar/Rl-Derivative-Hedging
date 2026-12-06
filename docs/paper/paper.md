---
title: "Learning to Hedge Under Frictions: Deep Hedging versus Greeks and Reinforcement Learning on Simulated and Real Markets"
author: "Srisai Kedar K"
date: "December 2026"
abstract: |
  We study the hedging of a short 30-day at-the-money call under proportional transaction costs. We compare four approaches: Black-Scholes delta and other Greek hedges, the Whalley-Wilmott no-trade band, model-free reinforcement learning (Soft Actor-Critic, SAC), and deep hedging, which trains a network pathwise on a terminal risk measure. All policies share one self-financing environment and are evaluated on identical paths with paired bootstrap tests. Under GBM, the Whalley-Wilmott band and a CVaR-trained deep hedger cut transaction cost by 24% and 10% at a tail risk that is statistically indistinguishable from BS delta, and SAC is dominated even with a risk-averse reward. When a 60-day option is available as a second instrument, deep hedging cuts the 95% CVaR loss relative to delta-vega hedging by 38% under Heston and 82% under Merton jumps, at lower cost. On real S&P 500 / VIX data, trained on 1999–2008 and tested on 2009–2018, it cuts the CVaR loss from 0.75 (delta-vega) to 0.47 at 44% lower cost. This result survives a Holm correction over 72 tests. A realized-volatility feature looks helpful but does not survive the correction. Every number can be regenerated with one command from released checkpoints.
---

# 1. Problem

A dealer who sells a call must hedge it. In the Black-Scholes world, continuous delta hedging replicates the option exactly. In practice the hedge is rebalanced discretely, every trade pays a cost proportional to its size, volatility is stochastic, prices jump, and the model is only an approximation. Each rebalance therefore trades tracking error against cost, and that trade-off depends on the market.

We hedge a short European call with strike $K = S_0 = 100$ and 30 daily steps, under a proportional cost of $\kappa = 0.1\%$ of traded notional. The question is whether a learned policy can beat analytical hedges on the cost-risk trade-off, and whether the gain survives model misspecification and real data.

**Accounting.** All policies share one environment with a self-financing cash account. It starts at the option premium $C_0$, pays for each trade and its cost, accrues interest at $r$, and the position is liquidated at expiry. The terminal P&L is
$$
\text{PnL} = B_T + a_T S_T - \kappa |a_T| S_T - (S_T-K)^+ ,
$$
where $a_t$ is the stock position and $B_t$ the cash account. The underlying drifts at a real-world rate $\mu = 10\%$, while pricing uses $r = 5\%$. An earlier version of the environment let the hedger earn the stock's drift for free and skipped the closing trade. Fixing that turned a spurious $+0.32$ mean P&L for frictionless BS delta into the correct value of about zero. This shows why the accounting has to be right before any comparison means anything.

**Related work.** Deep hedging (Buehler et al., 2019) has been extended in several directions:
- to rough volatility (Horvath, Teichmann and Žurič, 2021);
- to architectures that hard-code a no-trade band (Imaki et al., 2021), including Whalley-Wilmott-shaped band priors (Arzel and Lehdili, 2026);
- to empirical training and testing on index options (Mikkilä and Kanniainen, 2023; Zernikov, 2026).

Reinforcement-learning hedgers have been studied for delta hedging (Cao et al., 2021), for gamma and vega hedging with distributional critics (Cao et al., 2023) and on historical S&P 500 options (Bracha, Sakowski and Michańków, 2025). Pickard and Lawryshyn (2023) survey this literature. We contribute a like-for-like comparison of these families under one self-financing accounting, with multiplicity-corrected tests and a one-command reproduction.

# 2. Methods

**Greek baselines.** BS delta at the current volatility; the model delta (Heston or Merton); and, when a hedge option is available, delta-gamma and delta-vega hedges that size the option position to neutralise gamma or vega.

**Whalley-Wilmott (WW).** The asymptotically optimal policy under small proportional costs and exponential utility. The hedger trades only when the position leaves the band $\Delta \pm H$, where $H = \sqrt[3]{1.5\, e^{-r\tau} \kappa S \Gamma^2 / \gamma}$. Risk aversion $\gamma$ traces a frontier.

**SAC.** Soft Actor-Critic (Stable-Baselines3) with a per-step reward $\text{pnl}_t - \lambda\, \text{pnl}_t^2$ for $\lambda \in \{0, 0.03, 0.3, 3\}$, $\gamma = 1$, 300k steps and observation normalisation. The observation holds moneyness, time to expiry, the current position, volatility and the BS delta.

**Deep hedging.** Following Buehler et al. (2019), an MLP maps the state $(\log S/K, \tau, \sigma, a_{t-1})$, plus optionally the hedge option's delta and realized volatility, to the next position. The whole 30-step P&L is computed differentiably on batches of simulated or historical paths, and the network minimises either $-\mathbb{E}[\text{PnL}] + \lambda \operatorname{Var}[\text{PnL}]$ or $\text{CVaR}_{95\%}$ of the loss via the Rockafellar-Uryasev representation. Its pathwise P&L reproduces the environment's P&L exactly (a unit test asserts this), so training and evaluation measure the same quantity.

**Why deep hedging can beat Greeks.** Greek hedges are *local*: they neutralise sensitivities to infinitesimal moves at a single instant and ignore costs and the terminal objective. Deep hedging optimises the *distribution* of terminal P&L directly. It learns when not to trade, how to combine instruments, and how to prepare for jumps that no local sensitivity can see. SAC could in principle learn the same policy, but its per-step reward gives noisy, delayed credit for a terminal risk measure, whereas deep hedging takes the exact gradient through the P&L.

**Evaluation.** Every policy runs on the same seeded paths, so comparisons are paired. We report the P&L standard deviation, $\text{CVaR}_{95\%}$ (the mean of the worst 5% of P&L; higher is better) and mean transaction cost. Confidence intervals use a paired bootstrap, or a circular block bootstrap for overlapping historical windows. Where many tests are reported, p-values are Holm-adjusted as a single family to control the family-wise error rate.

# 3. Results under GBM: the cost-risk frontier

With 1,000 shared episodes at $\sigma = 20\%$, BS delta has std 0.433, CVaR $-1.278$ and cost 0.282 (Figure 1). The WW band is the Pareto frontier, as theory predicts under GBM with a known $\sigma$. At $\gamma = 10$ it cuts cost by 24% at a CVaR that is not significantly different from BS delta ($\Delta = -0.04$, CI [−0.11, 0.03]). The CVaR-trained deep hedger cuts cost by 10% at equal tail risk ($\Delta \text{CVaR} = +0.01$, CI [−0.07, 0.08]). It gets within a few percent of WW without being told the shape of the solution. Architectures that build the band in (Imaki et al., 2021; Arzel and Lehdili, 2026) are a natural way to close that gap.

SAC with a risk-neutral reward does not hedge: its P&L std is 2.62, because it is long the stock to collect the equity premium $\mu - r$. A risk-averse reward ($\lambda = 3$) cuts its std by 68%, to 0.84, but SAC stays dominated by both WW and deep hedging.

![Cost versus risk frontier under GBM (1,000 shared episodes). WW bands and deep hedgers lie on or near the frontier; SAC is dominated.](../figures/frontier_std.png){width=78%}

**Robustness with multiplicity control.** We ran a $6 \times 6$ grid of volatility (10–40%) and cost rate (0–1%), with 500 paired episodes per cell. Each policy was tested against BS delta on three metrics, giving 540 tests, all Holm-adjusted together. The CVaR deep hedger and the WW band ($\gamma = 100$) are never significantly worse than BS delta on CVaR anywhere on the grid. They are significantly better in 10 cells each, all at cost rates of at least 0.2%, and they cut cost in all 30 cells with non-zero costs. Risk-averse SAC is significantly worse on P&L std in 32 of the 36 cells.

![Holm-adjusted verdicts versus BS delta for 95% CVaR (blue: significantly better; orange: significantly worse; gray: not significant). Cell values are CVaR differences.](../figures/robustness_holm_cvar.png){width=100%}

# 4. Stochastic volatility and jumps

GBM is the setting where analytical hedges are close to optimal. Under Heston ($\kappa = 2$, $\theta = v_0 = 0.04$, $\xi = 0.5$, $\rho = -0.7$) and Merton jumps ($\lambda_J = 1$, $\mu_J = -5\%$, $\sigma_J = 10\%$), the option is marked under its own model: Heston by Lewis Fourier inversion, Merton by its Poisson-weighted series. A 60-day ATM call is available as a second instrument at a cost of 1% of its premium.

| Policy | Heston std | Heston CVaR | Heston cost | Merton std | Merton CVaR | Merton cost |
|---|--:|--:|--:|--:|--:|--:|
| BS delta | 0.692 | −1.951 | 0.291 | 1.632 | −6.343 | 0.281 |
| Model delta | 0.768 | −2.096 | 0.294 | 1.629 | −6.354 | 0.277 |
| Deep hedge, stock only | 0.684 | −1.902 | 0.250 | 1.571 | −5.983 | 0.246 |
| Delta-gamma | 1.225 | −2.976 | 0.669 | 0.948 | −2.711 | 0.570 |
| Delta-vega | 0.388 | −1.262 | 0.309 | 1.275 | −4.654 | 0.304 |
| **Deep hedge, stock + option (CVaR)** | 0.408 | **−0.789** | **0.170** | 0.424 | **−0.860** | 0.226 |

Table: 1,000 shared episodes per policy. Std and CVaR are of terminal P&L; cost is the mean total transaction cost.

Two findings stand out. First, no stock-only policy, learned or analytical, can remove volatility or jump risk: they all sit at the same risk level. Second, given the same two instruments, the learned policy uses them better than any Greek rule. Under Heston it matches delta-vega's spread while cutting the CVaR loss by a further 38% and cost by 45%; paired $\Delta\text{CVaR} = +0.47$, CI [0.37, 0.58]. This is consistent with the gains Cao et al. (2023) report for learned gamma and vega hedging. Under jumps, local Greeks cannot anticipate the discontinuity. The deep hedger cuts the CVaR loss from 4.65 (delta-vega) to 0.86, with $\Delta = +3.79$, CI [2.61, 4.94].

# 5. Real data: S&P 500 and VIX, 2009–2018 out of sample

We replay 30-trading-day windows of the S&P 500, rescaled to start at 100, and mark both options with Black-Scholes at VIX/100. That gives a flat implied-volatility surface that moves with the market, so the P&L includes real vega shocks. Deep hedgers train on the 2,464 windows ending by 31 December 2008, which include the 2008 crisis, or on simulated GBM paths. Every policy is tested on 498 windows from 2009 to 2018, one every 5 days, with a 2% rate. Test windows overlap, so the paired intervals use a circular block bootstrap.

| Policy (test 2009–2018) | Std | CVaR 95% | Cost |
|---|--:|--:|--:|
| BS delta (VIX) | 0.593 | −1.267 | 0.270 |
| WW band, $\gamma = 10$ | 0.662 | −1.425 | 0.201 |
| Delta-vega | 0.383 | −0.749 | 0.282 |
| Deep hedge, stock + option, trained on simulation | 0.618 | −1.413 | 0.160 |
| **Deep hedge, stock + option, trained on 1999–2008** | **0.354** | −0.472 | **0.159** |
| Deep hedge, stock + option, 1999–2008 + realized vol | 0.373 | **−0.424** | 0.159 |

Table: Out-of-sample results on real data.

![Out-of-sample cost-risk frontier on S&P 500 / VIX, 2009–2018.](../figures/real_data_frontier_cvar.png){width=72%}

Trained only on history up to 2008, the stock + option deep hedger beats delta-vega on 2009–2018 on both tail risk and cost:

- $\Delta\text{CVaR} = +0.28$, CI [0.11, 0.44], Holm-adjusted $p = 0.03$ over all 72 paired tests.
- $\Delta\text{cost} = -0.12$, a 44% saving.

The same network trained on GBM paths does not transfer: it is no better than BS delta. *What* the network is trained on matters more than the network itself, in line with the empirical deep-hedging findings of Mikkilä and Kanniainen (2023). Zernikov (2026) likewise reports that learned hedges can be fragile across market regimes.

Adding trailing 20-day realized volatility as a feature gives the lowest CVaR loss (0.42), but its edge over delta-vega is **not significant after the Holm correction** (adjusted $p = 0.08$). The same holds for the stock-only realized-vol gain over BS delta ($p = 0.45$). We report these as suggestive only.

# 6. Limitations

- **Real-data marks are synthetic.** Options are marked at VIX on a flat surface, not at traded quotes, so skew and term-structure effects are missing. The underlying is the S&P 500 index (1999–2018, without dividends) rather than SPY, and the rate is a flat 2%.
- **One training seed per learned policy.** Episode-level intervals do not capture variation across training runs, which is usually the larger source of variance in RL.
- **Known parameters.** In the Heston and Merton experiments the pricer knows the true parameters (no calibration error), and volatility and jump risk are unpriced.
- **Simple frictions.** Costs are proportional; there is no market impact or bid-ask dynamics for the hedge option beyond a flat 1%.
- **Realized volatility.** The realized-vol feature's benefit on real data is not statistically established.
- **SAC.** SAC was given 300k steps and a per-step reward. A terminal-reward formulation or a larger budget might narrow the gap, though it is unlikely to close it under GBM, where WW is near optimal.

# 7. Reproducibility

The repository ships trained checkpoints as a release with a committed SHA-256 manifest. `make reproduce` fetches and verifies them, re-runs every experiment in this paper (about one hour on four CPU cores) and checks each table against committed reference values; on the same machine the results are bit-identical. The test suite (301 tests, 89% coverage) includes the self-financing identity, the pathwise-P&L equivalence between the deep hedger and the environment, pricer limits against Black-Scholes and Monte Carlo, and Holm's family-wise error control.

# References

- Arzel, J. and Lehdili, N. (2026). Bridging stochastic control and deep hedging: structural priors for no-transaction band networks. arXiv:2603.29994.
- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3).
- Bracha, Z., Sakowski, P. and Michańków, J. (2025). Application of deep reinforcement learning to at-the-money S&P 500 options hedging. arXiv:2510.09247.
- Buehler, H., Gonon, L., Teichmann, J. and Wood, B. (2019). Deep hedging. *Quantitative Finance*, 19(8).
- Cao, J., Chen, J., Hull, J. and Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. *Journal of Financial Data Science*, 3(1).
- Cao, J., Chen, J., Farghadani, S., Hull, J., Poulos, Z., Wang, Z. and Yuan, J. (2023). Gamma and vega hedging using deep distributional reinforcement learning. *Frontiers in Artificial Intelligence*, 6.
- Haarnoja, T., Zhou, A., Abbeel, P. and Levine, S. (2018). Soft actor-critic. *ICML*.
- Heston, S. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies*, 6(2).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
- Horvath, B., Teichmann, J. and Žurič, Ž. (2021). Deep hedging under rough volatility. *Risks*, 9(7).
- Imaki, S., Imajo, K., Ito, K., Minami, K. and Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.
- Lewis, A. (2001). A simple option formula for general jump-diffusion and other exponential Lévy processes. Working paper.
- Merton, R. (1976). Option pricing when underlying stock returns are discontinuous. *Journal of Financial Economics*, 3.
- Mikkilä, O. and Kanniainen, J. (2023). Empirical deep hedging. *Quantitative Finance*, 23(1).
- Pickard, R. and Lawryshyn, Y. (2023). Deep reinforcement learning for dynamic stock option hedging: a review. *Mathematics*, 11(24).
- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2.
- Whalley, A. E. and Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. *Mathematical Finance*, 7(3).
- Zernikov, K. (2026). What does deep hedging actually learn? Delta corrections, regime fragility, and symbolic distillation. arXiv:2605.21696.
