# 5 Experiments

<!--
Rewritten 2026-12-21 for the ICML page limit and protocol revision v6 (hashes b9db82fef96e4efa for the real sections and
fb51522d6902ccc3 with the ablation section). v5 replaced the size of a simulated borrower action, from a diagnosis on the test
windows; v6 corrects pool utilization and four smaller things, from a diagnosis on 2021 data. Sections 5.1 and 6.1 and Appendices
E.1 and F.8 say so. The RSSM and transformer rows never read the simulator and are
copied from the v4 run of the same seed. Sources: Table 1 from real_e3_seeds/seeds.json and exposure.json and real_e3_seq_tails;
Table F.8 from rq1_rule_learner and rq1_rule_learner_sets; Table 2 from real_e2 and real_e2_seeds; Table 3 from real_ablations. The v5 runs are in
experiments/results/archive_2026-12-21_v5_utilization/. Every real-data number sits inside [TBD: ...] until an author has checked it.
Nothing here comes from the synthetic results. Detail moved out of this section: F.1 to F.12.
-->

We ask whether the simulator is right when markets fall (Section 5.2), when the rules change (Section 5.3) and when a crisis looks unlike the past (Section 5.4).

## 5.1 Setup

**Figure 3.** The estimated branching ratio $\hat\lambda$ on real positions. Lines join monthly snapshots. Marks are the states just before the ten largest cascades of each protocol, with area growing in the debt repaid. In the shaded region, $\hat\lambda \geq 1$, a small price move can set off a large cascade. Dashed lines are the crises held out in Section 5.4.

**Data and splits.** We use every Aave v2 and Compound v2 log from 2019-05-07 to 2024-12-31, with exchange prices and depth, DEX pools and gas prices (Appendix D). Every learned layer and baseline trains on data before 2022, with the five crisis windows (30 days either side) removed, and is selected on late 2021. Test states are the crisis-month and pre-cascade snapshots from 2022 on: [CHECKED: candidate 13 on Aave v2 and 14 on Compound v2, real_e3/e3.md; author check]. Splits, metrics and thresholds were frozen and hashed before the test runs. The simulator was corrected three times afterwards: early gas prices, the size of a borrower action (diagnosed on the test windows), and the pool utilization borrowers see, with four smaller changes (diagnosed on 2021 data). Appendices E.1, F.5, F.8 and F.11 give every fix and the results before it.

**Baselines.** Six baselines share the data, splits and tuning budget (Appendix E.3): two sequence world models, a recurrent one in the style of DreamerV3 (RSSM) and a transformer; a hand-coded agent-based simulator (ABM) on our exact protocol layer; a marked Hawkes process and GARCH-t; and our model with one aggregate borrower.

**Metrics.** Rollouts run 30 days from each test state. The continuous ranked probability score (CRPS) compares a whole forecast distribution with the outcome; we apply it to liquidated volume and count, scaled by their training means. Three statistics describe the tail of cascade sizes: CVaR is the average size of the largest ones, the Hill index measures how heavy the tail is, and the upper-tail Kolmogorov-Smirnov distance (KS) compares its shape with the real one. Tables give the mean over five seeds with the half-width of a 95% Student-t interval. Three constants the data do not identify take stated values (Appendix D); the impact constant is an upper bound.

## 5.2 RQ3: tail dynamics

**Large cascades start near criticality.** The branching ratio $\lambda$ says how much further selling each forced sale sets off; below one, a cascade dies out. Figure 3 shows $\hat\lambda$ on the exact multi-asset map of each snapshot. [CHECKED: candidate, real_maps/real_maps.md: The median is 0.46 over 221 snapshots, and 12% are at or above 1; author check.] The states before the largest cascades are different: [CHECKED: candidate their median is 0.87 against 0.45 for ordinary months of the same period, and 35% against 10% are at or above 1 (one-sided permutation test, $p < 0.001$), real_maps/lambda_precascade.md; author check]. The test is exploratory and treats snapshots as exchangeable (Appendix F.10).

**Table 1.** [CHECKED: author check. Candidate values from `real_e3_seeds/seeds.json`, `real_e3_seeds/exposure.json` and `real_e3_seq_tails/seq_tails.md`.] Held-out 30-day rollouts, mean over five seeds with the half-width of a 95% interval. Our row uses the input setting that validation picks in each seed; the proposed setting, scored alone, gives the same CRPS ranking (Appendix F.12). Intervals of the simulators cover rollout noise, not uncertainty in their fits, which Table F.13 measures; those of the RSSM and the transformer include refitting. CRPS and KS: lower is better, best mean in bold. Hill (lower is heavier) and CVaR (in millions of dollars) should match the realized row. Superscripts count seeds when fewer than five are defined; n/a marks a statistic that too few cascades or seeds define.

| Model | Aave v2: CRPS | Hill | KS | CVaR | Compound v2: CRPS | Hill | KS | CVaR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *Realized* | | 0.77 |  | 48 |  | 0.49 |  | 35 |
| World model (ours) | 3.65 ± 0.14 | 0.85 ± 0.18 | **0.27** ± 0.10 | 35 ± 9 | **4.96** ± 0.32 | 1.09 ± 0.26 | **0.32** ± 0.09 | 57 ± 18 |
| Hand-coded ABM | **3.42** ± 0.24 | 1.06 ± 0.26 | 0.40 ± 0.10 | 54 ± 14 | 5.73 ± 0.34 | 0.81 ± 0.10 | 0.58 ± 0.11 | 13 ± 8 |
| Aggregate borrower | 4.46 ± 0.00 | n/a | n/a | n/a | 6.58 ± 0.00 | n/a | n/a | n/a |
| RSSM | 3.87 ± 0.31 | 4.92 ± 5.97 | 0.81 ± 2.44$^{2}$ | 116 ± 49 | 6.08 ± 0.26 | 1.38 ± 1.79 | 0.33 ± 0.08$^{4}$ | 50 ± 75 |
| Transformer | 4.25 ± 0.98 | 13.03 ± 17.29 | n/a | 142 ± 31 | 6.28 ± 0.62 | 1.67 ± 3.10 | 0.40 ± 0.22$^{4}$ | 36 ± 60 |
| Hawkes | 4.44 ± 0.06 | n/a | n/a | 16 ± 43 | 6.57 ± 0.01 | n/a | 1.00 ± 0.00$^{3}$ | 0 ± 1 |
| GARCH-t | 4.35 ± 0.09 | 1.50 ± 0.48 | 0.63 ± 0.19 | 11 ± 7 | 6.46 ± 0.06 | 1.36 ± 0.25 | 0.61 ± 0.05 | 4 ± 2 |

**Checking the theory on real books.** The simulator carries a two-asset state, so its map differs from the true one by a measured $\hat\eta$. The proved bounds hold in every case (Appendix F.10); the informative question is whether error grows with $\hat\eta/(1-\hat\lambda)$. On Compound v2 it does, with rank correlation [CHECKED: candidate 0.55, real_e3/e3.md; author check]; on Aave v2 the correlation is weaker and not significant, [CHECKED: candidate 0.25 ($p = 0.11$), real_e3/e3.md; author check].

**The theory on a learned model's forecasts.** We predict each month's book from the last one under realized prices, from 2022 on, with two tests fixed before any result from those months was seen (Appendix F.10). Both pass: [CHECKED: candidate cascade error rises with Theorem 1's $L_\varphi\hat\eta/(1-\hat\lambda)$, with mean rank correlation 0.46, and with $\hat\lambda$ alone, 0.51 ($p = 0.0009$ each, the smallest value the test can give), real_m1_forecast/m1_forecast.md; author check]. The relation holds in ranks: [CHECKED: candidate map error alone gives 0.41, and on Compound v2 the mean error does not rise with $\hat\lambda$, real_m1_forecast/m1_forecast.md; author check]. The first run also exposed a fault: the learned borrowers missed more of the liquidation map than borrowers who never act. We traced much of it on 2021 data to simulator errors, fixed them and reran everything (Appendix F.8). [CHECKED: candidate They now miss 30% of the map on Aave v2 and 38% on Compound v2, still no better than 25% and 36% for borrowers who never act. By the CRPS of the whole forced-selling curve, a measure added before the rerun, they have 45% less error than those borrowers on Compound v2 and 33% less, within noise, on Aave v2, real_m1_forecast/m1_forecast.md; author check].

**Per-position state is what produces cascades.** The two models that carry the liquidation map, ours and the ABM, have the lowest CRPS on both protocols. With the same rules and policies but one aggregate borrower, cascades all but disappear: [CHECKED: candidate 1 per seed on Aave v2 and 3 on Compound v2, against 395 and 475 with the full book, real_e3_seeds/seeds.md; author check]. Proposition 4 predicts this.

**Liquidation forecasts against a hand-coded simulator.** The ABM runs on our exact rules and tracks every position, with hand-set agents. Our full model [CHECKED: candidate has 13% less error on Compound v2, in every seed, and 7% more on Aave v2, in four of five seeds, real_e3_seeds/seeds.md and same_liquidator.md; author check]. The Compound v2 lead comes from [TBD: candidate the six states just before a large cascade, where ours is ahead in all. In the eight ordinary crisis-month states little is liquidated and the ABM is closer, real_e3_windows/windows.md; author check]. These states cluster in a few crises, but the ranking does not hinge on one fit: [TBD: candidate with the agents refitted on 20 resamples of the training addresses, ours beats the ABM in all 20 on Compound v2 and trails it in all 20 on Aave v2, real_e3_refits/refits.md; author check] (Appendix F.12). [CHECKED: candidate With the ABM's liquidator in both, the two are level on Aave v2, a paired difference of −0.01 [−0.39, 0.37], and ours has 25% less error on Compound v2, −1.42 [−1.69, −1.15], real_e3_seeds/same_liquidator.md; author check]. We chose this comparison after seeing both runs (Appendix F.12).

**Where the tails still miss.** By KS our tail shape is the closest to the realized one on both protocols, with overlapping intervals. The size of the largest losses is off in opposite directions: [CHECKED: candidate CVaR is $35M against $48M realized on Aave v2, where the ABM's $54M is closer, and $57M against $35M on Compound v2, where the ABM's $13M is too small, real_e3_seeds/exposure.md; author check]. The Compound v2 excess has a visible cause. When we replay the test windows with every borrower frozen, [CHECKED: candidate 59% of the Compound v2 debt that large positions lose, real_e3_seeds/defence.md; author check] belongs to borrowers who in reality cut debt or added collateral in time. Training excludes every crisis, so the agents never see this defense (Appendix F.8). The Aave v2 shortfall remains open.

## 5.3 RQ1: what rule changes do

Raising a safety requirement can make a loan unsafe overnight. We compute this composition effect exactly, by applying the new parameters to the book at the execution block. [CHECKED: candidate, composition.md: The rules alone make $0.38M of Aave v2 debt and $14.6M of Compound v2 debt liquidatable, and most of it by value is liquidated within 7 days; author check.]

**Liquidations move as the rules predict.** We fixed 30 Compound v2 events, four outcomes, pooled directional tests and Holm's correction before the panel existed (Appendix E). Liquidations move as the rules predict [CHECKED: candidate ($p = 0.0002$), g1_positions/g1_compound_confirmatory/g1_compound.md; author check]. Collateral ratios, borrow growth and utilization show no significant shift [CHECKED: candidate ($p = 0.023$ against Holm's threshold of 0.0167, 0.079 and 0.64), g1_positions/g1_compound_confirmatory/g1_compound.md; author check]. The protocol's other primary rule, applied event by event, did not pass: [CHECKED: candidate 3 of 26 tested events reach the 0.10 level and none survives correction, g1_positions/g1_compound_confirmatory/g1_compound.md; author check] (Appendix F.9). The pooled test can see an average shift of about half a placebo standard deviation, and within that limit the result is consistent with policy invariance but does not establish it: [CHECKED: candidate a secondary two-sided test finds some movement in borrow growth ($p = 0.015$, uncorrected), g1_positions/g1_compound_confirmatory/g1_compound.md; author check].

**Learned rules can miss all of it.** Three learners get the most favorable training signal there is, every position in every earlier snapshot labeled by its exact eligibility. Over 54 rule changes the new parameters make [CHECKED: candidate 504 borrowers with $14.98M of debt, rq1_rule_learner/rule_learner.md; author check] liquidatable. A single learned boundary flags nobody. A gradient-boosted classifier that reads each balance and parameter has [CHECKED: candidate 97.6% accuracy, rq1_rule_learner/rule_learner.md; author check] under the old parameters, yet it finds none of the 504 and flags [CHECKED: candidate 148 others, rq1_rule_learner/rule_learner.md; author check]. A network with one set of weights for all assets, added after we saw those two fail, finds [TBD: candidate 409 of the 504 and flags 105 others, averaged over three seeds, rq1_rule_learner_sets/sets.md; author check]. It sees thresholds vary across assets in every snapshot (Table F.8). The exact rules find all 504, since they define the target.

**Did behavior change too?** For each event we refit the agents on earlier data, simulate the window under the new rules, and compare the residual with 19 placebo windows. The overlap diagnostic of Section 4.2, as frozen, admits only [CHECKED: candidate seven of 55 events, real_e1/e1.md; author check]. Counting active positions only, a rule added afterwards, it admits 27: [CHECKED: candidate four of 15 on Aave v2 and none of 12 on Compound v2 show a change at the 0.10 level, about what chance alone would give over both, real_e1/e1.json; author check]. None survives correction across events, so we find no clear sign that behavior changed and cannot rule it out (Appendix F.11).

## 5.4 RQ2: regime shift

**Table 2.** [CHECKED: author check. Candidate values from `real_e2/e2.md`.] Held-out crises: negative log-likelihood per day of the price process. Lower is better, best in bold. Table F.1 gives the rollouts.

| Crisis | No inputs | All six | Sparse gate |
| --- | --- | --- | --- |
| Terra | −1.47 | −1.50 | **−1.51** |
| FTX | −1.17 | −1.34 | **−1.38** |
| USDC depeg | −1.61 | **−1.66** | −1.57 |
| Curve exploit | −1.81 | **−2.06** | −2.01 |

**Table 3.** [CHECKED: author check. Candidate values from `real_ablations/ablations.md` and `real_e3_seeds/exposure.md`.] Scaled CRPS of the full model, then each row's paired difference from it (positive is worse), with 95% half-widths over five seeds. Rate is cascades per window over the realized number (1 is exact).

| Variant | Aave v2: CRPS | Rate | Compound v2: CRPS | Rate |
| --- | --- | --- | --- | --- |
| Full model | 3.70 ± 0.19 | 1.33 | 4.76 ± 0.38 | 1.14 |
| Learned rules | +1.59 ± 0.20 | 0.62 | −0.18 ± 0.24 | 0.62 |
| Aggregate borrower | +0.76 ± 0.19 | 0.00 | +1.82 ± 0.38 | 0.01 |
| No borrower history | +0.03 ± 0.21 | 1.35 | −0.04 ± 0.49 | 1.14 |
| No external inputs | +0.13 ± 0.25 | 1.38 | +0.38 ± 0.46 | 1.10 |
| All external inputs | −0.04 ± 0.26 | 1.24 | +0.29 ± 0.52 | 1.11 |
| One pooled policy | +0.02 ± 0.32 | 1.32 | +0.18 ± 0.39 | 1.13 |
| Rule liquidator | −0.29 ± 0.22 | 1.55 | −0.45 ± 0.42 | 1.47 |

We hold out each crisis and compare three versions of the exogenous interface: no inputs, all six, and the sparse gate, which keeps log gas, the stablecoin peg and 7-day volatility for the price process and nothing for the borrower.

For the price process the sparse gate beats no inputs on [CHECKED: candidate three of four crises, and all six inputs on two, real_e2/e2.md; author check], with half the inputs. The borrower policy gains nothing from the gate, and its held-out likelihood is slightly worse (Appendix F.1). In rollouts the sparse gate has the lowest mean error on [CHECKED: candidate six of the eight protocol and crisis pairs, three on each protocol, real_e2_seeds/seeds.md; author check], but nearly all intervals overlap (Table F.1).

## 5.5 Ablations

Each row of Table 3 swaps one component, with no tuning. The learned rules keep the true form of every rule and fit only its constants.

**The position book and the exact rules matter most.** One aggregate borrower worsens CRPS on both protocols, and learned rules worsen it on Aave v2. On Compound v2 the difference is within noise, but cascades are too few and the Hill index is [CHECKED: candidate 0.70, real_ablations/ablations_compound_v2.json; author check] further from the realized one. The hand-coded liquidator scores better than the learned one on both protocols, so a simple profit rule is enough for liquidators here. History, types and the gate move CRPS by no more than seed noise (Appendix F.12).
