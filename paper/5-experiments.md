# 5 Experiments

<!--
Rewritten 2026-12-21 for the ICML page limit and protocol revision v5 (hashes bc9a9ab66425f946 for the real sections and
a2cf6713111648c9 with the ablation section). v5 replaces the size of a simulated borrower action; its cause was found on the test
windows, which Section 5.1, Section 6.1 and Appendices E.1 and F.8 say. The RSSM and transformer rows never read the simulator and are
copied from the v4 run of the same seed. Sources: Table 1 from real_e3_seeds/seeds.json and exposure.json and real_e3_seq_tails;
Table 2 from rq1_rule_learner; Table 3 from real_e2 and real_e2_seeds; Table 4 from real_ablations. The v4 runs are in
experiments/results/archive_2026-12-20_v4_single_action/. Every real-data number sits inside [TBD: ...] until an author has checked it.
Nothing here comes from the synthetic results. Detail moved out of this section: F.1 to F.12.
-->

We take the questions in order: cascade tails (Section 5.2), rule changes (Section 5.3) and held-out crises (Section 5.4). Section 5.5 then removes one layer at a time.

## 5.1 Setup

**Figure 3.** The estimated branching ratio $\hat\lambda$ on real positions. Lines join monthly snapshots. Marks are the states just before the ten largest cascades of each protocol, with area growing in the debt repaid. In the shaded region, $\hat\lambda \geq 1$, a small price move can set off a large cascade. Dashed lines are the crises held out in Section 5.4.

**Data and splits.** We use every Aave v2 and Compound v2 log from 2019-05-07 to 2024-12-31, with exchange prices and depth, DEX pools and gas prices (Appendix D). Every learned layer and baseline trains on data before 2022, with the five crisis windows (30 days either side) removed, and is selected on late 2021. Test states are the crisis-month and pre-cascade snapshots from 2022 on: [CHECKED: candidate 13 on Aave v2 and 14 on Compound v2, real_e3/e3.md; author check]. Splits, metrics and thresholds were frozen and hashed before the test runs. Two simulator inputs, early gas prices and the size of a borrower action, were corrected afterwards; the second error was diagnosed on the test windows. Appendices E.1, F.5 and F.8 give both corrections and the results before them, and Appendix F.11 a fix that touches only the behavioral split.

**Baselines.** Six baselines share the data, splits and tuning budget (Appendix E.3): two sequence world models, a recurrent one in the style of DreamerV3 (RSSM) and a transformer; a hand-coded agent-based simulator (ABM) on our exact protocol layer; a marked Hawkes process and GARCH-t; and our model with the book collapsed to one aggregate borrower.

**Metrics.** Rollouts run 30 days from each test state. We score liquidated volume and count with scaled CRPS, and cascade tails with CVaR, the Hill index and the upper-tail Kolmogorov-Smirnov distance (KS). Tables give the mean over five seeds with the half-width of a 95% Student-t interval. Three constants the data do not identify take stated values (Appendix D); the impact constant is an upper bound.

## 5.2 RQ3: tail dynamics

**Large cascades start near criticality.** Theorem 1 says predictions can be trusted while $\lambda < 1$, so we first measure where real markets sit. Figure 3 shows $\hat\lambda$ on the exact multi-asset map of each snapshot. [CHECKED: candidate, real_maps/real_maps.md: The median is 0.46 over 221 snapshots, and 12% are at or above 1; author check.] The states before the largest cascades are different: [CHECKED: candidate their median is 0.87 against 0.45 for ordinary months of the same period, and 35% against 10% are at or above 1 (one-sided permutation test, $p < 0.001$), real_maps/lambda_precascade.md; author check]. The test is exploratory and treats snapshots as exchangeable. $\hat\lambda$ uses the book just before the cascade and the median exchange depth of the 30 days ending that day.

**Table 1.** [CHECKED: author check. Candidate values from `real_e3_seeds/seeds.json`, `real_e3_seeds/exposure.json` and `real_e3_seq_tails/seq_tails.md`.] Held-out 30-day rollouts, mean over five seeds with the half-width of a 95% interval. Our row uses the input setting that validation picks in each seed (Appendix F.12). CRPS and KS: lower is better, best mean in bold. Hill (lower is heavier) and CVaR (in millions of dollars) should match the realized row. Superscripts count seeds when fewer than five are defined; n/a marks a statistic that too few cascades or seeds define.

| Model | Aave v2: CRPS | Hill | KS | CVaR | Compound v2: CRPS | Hill | KS | CVaR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *Realized* | | 0.77 |  | 48 |  | 0.49 |  | 35 |
| World model (ours) | 3.68 ± 0.18 | 0.87 ± 0.21 | **0.36** ± 0.14 | 22 ± 10 | **4.97** ± 0.26 | 1.04 ± 0.04 | **0.31** ± 0.11 | 82 ± 28 |
| Hand-coded ABM | **3.42** ± 0.24 | 1.06 ± 0.24 | 0.40 ± 0.08 | 54 ± 14 | 5.73 ± 0.34 | 0.80 ± 0.09 | 0.59 ± 0.07 | 13 ± 8 |
| Aggregate borrower | 4.45 ± 0.04 | n/a | n/a | n/a | 6.55 ± 0.05 | n/a | n/a | n/a |
| RSSM | 3.87 ± 0.31 | 4.92 ± 5.97 | 0.81 ± 2.44$^{2}$ | 116 ± 49 | 6.08 ± 0.26 | 1.38 ± 1.79 | 0.33 ± 0.08$^{4}$ | 50 ± 75 |
| Transformer | 4.25 ± 0.98 | 13.03 ± 17.29 | n/a | 142 ± 31 | 6.28 ± 0.62 | 1.67 ± 3.10 | 0.40 ± 0.22$^{4}$ | 36 ± 60 |
| Hawkes | 4.44 ± 0.06 | n/a | n/a | 16 ± 43 | 6.57 ± 0.01 | n/a | 1.00 ± 0.00$^{3}$ | 0 ± 1 |
| GARCH-t | 4.35 ± 0.09 | 1.50 ± 0.48 | 0.63 ± 0.19 | 11 ± 7 | 6.46 ± 0.06 | 1.36 ± 0.25 | 0.61 ± 0.05 | 4 ± 2 |

**The theory's predictions hold on real books.** The simulator carries a two-asset state, so its map differs from the true one by a measured $\hat\eta$. That gives a direct test on held-out books.

- **Corollary 1.** The cascade error stays within $L_\varphi\hat\eta/(1-\bar\lambda)$ in [CHECKED: candidate all 87 subcritical cases, real_e3/e3.md; author check].
- **Proposition 5.** Breach shocks stay within $L_\varphi\hat\eta$ in [CHECKED: candidate all 53 wall cases, real_e3/e3.md; author check], where $\hat\lambda$ is no longer below 1.
- **Theorem 1.** Cascade error rises with $\hat\eta/(1-\hat\lambda)$, with rank correlation [CHECKED: candidate 0.55 on Compound v2 and a weaker 0.25 on Aave v2 ($p = 0.11$), real_e3/e3.md; author check].

The bounds are worst case, and typical errors sit far below them (Appendix F.10).

**Per-position state is what produces cascades.** The two models that carry the liquidation map, ours and the ABM, have the lowest CRPS on both protocols. With the same rules and policies but one aggregate borrower, cascades all but disappear: [CHECKED: candidate 0 per seed on Aave v2 and 6 on Compound v2, against 424 and 508 with the full book, real_e3_seeds/seeds.md; author check]. This is Proposition 4's prediction, that a state of aggregates cannot see the local mass that drives a cascade.

**Learned agents compete with hand-coded ones.** Our agents have no hand-set behavior. On Compound v2 they beat the ABM by CRPS with separated intervals, [CHECKED: candidate 4.97 [4.71, 5.23] against 5.73 [5.39, 6.08], real_e3_seeds/seeds.md; author check]. On Aave v2 the ABM is ahead in every seed, by 8% on average, with overlapping intervals, [CHECKED: candidate 3.68 [3.50, 3.85] against 3.42 [3.18, 3.67], real_e3_seeds/seeds.md; author check]. Both sequence models trail both simulators on each protocol.

**Where the tails still miss.** By KS our tail shape is the closest to the realized one on both protocols, with overlapping intervals. The size of the losses is off by about a factor of two, in opposite directions: [CHECKED: candidate CVaR is $22M against $48M realized on Aave v2, where the ABM's $54M is close, and $82M against $35M on Compound v2, where the ABM's $13M is too small, real_e3_seeds/exposure.md; author check]. The Compound v2 excess has a visible cause. We replay each test window with every borrower frozen and follow the addresses it liquidates for $1M or more. [CHECKED: candidate On Compound v2, 60% of the debt this replay liquidates belongs to borrowers who in reality cut their debt or added collateral in time, and 41% on Aave v2, real_e3_seeds/defence.md; author check.] Training excludes every crisis by design, so the agents never see this defense (Appendix F.8). The Aave v2 shortfall remains open.

## 5.3 RQ1: what rule changes do

**The rules alone.** The composition effect is computed exactly: at each clean event we apply the new parameters to the book at the execution block and hold every position fixed. [CHECKED: candidate, composition.md: The rules alone make $0.38M of Aave v2 debt and $14.6M of Compound v2 debt liquidatable, and most of it by value is liquidated within 7 days; author check.] No learned component enters.

**Frozen pooled tests find the rules' effect and no other.** We fixed 30 Compound v2 events, four outcomes, pooled directional tests and Holm's correction before the panel existed (Appendix E). Liquidations move as the rules predict [CHECKED: candidate ($p = 0.0002$), g1_positions/g1_compound_confirmatory/g1_compound.md; author check]. Collateral ratios, borrow growth and utilization show no significant shift [CHECKED: candidate ($p = 0.023$ against Holm's threshold of 0.0167, 0.079 and 0.64), g1_positions/g1_compound_confirmatory/g1_compound.md; author check]. The protocol's other primary rule, applied event by event, did not pass: [CHECKED: candidate 3 of 26 tested events reach the 0.10 level and none survives correction, g1_positions/g1_compound_confirmatory/g1_compound.md; author check] (Appendix F.9). The pooled test can see an average shift of about half a placebo standard deviation. Within that limit, what positions show after a rule change is the part the rules produce by themselves, which is what policy invariance predicts.

**Learned rules miss all of it.** Two learners get the most favorable training signal there is: every position in every earlier snapshot, labeled by its exact eligibility. One learns a single eligibility boundary. The other is a gradient-boosted classifier that reads each balance and each parameter, so it could respond to a change. Table 2 asks which borrowers each one moves from healthy to liquidatable at a rule change. The classifier has [CHECKED: candidate 97.6% accuracy, rq1_rule_learner/rule_learner.md; author check] under the old parameters and finds none of the borrowers the new ones affect. High accuracy in distribution says nothing here about the response to an intervention.

**Table 2.** [CHECKED: author check. Candidate values from `rq1_rule_learner/rule_learner.md`.] Who becomes liquidatable at 55 real rule changes? The exact rules define the target, so their row is correct by construction. Learners train on all earlier exact labels.

| | Borrowers moved | Correct | Missed debt |
| --- | --- | --- | --- |
| Exact rules (ours) | 504 | 504 | $0 |
| Boosted classifier | 148 | 0 | $14.98M |
| Learned boundary | 0 | 0 | $14.98M |

**The behavioral split reports its own limits.** For each event we also refit the agents on earlier data, simulate the window under the new rules, and compare the residual with 19 placebo windows. The overlap diagnostic of Section 4.2 decides which events can be judged at all. [CHECKED: candidate As frozen it admits four of 55, all on Aave v2, because a borrower who closes a position during a rollout counts as off support, real_e1/e1.md; author check]. On active positions only, a check we added afterwards, it admits [CHECKED: candidate twelve on Aave v2 and eight on Compound v2, real_e1/e1.json; author check]. At the 0.10 level, [CHECKED: candidate five of the twelve and none of the eight show a behavior change, real_e1/e1.json; author check], and none survives correction across events. The Aave v2 count is above chance, but events share placebo windows and model error can produce it too, so we read it as a lead and not a finding (Appendix F.11).

## 5.4 RQ2: regime shift

We hold out each crisis and compare three versions of the exogenous interface that share everything else: no inputs, all six, and the sparse gate. The gate keeps log gas, the stablecoin peg and 7-day volatility for the price process, and nothing for the borrower.

**Table 3.** [CHECKED: author check. Candidate values from `real_e2/e2.md` (likelihoods) and `real_e2_seeds/seeds.md` (rollouts).] Held-out crises. Price process: negative log-likelihood per day. Rollouts: scaled CRPS of liquidations, mean over five seeds (intervals in Appendix F.1). Lower is better, best in bold.

| Crisis | Price NLL: none | all | sparse | Aave v2 CRPS: none | all | sparse | Compound v2 CRPS: none | all | sparse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Terra | −1.47 | −1.50 | **−1.51** | 0.39 | **0.27** | 0.34 | 1.15 | 2.30 | **0.77** |
| FTX | −1.17 | −1.34 | **−1.38** | 0.10 | 0.11 | **0.10** | 0.15 | **0.14** | 0.26 |
| USDC depeg | −1.61 | **−1.66** | −1.57 | 0.15 | 0.16 | **0.15** | 0.12 | 0.08 | **0.08** |
| Curve exploit | −1.81 | **−2.06** | −2.01 | **0.28** | 0.35 | 0.32 | 0.13 | 0.12 | **0.10** |

For the price process the sparse gate beats no inputs on [CHECKED: candidate three of four crises, and all six inputs on two, real_e2/e2.md; author check], with half the inputs. The borrower policy gains nothing from the gate, and its held-out likelihood is slightly worse (Appendix F.1). In rollouts it has the lowest mean error on [CHECKED: candidate five of the eight protocol and crisis pairs, two on Aave v2 and three on Compound v2, real_e2_seeds/seeds.md; author check], with most intervals overlapping (Appendix F.1).

## 5.5 Ablations

Each row of Table 4 swaps one component and keeps the rest, with no tuning. The learned rules keep the true form of every rule and fit only constants and the rate curve, so the row is a best case for learning them.

**Table 4.** [CHECKED: author check. Candidate values from `real_ablations/ablations.md` and `real_e3_seeds/exposure.md`.] Scaled CRPS of the full model, then each row's paired difference from it (positive is worse), with 95% half-widths over five seeds. Rate is cascades per window over the realized number (1 is exact).

| Variant | Aave v2: CRPS | Rate | Compound v2: CRPS | Rate |
| --- | --- | --- | --- | --- |
| Full model | 3.71 ± 0.31 | 1.39 | 4.90 ± 0.36 | 1.20 |
| Learned rules | +1.33 ± 0.32 | 0.64 | −0.33 ± 0.27 | 0.70 |
| Aggregate borrower | +0.74 ± 0.32 | 0.00 | +1.62 ± 0.36 | 0.02 |
| No borrower history | +0.03 ± 0.43 | 1.42 | +0.00 ± 0.43 | 1.32 |
| No external inputs | +0.02 ± 0.34 | 1.43 | +0.22 ± 0.53 | 1.17 |
| All external inputs | −0.02 ± 0.50 | 1.26 | −0.02 ± 0.48 | 1.14 |
| One pooled policy | +0.11 ± 0.31 | 1.36 | −0.07 ± 0.48 | 1.24 |
| Rule liquidator | −0.32 ± 0.27 | 1.45 | −0.42 ± 0.70 | 1.50 |

**The position book and the exact rules matter most.** One aggregate borrower removes almost every cascade and worsens CRPS on both protocols. Learned rules worsen CRPS on Aave v2 by [CHECKED: candidate 1.33 [1.01, 1.65], real_ablations/ablations.md; author check]. On Compound v2 they lower it by [CHECKED: candidate 0.33 [0.06, 0.60], real_ablations/ablations.md; author check], but with too few cascades and a Hill index [CHECKED: candidate 0.54, real_ablations/ablations_compound_v2.json; author check] further from the realized one. The hand-coded liquidator scores better than the learned one, by [CHECKED: candidate 0.32 [0.05, 0.59], real_ablations/ablations.md; author check] on Aave v2 and within noise on Compound v2, so a simple profit rule is enough for liquidators here. History, types and the gate move CRPS by no more than seed noise (Appendix F.12).
