# 5 Experiments

<!--
Draft 2026-12-13, updated 2026-12-20 and 2026-12-21 for the paid gas series. The Section 5 runs
use protocol revision v4 (2026-12-20, real sections hash 7caafc3bd2da4926, with the ablation
section d6311e40aeb3cecd), which replaces the congestion imputation of gas before London with the
median price paid per transaction. The rerun under it finished on 2026-12-20, and every number in
this section is refilled from it: Table 1 and the 5.2 prose from real_e3_seeds, real_e3 and
real_e3_seq_tails; Table 2 and the 5.3 prose from real_e1; Table 3 and the 5.4 prose from real_e2,
real_e2_seeds and real_e2_extra; Table 4 and the 5.5 prose from real_ablations. Nothing is
pending. The imputed-gas runs are archived in experiments/results/archive_2026-12-06_imputed_gas/
and compared in Appendix F.5. Every number sits inside [TBD: ...] and no author has checked it
against the named file. Tables carry candidate values under a caption marked [TBD: author check].
Nothing here comes from the synthetic results.
Budget: 3.25 pages. 5.1 setup 0.25, 5.2 RQ3 1.25, 5.3 RQ1 1, 5.4 RQ2 0.5, 5.5 ablations 0.5
(the setup comes out of the RQ3 share if the template runs long).
-->

The experiments follow the order of the questions. Section 5.2 tests the cascade theory and the tails it predicts (RQ3). Section 5.3 measures what the rules alone do at each governance change (RQ1). Section 5.4 holds out crises (RQ2), and Section 5.5 removes one layer at a time.

## 5.1 Setup

**Data.** Every Aave v2 and Compound v2 log from 2019-05-07 to 2024-12-31, read from a public copy of the Ethereum chain, with hourly exchange prices and one-minute depth for every collateral asset, a daily panel of DEX pools, and daily gas prices (the base fee per block from the London upgrade, the median price paid per transaction before it; Appendix D). The paid series replaced an imputation from block congestion on 2026-12-20; the imputed-gas runs are archived and compared with these in Appendix F.5. Positions are snapshotted at every clean governance event, monthly, and before each of the ten largest cascades per protocol.

**Splits.** Every learned layer and every baseline trains on data before 2022-01-01, with the five crisis windows (30 days either side) removed. Validation uses the last four monthly snapshots of 2021. Test states are the crisis-month snapshots and the pre-cascade snapshots from 2022 on: [TBD: candidate 13 on Aave v2 and 14 on Compound v2, real_e3/e3.md; author check]. Splits, metrics and thresholds were frozen in one configuration before the test runs, and every result file records its hash. One input changed after results had been seen: the gas series before London (revision v4, 2026-12-20) was set after the imputed-gas runs and a one-seed sensitivity under the paid series, with no threshold, split, window, grid or metric changed; Appendix E.1 records the change and Appendix F.5 reports the archived runs.

**Baselines.** Six baselines share the data, split and tuning budget (Section 3). Two are sequence world models: a recurrent one in the style of DreamerV3 and a transformer. A hand-coded agent-based simulator shares our exact protocol layer. Two are aggregate tail models, a marked Hawkes process and GARCH-t. The last replaces the agent layer with a single aggregate borrower.

**Metrics.** Rollouts run 30 days from each test state at a daily step. We score liquidated volume and count with CRPS scaled by the training mean per 7-day window, and cascade tails by the Hill index with a bootstrap interval, CVaR and the upper-tail Kolmogorov-Smirnov distance. Every model is tuned, selected and rolled out under five seeds; tables report the mean with a 95% Student-t interval.

**Fitted constants.** Three constants are not identified by the data and fall back to stated values (Appendix D). The permanent exchange impact uses the Kyle bound, which overstates impact and so makes $\hat\lambda$ conservative. The Compound v2 liquidator uses the Aave v2 costs, and the arbitrage dead zone is the pool fee. [TBD: authors decide whether each fallback stays; reruns follow.]

## 5.2 RQ3: tail dynamics

**Is the system near criticality?** Theorem 1 says cascade predictions are trustworthy only while $\lambda < 1$, so we estimate it first. We compute $\hat\lambda$ on the exact multi-asset liquidation map of each snapshot, with $\hat L_\varphi$ from exchange depth (Section 4.3). The shock moves every volatile asset with ETH. [TBD: candidate, real_maps/real_maps.md: median 0.46 over 221 snapshots with borrowers; 12% of them, and 7 of the 20 pre-cascade states, at or above 1; author check.] Every value is an upper bound, since the impact constant is. The system spends most of its time where Theorem 1 applies, and crosses into the wall regime before some of its largest cascades. [TBD: candidate, real_e3/e3.md: $\hat\lambda$ 1.35 and 1.38 before the Aave v2 cascades of 2022-06-10 and 2022-11-22, and 3.16 before the Compound v2 cascade of 2022-06-16; author check.]

**Do the theory's predictions hold on real books?** The simulator carries a two-asset state, so its map differs from the true one by a measured η. We check three predictions on the test states.

- **Corollary 1.** The cascade error stays within $L_\varphi\eta/(1-\bar\lambda)$ in [TBD: candidate all 87 subcritical cases, largest error over bound 0.054, real_e3/e3.md; author check].
- **Proposition 5.** Breach shocks stay within $L_\varphi\eta$ with no slope condition in [TBD: candidate all 53 wall cases, real_e3/e3.md; author check].
- **Theorem 1's slope.** Cascade error rises with $\hat\eta/(1-\hat\lambda)$, with rank correlation [TBD: candidate 0.25 on Aave v2 and 0.55 on Compound v2, real_e3/e3.md; author check].

**Figure 1.** [TBD: author check. Drawn by `experiments/plot_real_e3_m1.py` from `real_e3/e3.json`; file `real_e3/fig1_m1_bounds.pdf`.] (a) Cascade error against the Corollary 1 bound, one point per subcritical test state and shock. (b) Breach-shock error against $L_\varphi\eta$, one point per wall. Points under the diagonal satisfy the bound.

The bounds hold with room to spare: [TBD: candidate, the largest cascade error is 5.4% of its bound on Aave v2 and 0.9% on Compound v2, and the largest breach error 35% and 3.4% of $L_\varphi\eta$, real_e3/e3.md; author check]. Worst-case bounds are loose on typical books, as expected, so the figure tests their validity rather than their tightness. Tightness is Proposition 2's claim, and it is shown on constructed maps (Appendix C).

**Do learned agents reproduce the tails?** Table 1 scores every model on the held-out test states.

**Table 1.** [TBD: author check. Candidate values from `real_e3_seeds/seeds.md`, five seeds; the RSSM and transformer Hill and KS cells from `real_e3_seq_tails/seq_tails.md`.] Held-out rollouts from the test states, mean over five seeds with a 95% Student-t interval. CRPS is scaled, lower is better. Hill is the tail index of cascade sizes, lower means a heavier tail; KS is the upper-tail Kolmogorov-Smirnov distance to the realized sizes. The realized Hill index over the same days is 0.77 on Aave v2 (40 cascades) and 0.49 on Compound v2 (53).

| Model | Aave v2 CRPS | Aave v2 Hill | Aave v2 KS | Compound v2 CRPS | Compound v2 Hill | Compound v2 KS |
| --- | --- | --- | --- | --- | --- | --- |
| World model (ours) | 3.62 [3.44, 3.80] | 0.86 [0.84, 0.88] | **0.31** [0.21, 0.40] | **4.62** [4.31, 4.94] | 1.37 [1.21, 1.53] | **0.44** [0.32, 0.56] |
| Hand-coded ABM, exact rules | **3.42** [3.18, 3.67] | 1.06 [0.82, 1.30] | 0.40 [0.32, 0.48] | 5.73 [5.39, 6.08] | 0.80 [0.71, 0.89] | 0.59 [0.52, 0.67] |
| Aggregate borrower | 4.46 | 1 cascade on average | | 6.57 [6.54, 6.60] | 3 cascades on average | |
| RSSM | 3.87 [3.56, 4.19] | 4.92 [−1.05, 10.88] | 0.81 [−1.64, 3.25], 2 of 5 seeds | 6.08 [5.81, 6.34] | 1.38 [−0.40, 3.17] | 0.33 [0.24, 0.41], 4 of 5 seeds |
| Transformer | 4.25 [3.27, 5.22] | 13.03 [−4.26, 30.32] | undefined | 6.28 [5.65, 6.90] | 1.67 [−1.44, 4.77] | 0.40 [0.18, 0.61], 4 of 5 seeds |
| Hawkes | 4.44 [4.37, 4.50] | degenerate in 3 of 5 | | 6.57 [6.55, 6.58] | degenerate in 4 of 5 | |
| GARCH-t | 4.35 [4.25, 4.44] | 1.50 [1.02, 1.98] | 0.63 [0.45, 0.82] | 6.46 [6.40, 6.52] | 1.36 [1.10, 1.61] | 0.61 [0.56, 0.66] |

The RSSM and transformer tails come from 30-day rollouts of the configuration the harness selected in each seed (Appendix F.2). KS is undefined when fewer than two realized cascades exceed the model's pooled 90% quantile. That happens in every Aave v2 transformer seed and three of five Aave v2 RSSM seeds, where the models' cascades are too large: their pooled CVaR is [TBD: candidate $116M for the RSSM and $142M for the transformer against $48.4M realized, real_e3_seq_tails/seq_tails.md; author check]. On Compound v2 the pooled CVaR is [TBD: candidate $50M and $36M against $34.8M realized, real_e3_seq_tails/seq_tails.md; author check] and both models' KS is defined in four of five seeds. The Hill intervals are wide because single seeds sit far from the rest: on Compound v2 one seed of each model has a Hill index above 3.8 and a CVaR above $120M, and on Aave v2 two seeds of each model have Hill indices above 8 [TBD: candidate, real_e3_seq_tails/seed0.md to seed4.md; author check].

Four findings follow, each to be confirmed once the table is checked.

**Per-position state produces the cascades a single aggregate borrower misses.** The two models that carry the liquidation map, ours and the hand-coded simulator, have the lowest mean CRPS on both protocols. The aggregate borrower produces [TBD: candidate 1 on Aave v2 and 3 on average on Compound v2, real_e3_seeds/seeds.md; author check]. That is Proposition 4's prediction: a state of aggregates cannot see the local mass that drives a cascade.

**Cascade frequency does not separate the models; size does, on Aave v2 only.** We compare counts per 30-day window, since each model has six rollouts per test state and history has one (Appendix F.7). The sequence models produce cascades at about the realized rate, and so do we: [TBD: candidate, as ratios to the realized rate, 1.30 for ours, 1.08 for the simulator, 0.83 for the RSSM and 1.35 for the transformer on Aave v2; 1.06, 0.53, 0.92 and 1.00 on Compound v2, real_e3_seeds/exposure.md; author check]. On Aave v2 the sequence models' cascades are too large and ours match: [TBD: candidate CVaR $116M and $142M against our $45.5M and $48.4M realized, real_e3_seeds/exposure.md; author check]. On Compound v2 the order reverses. Our cascades are about three times too large in the tail, the simulator's are too small, and the sequence models are closer on average with intervals that include zero: [TBD: candidate CVaR $110M [$81M, $139M] for ours, $13M for the simulator, $50M and $36M for the RSSM and transformer, against $34.8M realized, real_e3_seeds/exposure.md; author check]. The RSSM and transformer also have a lower mean KS than ours there, over the four seeds where it is defined.

**Tail shape alone is not enough.** GARCH-t reaches a heavy Hill index, but its cascades are an order of magnitude too small: [TBD: candidate CVaR $7.0M against $48.4M realized on Aave v2, seed 0, real_e3/e3.md; author check]. Hawkes repeats one cascade size, so its index is degenerate.

**Learned agents against hand-coded ones.** Over five seeds the two cannot be told apart by CRPS on Aave v2, where their intervals overlap and the hand-coded simulator is ahead [TBD: candidate 3.42 against 3.62, real_e3_seeds/seeds.md; author check]. On Compound v2 ours is ahead and the intervals separate [TBD: candidate 4.62 [4.31, 4.94] against 5.73 [5.39, 6.08], real_e3_seeds/seeds.md; author check]. On average ours is closer to the realized tail shape by KS on both, with overlapping intervals. On Compound v2 both Hill indices are above the realized one, ours more so, and the simulator's is closer at a worse CRPS and KS [TBD: candidate Hill 1.37 and 0.80 against 0.49 realized, real_e3_seeds/seeds.md; author check]. A light index does not mean small cascades: ours are too large throughout, at the median as well as in the CVaR (Appendix F.6). The simulator's Compound v2 row moved with the gas series, since its threshold calibration window straddles London (Appendix F.5). What the learned agents add is that they need no hand-set behavior. [TBD: authors decide how to report the Compound v2 tail, and whether to claim more than parity on Compound v2, where the CRPS intervals separate.]

## 5.3 RQ1: what rule changes do

A rule change moves positions in two ways (Section 4.2). The composition effect is what the new rules do with behavior held fixed; it is computed exactly by the protocol layer. The behavioral effect is the rest.

**The rules alone.** At each clean event we apply the new parameters to the snapshot at the announcement block, holding every position fixed. [TBD: candidate, composition.md: the new rules alone make $0.38M of Aave v2 positions and $14.6M of Compound v2 positions liquidatable, one Compound wBTC cut carrying $14.0M, and most of it by value is liquidated within 7 days; author check.] No learned component enters this number.

**Is that what positions show?** The confirmatory test was frozen before the Compound v2 panel existed (Appendix E). It fixed 30 events, a 7-day window, four outcomes and pooled directional tests with Holm's correction, and it recorded two predictions from Aave v2.

- **Liquidations move as the rules predict.** [TBD: candidate pooled score +0.95, p 0.0002, rejected under Holm, g1_positions/g1_compound_confirmatory/g1_compound.md; author check.]
- **Collateral ratios do not move detectably.** [TBD: candidate +0.39, p 0.0225, not rejected at Holm's 0.0167, g1_positions/g1_compound_confirmatory/g1_compound.md; author check.] The pooled test detects an average shift of about 0.5 placebo standard deviations.
- **Borrow growth and utilization do not move.** [TBD: candidate p 0.079 and 0.64, g1_positions/g1_compound_confirmatory/g1_compound.md; author check.]

What is detectable in positions after an ordinary rule change is the part the rules produce by themselves. That is consistent with policy invariance, the assumption the agent layer rests on, but it does not establish it: the test cannot see shifts below its detection limit, and the behavioral split below is less clean.

**The behavioral split.** For each event we refit the model on data before the event's year, simulate the event window under the new rules, and compare the residual with 19 placebo windows (Section 4.2). The overlap diagnostic withholds any event whose simulated agent states sit off the training support.

**Table 2.** [TBD: author check. Candidate values from `real_e1/e1.md`.] Governance events evaluated by the behavioral split. Detections are at the per-event placebo test; Benjamini-Hochberg runs across assessable events.

| | Aave v2 | Compound v2 |
| --- | --- | --- |
| Events evaluated | 26 | 29 |
| Withheld: off support | 14 | 12 |
| Withheld: poor overlap | 1 | 2 |
| Withheld: too few placebos | 1 | 5 |
| Assessable | 10 | 10 |
| Behavior change, single event | 4 | 1 |
| Behavior change, after Benjamini-Hochberg (needs all 10 at the floor) | 0 | 0 |

The diagnostic withholds most events from 2022 on, when borrower activity had drifted away from the pre-2022 training data. Of the assessable events, [TBD: candidate five single-event detections, four on Aave v2 and one on Compound v2; four through borrow volume, one of them also through liquidation volume, and the Compound v2 one through liquidation volume; each at the placebo floor p = 0.05, real_e1/e1.md and e1.json; author check].

None survives Benjamini-Hochberg, but that null carries no information. With 19 placebos and two primary outcomes the smallest corrected p-value is 0.10, so at q = 0.10 every assessable event on a protocol would have to sit at the floor before any could be rejected [TBD: candidate 10 of 10 needed, 4 observed on Aave v2 and 1 on Compound v2, real_e1/bh_floor.md; author check]. The count of detections points the other way on Aave v2. If every null held and events were independent, four or more of ten would occur with probability [TBD: candidate 0.013, and five or more of twenty over both protocols 0.043, real_e1/bh_floor.md; author check]. That calculation is post hoc, and the events are not independent, since neighbours share placebo windows. The residual also contains model error. We therefore read the split as inconclusive: it neither supports policy invariance nor shows a behavioral response.

The bound of Section 4.2 predicts that model error makes the residual grow with the overlap term; the residual does not detectably track it on either protocol [TBD: candidate Spearman −0.13, p 0.54 over 26 Aave v2 events and 0.15, p 0.42 over 29 Compound v2 events, real_e1/e1.md; author check]. [TBD: authors decide whether this diagnostic stays in the main text now that neither protocol shows the relation.]

**Execute the rules or learn them?** We give two learners the most favorable training signal there is: every position in every earlier snapshot, labelled by its exact eligibility under the parameters then in force (protocol frozen before any fit, Appendix E). The first learns one eligibility boundary and never reads the parameters, as a learned protocol layer would. The second is a gradient-boosted classifier that reads each asset's balances and its parameter, so it can in principle respond to a change. At each event we ask which borrowers each learner moves from healthy to liquidatable when the new parameters replace the old.

[TBD: candidate, `rq1_rule_learner/rule_learner.md`; author check.] The exact rules make 504 borrowers newly liquidatable over 55 events, $14.98M of debt. The frozen boundary predicts none, by construction. The parameter-reading classifier predicts 148, and none of them is in the exact set; its exposure error is $14.95M. It learned eligibility well in distribution, with 97.6% accuracy at the event snapshots under the old parameters against 82.6% for predicting every position healthy. What it did not learn is how eligibility responds to a parameter it has seen move only a few times. [TBD: authors decide whether one off-the-shelf classifier suffices here, or whether the sequence baselines also enter this comparison.]

## 5.4 RQ2: regime shift

We hold out each crisis in turn and compare three versions of the exogenous interface that share everything else: no inputs, all six inputs, and the sparse gate. Black Thursday predates the exchange and DEX series, so it enters the borrower rows only.

**Table 3.** [TBD: author check. Candidate values from `real_e2/e2.md` (likelihoods, deterministic) and `real_e2_seeds/seeds.md` (rollouts, five seeds).] Held-out crises. Price process: negative log-likelihood per day, lower is better. Rollouts: scaled CRPS of liquidations over the crisis windows, Aave v2 / Compound v2, mean over five seeds; the lowest mean per protocol and crisis is in bold, and the intervals are in Appendix F.

| Crisis | Price NLL none | dense | sparse | Rollout none | dense | sparse |
| --- | --- | --- | --- | --- | --- | --- |
| Terra | −1.475 | −1.497 | **−1.509** | 0.535 / 2.943 | 0.457 / 3.432 | **0.428** / **2.517** |
| FTX | −1.175 | −1.340 | **−1.381** | 0.107 / 0.568 | **0.087** / **0.493** | 0.089 / 0.532 |
| USDC depeg | −1.609 | **−1.661** | −1.567 | 0.193 / 0.455 | 0.165 / 0.488 | **0.147** / **0.402** |
| Curve exploit | −1.812 | **−2.065** | −2.014 | **0.291** / 0.497 | 0.347 / 0.669 | 0.315 / **0.306** |

The sparse gate keeps three of six inputs for the price process: log gas, the stablecoin peg and 7-day volatility. [TBD: candidate, real_e2/e2.md; author check. It beats no inputs on three of four crises and all inputs on two, Terra and FTX. On the USDC depeg it is worse than no inputs (−1.567 against −1.609). For the borrower it keeps no input, and its crisis likelihood is within 0.007 per borrower-day of the other arms.] The rollouts favor the sparse arm more on Compound v2 than on Aave v2. [TBD: candidate, real_e2_seeds/seeds.md; author check. On Compound v2 the sparse arm has the lowest mean on three of four crises, all inputs on FTX, and is lowest in 15 of 20 seed-crisis pairs; its interval is separated from the all-inputs arm on the Curve exploit only. On Aave v2 the sparse arm has the lowest mean on Terra and the USDC depeg, all inputs on FTX and no inputs on the Curve exploit, 10 of 20 pairs, and its interval overlaps both other arms on every crisis. Of the seed-0 sparse wins on Aave v2 (Terra, FTX and the USDC depeg, real_e2/e2.md), Terra and the USDC depeg hold over seeds and FTX does not.] Because the borrower's gate keeps nothing, the sparse and no-input arms differ in the rollouts only through the price process. [TBD: authors decide whether RQ2 adds the 2021-05-18 and 2022-06-10 cascades, the largest on both protocols, which fall outside the five crisis windows. A sensitivity on the 2022-06-10 window (Appendix F; real_e2_extra/seeds.md) scores every arm an order of magnitude worse than on the four crises, 7.0 to 7.3 on Aave v2 and 7.5 to 8.2 on Compound v2, with the sparse arm lowest on both and its interval separated from the no-input arm on Compound v2 only; the 2021-05-18 window lies inside the training period and needs refits.]

## 5.5 Ablations

Each row of Table 4 swaps one component of the proposed design and keeps the rest. No row is tuned or selected. Every row is scored on the E3 windows with the metrics of Section 5.2, over five seeds. The full model is the proposed configuration (sparse gate, borrower history, latent types), not the validation pick, so it reproduces the world-model scores of Table 1 only in the seeds where validation picked that configuration [TBD: candidate four of five on Compound v2 and one of five on Aave v2, real_ablations/ablations_*.json against real_e3_seeds/seeds.md; author check]. Its five-seed CRPS therefore differs from Table 1's world-model row [TBD: candidate 3.76 against 3.62 on Aave v2 and 4.57 against 4.62 on Compound v2, with overlapping intervals on both, real_ablations/ablations.md against real_e3_seeds/seeds.md; author check]. The learned protocol layer keeps the true form of every rule and fits its constants and rate curve to the exact layer's behaviour on the training snapshots, so it is a best case for learning the rules.

**Table 4.** [TBD: author check. Candidate values from `real_ablations/ablations.md`.] Test scaled CRPS of the full model, then each row's paired difference from it (row minus full, positive is worse) with a 95% t-interval over five seeds, and the number of cascades per 30-day window as a ratio to the realised number (1 is exact; from `real_e3_seeds/exposure.md`).

| Variant | Aave v2 CRPS | Cascades | Compound v2 CRPS | Cascades |
| --- | --- | --- | --- | --- |
| Full model | 3.76 [3.62, 3.90] | 1.33 | 4.57 [4.34, 4.80] | 1.07 |
| Exact rules → learned rules | +1.28 [0.89, 1.68] | 0.63 | +0.32 [−0.07, 0.71] | 0.54 |
| Position book → one aggregate position | +0.71 [0.57, 0.85] | 0.00 | +1.88 [1.63, 2.14] | 0.01 |
| Borrower history removed | −0.03 [−0.20, 0.14] | 1.47 | +0.32 [−0.07, 0.70] | 1.17 |
| Sparse gate → no inputs | −0.04 [−0.08, −0.00] | 1.37 | +0.38 [0.21, 0.55] | 1.06 |
| Sparse gate → all inputs | −0.16 [−0.31, −0.01] | 1.27 | +0.16 [−0.19, 0.51] | 0.95 |
| Latent types → one pooled policy | −0.05 [−0.19, 0.09] | 1.34 | +0.14 [−0.13, 0.40] | 1.16 |
| Learned liquidator → rule liquidator | −0.30 [−0.53, −0.06] | 1.40 | −0.50 [−0.90, −0.09] | 1.63 |

[TBD: candidate findings from `real_ablations/ablations.md` and `real_ablations/tail_check.md`; author check.]

**The exact rules and the position book carry the result.** Learned rules worsen CRPS on Aave v2, by 1.28 [0.89, 1.68], and on average on Compound v2, where the interval includes zero; on both protocols they halve the number of cascades, to about 0.6 and 0.5 of the realised rate where the full model is at 1.3 and 1.1. The cascades they do produce are too large. On seed 0 their median is $18M on Aave v2 and $26M on Compound v2, against $0.36M and $0.012M realised, and at most one realised cascade reaches the pooled 90% quantile, so the upper-tail KS is undefined on Compound v2 in every seed and on Aave v2 in three of five. In the two Aave v2 seeds where it is defined it is 0.85 [0.81, 0.90], and the Hill gap grows by 0.44 [0.23, 0.65] over all five. This is the tail-side counterpart of the rule-learner result in Section 5.3. Collapsing the book to one position removes almost every cascade, as Proposition 4 predicts.

**The gate matters on Compound v2 and runs the other way on Aave v2; history and types show no CRPS effect.** Removing the history features leaves CRPS within noise on both protocols and adds cascades on Aave v2, about 0.5 more per 30-day window than the full model. Dropping every exogenous input worsens Compound v2 by 0.38 [0.21, 0.55] while bringing its upper-tail KS closer to the realised tail, by 0.06 [0.02, 0.09]. On Aave v2 both alternatives to the sparse gate score lower than it, −0.04 [−0.08, −0.00] with no inputs and −0.16 [−0.31, −0.01] with all inputs, and neither moves the Hill gap or the KS beyond noise. Latent types show no effect at this sample size.

**The learned liquidator does not earn its place.** The ABM's profit-gate rule, run with its defaults and no calibration, scores better on both protocols, and produces more cascades than the full model, 1.40 and 1.63 times the realised rate against 1.33 and 1.07. On Compound v2 the learned liquidator carries the Aave v2 cost fit (Section 5.1), so that row tests the fallback as much as the learning. [TBD: authors decide whether the model keeps the learned liquidator or makes the rule liquidator the default.]

The fits are fixed checkpoints, so the intervals measure rollout noise and not fit uncertainty. The borrower's type draws are also the same in every seed, as in Table 1. [TBD: authors decide whether Table 1 and Table 4 should redraw types per seed; the sensitivity in Appendix F, which redraws the types with the seed, says how much the world model's intervals widen.] The learned protocol layer row doubles as the "learn the rules" arm of RQ1, and Section 5.3 gives its event-level counterpart.
