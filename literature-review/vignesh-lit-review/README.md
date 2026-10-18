# Literature Review (Vignesh)

A first-pass review of 30 sources for the world-models-for-credit project, narrowed to 15 that we plan to cite. The PDFs of the 15 are in [`papers/`](papers/). A short note on each paper and how it ties to RQ1 to RQ3 is in [`writeup.md`](writeup.md). BibTeX entries in one shared format are in [`references.bib`](references.bib).

Research questions (from the top-level [README](../../README.md)):

- **RQ1, interventional validity:** predicting the effects of governance changes the model never saw in training.
- **RQ2, robustness under regime shift:** whether a sparse, learned interface for external factors helps generalization to unseen crises.
- **RQ3, tail dynamics from agent structure:** whether learned borrower, liquidator, and arbitrageur policies reproduce liquidation-cascade tails.

## State of the field

**World models.** The modern line runs from Ha and Schmidhuber (2018), through MuZero (2019), to DreamerV3 (2023; Nature 2025). These systems learn a simulator of an environment and plan or train policies inside it. Almost all of this work is on games, control, and robotics. The closest finance work, Merchant et al. (2026), builds only the state-representation layer on U.S. equities. It does not train an action-conditioned simulator, and it finds that the evaluation month explains 97.2% to 99.9% of the variation in predictive performance. That result supports our premise that regime matters.

**Causality and generalization.** Schölkopf et al. (2021) state the Sparse Mechanism Shift hypothesis: small distribution changes tend to show up in only a few causal mechanisms. Richens and Everitt (2024) prove that an agent satisfying a regret bound across a large set of distributional shifts must have learned an approximate causal model. Causal Dynamics Learning (Wang et al., 2022) and AdaRL (Huang et al., 2022) turn this into practice by learning sparse dynamics with a compact set of domain-specific change factors. AdaRL's change factors are the closest technical analogue to the sparse external-factor interface in RQ2. None of these methods has been tested on real financial crises.

**DeFi lending, observational.** Lending-protocol mechanics and interest rate models (Gudgeon et al., 2020), liquidation incentives and risks across Aave, Compound, MakerDAO, and dYdX (Qin et al., 2021), and the price impact of liquidators selling collateral on DEXs (Lehar and Parlour, 2022) are well documented. Klages-Mundt and Minca (2021) model deleveraging spirals, which they predicted in 2019 and which were then observed on Black Thursday. Liu, Makarov, and Schoar (2023) document the Terra/Anchor run and show that on-chain transparency sped it up.

**DeFi simulation.** Industry and academic stress tests use hand-specified agent-based models. Kao et al. (2020) at Gauntlet stress-test Compound this way. A later multi-asset model (Chaudhary and Pinna, 2022, extended corpus) states that its users are passive and restricts runs to one day. General multi-agent market simulators such as ABIDES (Byrd et al., 2019) target equity limit order books, not lending.

## Gaps this project can claim

**RQ1.** No prior work uses timestamped governance changes as natural experiments for a learned simulator. Governance changes respond to market conditions, so they are confounded, and the paper should address this directly. REFLEX's analysis of models that reshape their own training data is a useful frame.

**RQ2.** Sparse and factored dynamics models have been evaluated on control benchmarks only. Black Thursday, Terra, FTX, and the USDC depeg offer real, dated regime shifts to test them on.

**RQ3.** Existing DeFi simulators fix agent behavior by hand. None learns borrower, liquidator, and arbitrageur policies from on-chain data.

## The 15 selected papers

| # | Paper | Area | RQs |
|---|---|---|---|
| 1 | Ha and Schmidhuber, *Recurrent World Models Facilitate Policy Evolution*, NeurIPS 2018 | World models | Framing |
| 2 | Hafner et al., *Mastering Diverse Control Tasks through World Models* (DreamerV3), Nature 2025 | World models | Framing, RQ3 |
| 3 | Merchant et al., *Towards Financial World Modeling*, arXiv 2026 | World models | RQ2 |
| 4 | Schölkopf et al., *Toward Causal Representation Learning*, Proc. IEEE 2021 | Causality | RQ1, RQ2 |
| 5 | Richens and Everitt, *Robust Agents Learn Causal World Models*, ICLR 2024 | Causality | RQ1, RQ2 |
| 6 | Wang et al., *Causal Dynamics Learning for Task-Independent State Abstraction*, ICML 2022 | Causality | RQ2 |
| 7 | Huang et al., *AdaRL: What, Where, and How to Adapt in Transfer Reinforcement Learning*, ICLR 2022 | Causality | RQ2 |
| 8 | Gudgeon et al., *DeFi Protocols for Loanable Funds*, AFT 2020 | DeFi lending | RQ1 |
| 9 | Qin et al., *An Empirical Study of DeFi Liquidations*, IMC 2021 | DeFi lending | RQ3 |
| 10 | Lehar and Parlour, *Systemic Fragility in Decentralized Markets*, BIS WP 1062, 2022 | DeFi lending | RQ3 |
| 11 | Klages-Mundt and Minca, *(In)Stability for the Blockchain*, Cryptoeconomic Systems 2021 | DeFi lending | RQ2, RQ3 |
| 12 | Liu, Makarov, and Schoar, *Anatomy of a Run: The Terra Luna Crash*, NBER WP 31160, 2023 | DeFi lending | RQ2 |
| 13 | Kao et al., *An Analysis of the Market Risk to Participants in the Compound Protocol*, FAB 2020 | Simulation | RQ1, RQ3 |
| 14 | Byrd, Hybinette, and Balch, *ABIDES*, arXiv 2019 | Simulation | RQ3 |
| 15 | Nagarajan and Ashok, *REFLEX*, arXiv 2026 | Simulation | RQ1 |

### How the list was balanced

- **By area:** 3 world-model papers, 4 causality papers, 5 DeFi lending papers, and 3 simulation papers.
- **By RQ:** RQ1 is supported by 5 papers, RQ2 by 7, and RQ3 by 6.
- **One paper per research group.** Two overlapping Imperial and UCL groups had four strong candidates, so we kept one from each (Gudgeon et al. and Qin et al.). Klages-Mundt and Minca had two, and we kept one.
- **Our own work appears once.** REFLEX is cited once, for one point (learned models that reshape their own data), and gets the same treatment as every other entry.
- **Same citation format for all.** Every entry in `references.bib` uses the same fields and style. In the paper, give each source about one sentence in related work.

## Extended corpus (not selected)

These were reviewed and are good substitutes if a reviewer asks for more coverage of a topic.

- **World models and causality:** MuZero (arXiv:1911.08265); Invariant Risk Minimization (arXiv:1907.02893); Recurrent Independent Mechanisms (arXiv:1909.10893); Factored Adaptation for Non-Stationary RL, NeurIPS 2022 (arXiv:2203.16582); SPARTAN sparse transformer world model (arXiv:2411.06890).
- **Financial simulators:** Towards Causal Market Simulators, ICAIF 2025 workshop (arXiv:2511.04469); MarS, ICLR 2025 (arXiv:2409.07486).
- **DeFi lending and crises:** Liquidations: DeFi on a Knife-edge, FC 2021 (arXiv:2009.13235); The Decentralized Financial Crisis (arXiv:2002.08099); While Stability Lasts (arXiv:2004.01304); Toxic Liquidation Spirals (arXiv:2212.07306); Measuring DeFi Risk (arXiv:2609.07902); USDC depeg contagion after SVB (arXiv:2606.07442).
- **DeFi simulation and pricing:** multi-asset agent-based lending model (arXiv:2211.08870); A Curationary Tale, dynamic pricing in DeFi lending (arXiv:2503.18237).

## Verification notes

All 27 arXiv IDs in this review were checked against the arXiv API for title, authors, and date. All 15 PDFs were opened, and their first pages matched the expected title and authors.

| How the venue was confirmed | Papers |
|---|---|
| Stated in the PDF | Richens and Everitt; AdaRL; Qin et al.; Kao et al.; Lehar and Parlour |
| arXiv comment field | Ha and Schmidhuber; Wang et al.; Klages-Mundt and Minca; Schölkopf et al. |
| Publisher listing | DreamerV3 (Nature); Gudgeon et al. (AFT); Liu et al. (NBER) |
| No venue yet, cited as arXiv | Merchant et al.; ABIDES (2019 preprint); REFLEX |

Open items:

- DreamerV3's Nature title is *Mastering diverse control tasks through world models*. The PDF here is the arXiv version, *Mastering Diverse Domains through World Models*.
- REFLEX's PDF header says ICAIF '26, but its DOI is still a placeholder. Update the entry once the proceedings are out.
- The Lehar and Parlour PDF is marked "Preliminary". Check for a newer version before quoting numbers.
- The PDFs are for private reference in this repository only. Do not redistribute them.
