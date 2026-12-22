# Literature Review (Vignesh)

A first-pass review of 30 sources for the world-models-for-credit project, narrowed to 15 that we plan to cite. Later novelty checks added 33 prior-art references that bound what the paper can claim (see [Novelty-boundary references](#novelty-boundary-references)). The PDFs are copyrighted and not tracked here; every BibTeX entry links to its source. A short note on each paper and how it ties to RQ1 to RQ3 is in [`writeup.md`](writeup.md). BibTeX entries in one shared format are in [`references.bib`](references.bib). The chosen experimental design is in [`methodology/`](../../methodology/README.md).

Research questions (from the top-level [README](../../README.md)):

- **RQ1, interventional validity:** predicting the effects of held-out governance changes, and measuring how much of each effect comes from agents changing their behavior.
- **RQ2, robustness under regime shift:** whether a sparse, learned interface for external factors generalizes to held-out crises better than no external inputs or dense inputs.
- **RQ3, tail dynamics from agent structure:** whether borrower, liquidator, and arbitrageur policies learned from per-address actions reproduce liquidation-cascade tails, and how those tails depend on the distribution of liquidation prices.

## State of the field

**World models.** The modern line runs from Ha and Schmidhuber (2018), through MuZero (2019), to DreamerV3 (2023; Nature 2025). These systems learn a simulator of an environment and plan or train policies inside it. Almost all of this work is on games, control, and robotics. The closest finance work, Merchant et al. (2026), builds only the state-representation layer on U.S. equities. It does not train an action-conditioned simulator, and it finds that the evaluation month explains 97.2% to 99.9% of the variation in predictive performance. That result supports our premise that regime matters.

**Causality and generalization.** Schölkopf et al. (2021) state the Sparse Mechanism Shift hypothesis: small distribution changes tend to show up in only a few causal mechanisms. Richens and Everitt (2024) prove that an agent satisfying a regret bound across a large set of distributional shifts must have learned an approximate causal model. Causal Dynamics Learning (Wang et al., 2022) and AdaRL (Huang et al., 2022) turn this into practice by learning sparse dynamics with a compact set of domain-specific change factors. AdaRL's change factors are the closest technical analogue to the sparse external-factor interface in RQ2. The claim that causal or invariant predictors beat non-causal ones under shift is already established theory (Peters et al., 2016; Rojas-Carulla et al., 2018; Rothenhäusler et al., 2021; Christiansen et al., 2022), so RQ2 should contribute evidence, not a new theorem. None of the sparse dynamics methods has been tested on real financial crises.

**DeFi lending, observational.** Lending-protocol mechanics and interest rate models (Gudgeon et al., 2020), liquidation incentives and risks across Aave, Compound, MakerDAO, and dYdX (Qin et al., 2021), and the price impact of liquidators selling collateral on DEXs (Lehar and Parlour, 2022) are well documented. Klages-Mundt and Minca (2021) model deleveraging spirals, which they predicted in 2019 and which were then observed on Black Thursday. Liu, Makarov, and Schoar (2023) document the Terra/Anchor run and show that on-chain transparency sped it up.

**DeFi simulation.** Industry and academic stress tests use hand-specified agent-based models. Kao et al. (2020) at Gauntlet stress-test Compound this way. A later multi-asset model (Chaudhary and Pinna, 2022, extended corpus) states that its users are passive and restricts runs to one day. Simulators that follow Aave v3's contract logic already exist (Spadea and Seneviratne, 2026), so re-implementing protocol rules exactly is not new on its own. Agent behavior in DeFi simulations is hand-coded or LLM-driven (Li, 2026), not learned from on-chain actions. General multi-agent market simulators such as ABIDES (Byrd et al., 2019) target equity limit order books, not lending.

**Cascade theory.** Fire-sale models already give price-impact fixed points with multiple equilibria and jumps (Cifuentes, Ferrucci, and Shin, 2005; Cao and Feinstein, 2023), and leverage alone can generate fat tails (Thurner, Farmer, and Geanakoplos, 2012). For crypto perpetual futures, Garcia Seuma (2026) measures a subcritical branching ratio during the October 2025 cascade, finds that no single pre-crisis number predicts severity, and names the map of liquidation thresholds as the open state variable. Lipschitz models driven by Gaussian noise provably cannot produce heavy tails (Jaini et al., 2020; Ziani et al., 2026).

**Validating simulators against interventions.** Structural econometrics has long estimated behavior and then simulated new policies, and has validated such a model against a randomized experiment (Todd and Wolpin, 2006). Recent ML work evaluates world models with simulated causal agents (Schofield et al., 2025), backtests a hand-built simulator against real policy deployments (Wang et al., 2026), and gives conditions under which digital twins can be validated and transported after mechanisms change (Dadgostari and Nazemi, 2026). Adaptive agent-based models target the Lucas critique directly (Evans et al., 2025), and a recent position paper lays out a roadmap for economic world models (Han et al., 2026).

## Gaps this project can claim

**RQ1.** No prior work we found tests a learned multi-agent world model against many real, timestamped interventions with observed outcomes. Validation against single experiments (Todd and Wolpin, 2006), simulated interventions (Schofield et al., 2025), and hand-built simulators (Wang et al., 2026) exists, so the claim is the combination: learned, multi-agent, many held-out real events. Measuring how much of each effect comes from agents changing behavior (the Lucas critique) on a system with fully known rules is also new. Governance changes respond to market conditions, so they are confounded, and the paper should address this directly. REFLEX's analysis of models that reshape their own training data is a useful frame.

**RQ2.** The theory for why sparse, causal inputs generalize is known. What is missing is evidence on real, dated regime shifts: sparse and factored dynamics models have been evaluated on control benchmarks only, and Black Thursday, Terra, FTX, and the USDC depeg offer real crises to test them on.

**RQ3.** Existing DeFi simulators fix agent behavior by hand. None learns borrower, liquidator, and arbitrageur policies from on-chain data, and none tests whether learned policies reproduce how cascade tails depend on the map of liquidation prices, which Garcia Seuma (2026) leaves open.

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
| 15 | Nagarajan and Ashok, *REFLEX*, ICAIF 2026 | Simulation | RQ1 |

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

## Novelty-boundary references

Added after the novelty check. These are not part of the balanced 15. Each one marks something the paper must cite and must not claim as its own. The full claim-by-claim check is in [`methodology/`](../../methodology/README.md#novelty-boundaries).

| Topic | References | What it rules out claiming |
|---|---|---|
| Invariance and causal transfer | Peters, Bühlmann, and Meinshausen, JRSS-B 2016 (arXiv:1501.01332); Rojas-Carulla et al., JMLR 2018 (arXiv:1507.05333); Rothenhäusler et al., anchor regression, JRSS-B 2021 (arXiv:1801.06229); Christiansen et al., IEEE TPAMI 2022 (arXiv:2006.07433); Lachapelle et al., CLeaR 2022 (arXiv:2107.10098) | A theorem that sparse or causal inputs beat dense or no inputs under shift |
| Validating and transporting simulators | Todd and Wolpin, AER 2006 (structural model validated on PROGRESA); Dadgostari and Nazemi, 2026 (arXiv:2607.21667); Wang et al., 2026 (arXiv:2610.03662); Schofield et al., ICRA 2025 (arXiv:2508.01922) | Identification of new-policy effects from invariant mechanisms; being first to validate a simulator against real interventions |
| Agent-based and economic world models | Evans et al., ADAGE, AAMAS 2025 (arXiv:2501.09429); Cozzi et al., 2025 (arXiv:2505.21426); Han et al., 2026 (arXiv:2608.06020); Spadea and Seneviratne, 2026 (arXiv:2604.14583); Li, 2026 (arXiv:2610.15973) | Learned per-agent behavior in agent-based models in general; an exact Aave protocol simulator; the "economic world model" framing |
| Cascades and fire sales | Cifuentes, Ferrucci, and Shin, JEEA 2005; Cao and Feinstein, 2023 (arXiv:2311.05977); Thurner, Farmer, and Geanakoplos, Quantitative Finance 2012 (arXiv:0908.1555); Garcia Seuma, 2026 (arXiv:2608.03616); Granovetter, AJS 1978; Onaga, Caccioli, and Kobayashi, 2022 (arXiv:2207.03194); Brunnermeier and Pedersen, RFS 2009; Greenwood, Landier, and Thesmar, JFE 2015 | Price-impact fixed points, multiple equilibria, jumps, and the branching ratio λ = kρ̃; that threshold distributions, not aggregates, determine cascades; the 1/(1−λ) shock multiplier and its matrix form |
| Policy evaluation technique (RQ1) | Kearns and Singh, Machine Learning 2002; Ross, Gordon, and Bagnell, AISTATS 2011 (arXiv:1011.0686); Metelli et al., NeurIPS 2018 (arXiv:1809.06098); Bickel, Brückner, and Scheffer, JMLR 2009; Abadie, Diamond, and Hainmueller, JASA 2010; Saez, Slemrod, and Giertz, JEL 2012; Botosaru and Liu, 2026 (arXiv:2601.05493) | The simulation lemma and its χ² change of measure; classifier density ratios; placebo inference; the mechanical and behavioral split of a policy effect |
| World models that execute rules | Lehrach et al., 2025 (arXiv:2510.04542); Ki et al., 2026 (arXiv:2610.26811). Added 2026-12-22 | Running given rules as code inside a world model, or separating rule execution from a learned component. Neither learns participants' behavior from data |
| Heavy tails and Lipschitz models | Jaini et al., ICML 2020 (arXiv:1907.04481); Ziani, Horvath, and Ballarini, EPEW 2026 (arXiv:2605.18931) | That Lipschitz models with Gaussian noise cannot produce heavy tails |

## Verification notes

All 51 arXiv IDs in this review (27 from the first pass, 24 from the novelty checks) were checked against arXiv for title, authors, and date. Granovetter (1978), Brunnermeier and Pedersen (2009), Greenwood, Landier, and Thesmar (2015), Kearns and Singh (2002), Abadie, Diamond, and Hainmueller (2010), and Saez, Slemrod, and Giertz (2012) were checked against Crossref, and Bickel, Brückner, and Scheffer (2009) against the JMLR page. All 15 PDFs were opened, and their first pages matched the expected title and authors. Novelty-boundary references are cited by arXiv link only, with no PDFs stored.

| How the venue was confirmed | Papers |
|---|---|
| Stated in the PDF | Richens and Everitt; AdaRL; Qin et al.; Kao et al.; Lehar and Parlour |
| arXiv comment field | Ha and Schmidhuber; Wang et al.; Klages-Mundt and Minca; Schölkopf et al. |
| Publisher listing | REFLEX (ICAIF, Crossref); DreamerV3 (Nature); Gudgeon et al. (AFT); Liu et al. (NBER) |
| No venue yet, cited as arXiv | Merchant et al.; ABIDES (2019 preprint) |

Open items:

- DreamerV3's Nature title is *Mastering diverse control tasks through world models*. The PDF here is the arXiv version, *Mastering Diverse Domains through World Models*.
- The Lehar and Parlour PDF is marked "Preliminary". Check for a newer version before quoting numbers.
- Todd and Wolpin (AER 2006) and Cifuentes, Ferrucci, and Shin (JEEA 2005) are not on arXiv. Their venues are from memory and a working-paper listing, so confirm the journal versions before citing.
- The PDFs are copyrighted, so they are kept locally and not tracked in this repository. Do not redistribute them.
