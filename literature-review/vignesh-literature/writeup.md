# Writeup: Selected Literature and Ties to the RQs

Each entry gives the citation, what the paper does, and how it connects to our research questions. Entries are kept to similar length so no source is over-represented. Links to every paper are in [`references.bib`](references.bib). The PDFs are not in the repository.

## World models

**1. Ha and Schmidhuber (2018).** *Recurrent World Models Facilitate Policy Evolution.* NeurIPS 2018. arXiv:1809.01999.
Trains a generative recurrent model of an environment, then trains a policy entirely inside the learned model and transfers it back to the real environment.
*Tie:* the original statement of the idea we apply to credit: learn a simulator, then run scenarios inside it. It frames all three RQs.

**2. Hafner, Pasukonis, Ba, and Lillicrap (2025).** *Mastering Diverse Control Tasks through World Models* (DreamerV3). Nature 640, 647 to 653. arXiv:2301.04104.
One fixed configuration learns a world model and trains policies in imagination across more than 150 tasks in 8 domains, including collecting diamonds in Minecraft from scratch.
*Tie:* the current reference architecture for learned world models. It also shows policies learned inside a world model, which is what RQ3 needs for borrower, liquidator, and arbitrageur agents.

**3. Merchant, Guthrie, Mahns, Balestriero, and Levy (2026).** *Towards Financial World Modeling.* arXiv:2610.09048.
Introduces Market-1T (nearly one trillion 1-second U.S. equity observations, 2008 to 2025) and compares encoders as state representations for a future financial world model. The evaluation month explains 97.2% to 99.9% of the variation in predictive performance.
*Tie:* the closest prior financial world-model work. It stops before action-conditioned dynamics, which is where we start. Its month effect is direct evidence for the regime-shift problem in RQ2.

## Causality and generalization

**4. Schölkopf, Locatello, Bauer, Ke, Kalchbrenner, Goyal, and Bengio (2021).** *Toward Causal Representation Learning.* Proceedings of the IEEE 109(5). arXiv:2102.11107.
Argues for models built from independent causal mechanisms and states the Sparse Mechanism Shift hypothesis: small distribution changes should affect only a few mechanisms.
*Tie:* the theoretical basis for RQ2's sparse external-factor interface, and for RQ1's claim that a mechanistic model should transfer to interventions.

**5. Richens and Everitt (2024).** *Robust Agents Learn Causal World Models.* ICLR 2024. arXiv:2402.10877.
Proves that any agent satisfying a regret bound under a large set of distributional shifts must have learned an approximate causal model of the data-generating process.
*Tie:* formal motivation for RQ1 and RQ2. The result runs one way: a model that stays accurate across many interventions and shifts must have learned approximate causal structure. It does not say that a causal model is enough for accuracy, so the paper should not claim the converse.

**6. Wang, Xiao, Xu, Zhu, and Stone (2022).** *Causal Dynamics Learning for Task-Independent State Abstraction.* ICML 2022. arXiv:2206.13452.
Learns a causal dynamics model that removes unnecessary dependencies between state variables and actions, so it is less exposed to spurious correlations and generalizes better to unseen states.
*Tie:* a concrete sparse dynamics method and a natural baseline for RQ2, where external inputs should influence only the state variables they actually affect.

**7. Huang, Feng, Lu, Magliacane, and Zhang (2022).** *AdaRL: What, Where, and How to Adapt in Transfer Reinforcement Learning.* ICLR 2022. arXiv:2107.02729.
Uses a graphical model of the RL system to encode what changes across domains and where, as a compact set of change factors, so a policy can adapt with only a few target-domain samples.
*Tie:* the closest technical analogue to RQ2's sparse learned interface for external factors. A crisis regime can be treated as a new domain with its own change factors.

## DeFi lending

**8. Gudgeon, Werner, Perez, and Knottenbelt (2020).** *DeFi Protocols for Loanable Funds: Interest Rates, Liquidity and Market Efficiency.* ACM AFT 2020. arXiv:2006.13922.
Defines protocols for loanable funds (PLFs), reviews how Compound, Aave, and dYdX set interest rates from utilization, and analyzes liquidity and market efficiency empirically.
*Tie:* documents the interest rate curves that governance changes adjust, which are among the RQ1 interventions.

**9. Qin, Zhou, Gamito, Jovanovic, and Gervais (2021).** *An Empirical Study of DeFi Liquidations: Incentives, Risks, and Instabilities.* ACM IMC 2021. arXiv:2106.06389.
Measures liquidations across Aave, Compound, MakerDAO, and dYdX over two years: 28,138 liquidation events, 2,011 liquidator addresses, and 807.46M USD in proceeds.
*Tie:* the empirical baseline for liquidation statistics that RQ3's multi-agent model must reproduce, and a source of liquidator behavior to learn from.

**10. Lehar and Parlour (2022).** *Systemic Fragility in Decentralized Markets.* BIS Working Paper 1062.
Studies liquidations on Compound and Aave, including whether liquidators use their own inventory or flash loans, and measures the temporary and permanent price impact of collateral sales on nine DEXs.
*Tie:* the feedback channel behind RQ3: liquidations move collateral prices, which can trigger further liquidations. It also separates liquidator and arbitrageur roles.

**11. Klages-Mundt and Minca (2021).** *(In)Stability for the Blockchain: Deleveraging Spirals and Stablecoin Attacks.* Cryptoeconomic Systems. arXiv:1906.02152.
Models non-custodial stablecoins and shows how deleveraging spirals arise. The paper predicted these spirals in 2019, and they were then observed during Black Thursday in 2020.
*Tie:* a mechanistic account of the cascades in RQ3, and of Black Thursday, one of the RQ2 crisis regimes. Together with the fire-sale literature (see the novelty-boundary references in the README), it means spiral and fixed-point mechanics are background, not a contribution.

**12. Liu, Makarov, and Schoar (2023).** *Anatomy of a Run: The Terra Luna Crash.* NBER Working Paper 31160.
Documents the May 2022 run on the Anchor lending protocol that erased about 50 billion USD, showing that on-chain transparency let investors watch each other and sped up the run.
*Tie:* the primary empirical account of the Terra/LUNA regime in RQ2. It also shows heterogeneous agent behavior (large wallets exited first), which supports RQ3's case for agent structure.

## Simulation

**13. Kao, Chitra, Chiang, and Morrow (2020).** *An Analysis of the Market Risk to Participants in the Compound Protocol.* FAB 2020.
Uses agent-based simulation to stress-test Compound and concludes that its collateral and liquidation-incentive parameters are sufficient for liquid collateral assets.
*Tie:* the industry-standard approach we compare against and a required baseline. Its agents and parameters are specified by hand, while our world model learns agent behavior (RQ3) and is tested on real parameter changes (RQ1).

**14. Byrd, Hybinette, and Balch (2019).** *ABIDES: Towards High-Fidelity Market Simulation for AI Research.* arXiv:1904.12066.
An agent-based discrete-event market simulator with standardized message passing between agents and variable network latency, designed for AI research on equity markets.
*Tie:* the reference multi-agent market simulator in ML venues. RQ3 extends this style of simulation to lending, and the network latency it models is analogous to the congestion factor in our external inputs.

**15. Nagarajan and Ashok (2026).** *REFLEX: Reflexive Equilibrium Fixed-point Learning for Endogenous eXchanges* (subtitle: Analytic Stability Boundaries for Performative Market Making in OTC Corporate Bond Markets). ICAIF 2026, pp. 1547 to 1554, doi:10.1145/3858063.3858863. arXiv:2608.16155.
Derives closed-form stability conditions for dealers whose quoting models are retrained on the order flow their own quotes attract, and checks them against a learned market simulator.
*Tie:* relevant to RQ1. Governance changes, like retrained quoting policies, respond to and reshape the market that generates the next round of data, so intervention effects are entangled with the model's own influence.
