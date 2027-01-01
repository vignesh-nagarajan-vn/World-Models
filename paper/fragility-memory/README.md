# Proposal: Fragility Memory, a new paper

**Status, 2027-01-01: a proposal. Neither author has agreed to it, and it does not replace the paper in [`../`](../README.md).** Shriraghav asked for a new method in the same field: cascades in finance, with crypto only as the data that tests it. Every number is a candidate until an author checks it.

- PDF: [`main.pdf`](main.pdf). Text: `*.tex`. Sentences that depend on results are in `claims.tex`. Tables and `numbers.tex` come from [`paper_tables.py`](../../ml-contributions/fragility-memory/paper_tables.py), figures from `figs.py`.
- Theory and novelty log: [`fragility-memory.md`](../../math-derivations/fragility-memory.md). Lean proofs: [`lean/FragilityMemory/`](../../math-derivations/lean/README.md).
- Experiments: [`ml-contributions/fragility-memory/`](../../ml-contributions/fragility-memory/README.md).

> **Correction, 2027-01-01: the scores below do not measure a stress test.** Hours are scored by adding up predictions of about five minutes each, and every sequence model sees the liquidations earlier in the same hour. A check found this after scoring. With the running hour hidden, as a stress test needs, our score on the development data falls from 0.76 to about 0.67 on falls of more than 4%, and a gated recurrent network trained on all hours scores 0.69. Read the results as short-range forecasts. Do not quote them as stress tests. A new version, trained and scored with the hour hidden, is in progress; the rescoring script is [`stress.py`](../../ml-contributions/fragility-memory/stress.py).

## The idea

Most world models remember the past as a free vector. This one remembers a crowd: agents nobody can see, sorted by how far each is from failing.

A crash is many small falls at once. It makes the same agents fail. So a model of the crowd, fitted in calm times, already contains the crash.

## System architecture

```mermaid
flowchart LR
  P[Price path of the step] --> R
  subgraph L[Fragility memory: one step]
    M[(Crowd M<br/>mass by distance<br/>to failure)] --> R[Read<br/>mass crossed times<br/>failure probability]
    R --> E[Erase<br/>who failed is gone]
    E --> C[Correct<br/>by what really failed]
    C --> D[Decay<br/>quiet exits]
    D --> V[Move<br/>every distance shifts<br/>with the price]
    V --> W[Write<br/>new agents, so the<br/>total matches]
    W --> M
  end
  R --> O[Predicted failures]
  Y[Observed failures] --> C
  B[Observed total] --> W
  M --> S[Stress test<br/>who fails if the price<br/>falls by x now]
```

| Part | Learned or exact | Parameters |
| --- | --- | --- |
| Read, erase, move, write total | Exact bookkeeping | 0 |
| Where new agents set their limits | Learned curve per side | 28 |
| How fast agents leave, by distance, per unit of time and of trading | Two learned curves per side | 56 |
| Chance that a crossed agent fails, by speed | Learned power law | 4, and two offsets per market |
| Update of that chance by past failures | Gamma-Poisson posterior, strength and memory learned | 4 |
| Correction of the crowd by observed failures | Form fixed, strength and reach learned | 4 |

96 parameters in all, plus two per market.

## What is claimed, and what is not

| Claim | Support |
| --- | --- |
| A conserved population as the state of a trained recurrent layer is new | About 65 arXiv queries and three web searches, 2027-01-01. Closest: First Passage Attention, arXiv:2610.22714 |
| Calm data bound the error in a crash | Theorem 3, Lean. Given the failure probabilities. A third of the crash volume lies outside the range it covers, and most of it at speeds no calm hour reached |
| Trained on calm hours, it beats rivals trained on crashes | Two frozen tests on real liquidations: 0.70 against 0.65, and 0.87 against 0.81 |
| It carries over to contracts nobody trained on | 0.59 against 0.44 (interval touches zero), and 0.85 against 0.64 |
| Only this layer extrapolates from calm to crash | **Not claimed.** First Passage Attention gets the total about as right. Ours is better at which contract and when |
| Spending each memory once matters in practice | **Not shown.** Keeping failed agents in the crowd changes nothing in these data |
| It infers the true hidden crowd in dollars | **Failed on the test.** Reported as such |

Not claimed: running extrema as memory, threshold models, liquidation maps, mean-field cascades. All are cited.

## What is still needed

1. **Both authors must agree**, and check every number against `results/`.
2. **The AI disclosure** in `statements.tex` is a draft that both authors must confirm.
3. **A second venue.** All liquidation data come from one exchange.
4. **The on-chain level.** The crowd is too large near the price after 2022. Any repair must be designed on data before July 2022 and tested on a protocol not used here, for example Aave v2.
5. **Dates**, read on 2026-12-22: abstract January 14, paper January 22, 2027 (AoE).
