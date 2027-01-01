# Proposal: Fragility Memory, a new paper

**Status, 2027-01-01: a proposal. Neither author has agreed to it, and it does not replace the paper in [`../`](../README.md).** Shriraghav asked for a new method in the same field: cascades in finance, with crypto only as the data that tests it. Every number is a candidate until an author checks it.

- PDF: [`main.pdf`](main.pdf). Text: `*.tex`. Sentences that depend on results are in `claims.tex`. Tables and `numbers_hidden.tex` come from [`hidden_tables.py`](../../ml-contributions/fragility-memory/hidden_tables.py) and `hidden_predictions.py`, figures from `hidden_figs.py` and `figs.py`.
- Theory and novelty log: [`fragility-memory.md`](../../math-derivations/fragility-memory.md). Lean proofs: [`lean/FragilityMemory/`](../../math-derivations/lean/README.md).
- Experiments: [`ml-contributions/fragility-memory/`](../../ml-contributions/fragility-memory/README.md).

**This is the second version.** The first one beat its rivals at a task easier than the one it claimed: every model saw the liquidations earlier in the same hour. With the hour hidden its lead was gone in one test and small in the other. The second version is trained and scored with the hour hidden. Appendix F of the draft tells the story with numbers.

**Results of the sealed 2026 test.** 8 of 13 frozen predictions held, the primary one among them. Share of deviance explained in falls over 4%:

| | Contracts of the fit | New crypto | Stocks, commodities |
| --- | --- | --- | --- |
| Ours, trained on calm hours only | **0.51** | **0.45** | 0.31 |
| Best rival, trained on calm hours only | 0.30 | 0.28 | 0.21 |
| Best rival, trained on all hours | 0.46 | 0.40 | 0.36 |

The lead over calm-trained rivals is clear in all three groups. Against rivals trained on crashes it is clear only on the contracts of the fit. In crypto rises there is no clear lead, and carried unchanged to a second exchange the layer fails, as all sequence models do. Details and failures: [experiments README](../../ml-contributions/fragility-memory/README.md).

## The idea

Most world models remember the past as a free vector. This one remembers a crowd: agents nobody can see, sorted by how far each is from failing.

A crash is many small falls at once. It makes the same agents fail. So a model of the crowd, fitted in calm times, already contains the crash.

## System architecture

```mermaid
flowchart LR
  P[Price path] --> R
  subgraph L[Fragility memory: one step]
    M[(Crowd M<br/>mass by distance<br/>to failure)] --> R[Read<br/>mass crossed times<br/>failure probability]
    R --> E[Erase<br/>who failed is gone]
    E --> C[Correct<br/>true run only]
    C --> D[Decay<br/>quiet exits]
    D --> V[Move<br/>every distance shifts<br/>with the price]
    V --> W[Write<br/>new agents, so the<br/>total matches]
    W --> M
  end
  S[Speed<br/>how far the price ran<br/>in 5 and 30 minutes] --> R
  G[Level<br/>failures seen over expected,<br/>fades with exposure] --> R
  R --> O[Predicted failures]
  Y[Observed failures] -. true run .-> C
  Y -. true run .-> G
  B[Observed total] -. true run .-> W
  O -. blind run: its own output .-> W
```

Two copies run side by side. The **true run** sees what happens. At the start of each hour the **blind run** copies its state and then gets the price path alone. Only the blind run is trained and scored.

| Part | Learned or exact | Parameters |
| --- | --- | --- |
| Read, erase, move, write total | Exact bookkeeping | 0 |
| Where new agents set their limits | Learned curve per side | 28 |
| How fast agents leave, by distance, per unit of time and of trading | Two learned curves per side | 56 |
| Chance that a crossed agent fails: base, and distance run in 5 and 30 minutes | Learned power laws | 10 |
| Level from failures seen, fading with time and with exposure | Gamma-Poisson posterior, strength and both rates learned | 6 |
| Correction of the crowd by observed failures | Form fixed, strength and reach learned | 4 |
| Open interest in the blind hour | Share of the sold amount that leaves | 2 |

106 parameters in all, none per market.

## What is claimed, and what is not

| Claim | Support |
| --- | --- |
| A population sorted by distance to failure, swept by a known signal and run blind, is new as the state of a trained recurrent layer | About 85 arXiv queries and three web searches, 2027-01-01. Closest: First Passage Attention (arXiv:2610.22714) and MC-LSTM (arXiv:2101.05186), which already conserves mass |
| Calm data bound the error in a crash | Theorem 3, Lean. Given the failure probabilities. Crash speeds lie above every calm speed, and no theorem covers that |
| One crash cannot distort the level for long | Theorem 6, Lean |
| Trained in calm times, it predicts liquidations in large falls better than rivals trained the same way | Sealed 2026 test, all three groups |
| It beats rivals trained on crashes | Only for falls on the contracts of the fit, by 0.06 [0.01, 0.11] |
| It carries over to another exchange | **No.** Both predictions failed |
| The state is a readable map of who holds what | **Not claimed.** On development data a plain four-day price move follows the real crowd better |
| The correction step matters | Weak. It adds 0.04 in crypto falls and nothing on other assets |

Not claimed: conserved recurrent states, running extrema as memory, threshold models, liquidation maps, mean-field cascades, discounted evidence. All are cited.
