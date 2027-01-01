# Proposal: Shock Matching, a new paper

**Superseded on 2027-01-01 by [fragility memory](../fragility-memory/README.md).** The second batch was stopped with 36 of 55 runs finished. In it the best ordinary loss also tuned its clipping norm. In the 9 of 12 settings that finished, shock matching has the lower error in 5, and the mean ratio of errors is 1.00. That removes most of the advantage over ordinary losses, so this is not a basis for a submission. `main.pdf` is the first-batch draft and is stamped as such. The `.tex` files are ahead of it and do not build without the missing runs.

**Status, 2027-01-01: a proposal. Neither author has agreed to it, and it does not replace the paper in [`../`](../README.md).** It was drafted at Shriraghav's request for a new method rather than classical tools. Every number is a candidate until an author checks it.

- PDF: [`main.pdf`](main.pdf). Source: `*.tex`. Tables, figures and numbers are written by [`summarize.py`](../../ml-contributions/shock-matching/summarize.py).
- Theory: [`shock-matching.md`](../../math-derivations/shock-matching.md), with Lean proofs in [`lean/`](../../math-derivations/lean/README.md) and the novelty log.
- Experiments: [`ml-contributions/shock-matching/`](../../ml-contributions/shock-matching/README.md).

## The idea

Do not ask how wrong a simulated outcome is. Ask how much the shock would have to change for the model to be right. That number stays small and smooth where the outcome jumps.

Three things follow:

1. **A loss.** Outcome error divided by the model's own sensitivity to the shock. Its gradient cannot explode.
2. **A closed form.** For exact cascades the explaining shock is a sort and a running maximum, so the agents can be trained without simulating.
3. **A certificate.** Shock errors measured in calm times, pushed through the simulator, give intervals that still hold in a crisis.

## How it answers the request

| Asked for | Where it is |
| --- | --- |
| How exact rules change error propagation | Theorems 1, 3 and 5: in shock units one-step errors average instead of multiplying |
| Tighter bounds for hybrid than for fully learned models | Theorem 9: a floor for the surrogate, none for the hybrid. Tested by training in calm regimes only |
| Heterogeneous, interacting agents, state-dependent contagion | Every theorem. Agents differ and Jacobians may depend on the state |
| When accurate one-step predictions fail | Proposition 7 (simultaneity bias), and the floor in Theorem 9 |
| A computable certificate | Theorem 8 |
| Theory that predicts real error across regimes | The RE number, fixed for 15 settings before the test. Coverage across three regimes |
| Starting errors against branching errors | Section 3.1 and Corollary 1: shock gradients $u/\alpha$ and $x/\alpha$, with no $1/(1-\lambda)^2$. How common near-critical cases are decides which of the two an outcome loss learns badly |
| A general framework beyond finance | Contagion, epidemics, cooperative circuits, reservoirs |

## System architecture

```mermaid
flowchart LR
  subgraph W[World model]
    K[Known rules<br/>bookkeeping, contract code] --> F[One step F]
    N[Learned behaviour<br/>one network per agent type] --> F
    C[Shock port c] --> F
    F -->|roll out| Y[Outcome y and sensitivity s<br/>one forward derivative]
  end
  Y --> L[Shock loss<br/>error divided by s]
  X[Exact cascade inverse<br/>sort and running maximum] --> L
  N --> X
  L -->|bounded gradient| N
  Y --> R[Shock residuals on held-out data]
  R --> Q[Calibrated radius r]
  Q --> I[Interval: y at u minus r to y at u plus r]
  Y --> I
  I --> G{Width}
  G -->|narrow| T[Trust the forecast]
  G -->|wide| A[Report a possible cascade]
```

| Module | Input | Output | Code |
| --- | --- | --- | --- |
| Rules | State, decisions, shock | Next state | `domains.py`, `onchain.py` |
| Behaviour | What an agent sees | Its response curve | `train.py` |
| Shock port | A scalar | A shift of every exogenous input | `domains.roll` |
| Loss | Outcome, sensitivity, data | Shock error | `losses.py` |
| Exact inverse | Thresholds, sizes, impact | The shock that explains an outcome | `discrete.py` |
| Certificate | Held-out residuals | An interval per forecast | `certificate.py` |

**Choosing the port is the one modelling decision.** Put it where the errors enter. One constant shift of transmission looked right for epidemics in development and lost on the test period.

## What is still needed for a strong submission

The draft is complete, and its weakest point is real data. In order of value:

1. **One real system where the loss wins.** Both tried so far give no gain. The theory says where to look: errors that enter as shocks, amplification that varies a lot between examples, and behaviour that decides how cascades *start*. Candidates are power-grid cascades, bank stress tests, and traffic breakdown. Choose and freeze it before looking at results.
2. **A shock that varies over time.** The epidemic data suggest that one constant shift is too rigid. How far Theorem 1 and the inverse carry over to a shock path is open.
3. **A larger learned rival.** Reviewers will ask for a stronger fully learned model than a three-round graph network, trained with more data.
4. **An outside check of the novelty claim.** The search is logged in the theory notes. The closest work is half-inverse gradients and scale-invariant physics training.

**Dates (read on 2026-12-22):** abstract January 14, paper and supplement January 22, 2027 (AoE). Item 1 may not fit before then. If it does not, a later venue is the better choice for this paper.

**Decisions for both authors:**

- Whether this is a separate paper, replaces the current one, or waits.
- The AI disclosure in `statements.tex`. It says what was done here, and both authors must confirm it.
- A check of every number against `results/test`.
