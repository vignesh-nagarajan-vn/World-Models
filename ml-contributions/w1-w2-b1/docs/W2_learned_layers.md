# W2: learned layers

Work item W2: "Borrower policy with latent types, profit-gated liquidator with fitted
costs, arbitrageur linking DEX and exchange prices, and the sparse exogenous gate." Paper
placement: about 1.25 pages with the model section (draft text in `docs/paper_text.md`).

## Design, as implemented in `wmcredit/agents/`

Every policy sees the market only through the protocol quantities z computed by the
protocol layer (`features.py`: log health factor, borrow and supply rates, utilization,
liquidation threshold, LTV headroom, bonus, log collateral value, last oracle return) and
the exogenous inputs the gate lets through. That is the policy-invariance structure of
the methodology: governance parameters reach agents only through z.

| Layer | Model | Learned from | Parameters |
|---|---|---|---|
| Borrower (`borrower.py`) | K latent types; per type a categorical policy over {nothing, top up, repay, borrow, withdraw} and a Beta size for the chosen action; shared MLP trunk (or linear) | per-address actions by EM: E-step gives each address a posterior over types from all its actions, M-step fits the policies by weighted likelihood; deterministic annealing, floored mixing weights and restarts avoid collapsed types | trunk, K heads, K x 5 Beta pairs, mixing weights |
| Liquidator (`liquidator.py`) | profit-gated: liquidates with probability sigmoid(alpha (net - g gas - margin)); net = DEX proceeds of the optimal sale minus debt repaid; size c* from the pool depth (`math-derivations/model-layer-guarantees.md`, P4) | eligible position-steps, logistic regression | alpha, gas units g, margin, gate weights |
| Arbitrageur (`arbitrageur.py`) | closes a fraction sigmoid(b0 + b1 log gas) of the DEX-CEX log gap when the gap exceeds a threshold; its CEX leg is the next step's permanent impact | the per-step (gap, gas, realised DEX move) series: Gaussian likelihood of the closed fraction on rows above the threshold; the threshold is the smallest traded gap | b0, b1, threshold, noise |
| Price process (`price_process.py`) | CEX log return = mu + psi flow + exp(s0 + w . x_gated) eps | Gaussian likelihood | mu, psi, s0, w |
| Exogenous gate (`exogate.py`) | per consumer a sigmoid gate on each input; sparse arm trains with L1 on the gates and a V-REx variance-of-risk penalty across environments; hard threshold at 0.5 for evaluation; "dense" and "none" arms fix the gate open or closed | jointly with all four consumers, across the training regimes | one logit per (consumer, input) |

`train.py` does all of this in one object (`JointTrainer.fit`). `world_model.py` composes
the fitted layers with the protocol layer into the simulator, with `rollout`,
`composition_and_behavior` (M2 estimators on a realised exogenous path) and `cascade`
(the one-shot fixed point M1 bounds).

Design choices worth stating in the paper:

- Types are per address and latent. The posterior over types is a by-product and gives
  the behavioural segmentation (cautious, passive, leverage-seeking in the synthetic world).
- Nothing is trained on liquidation volumes, cascade sizes or tails. Borrower types and
  the liquidator are fitted per address and per eligible position-step; the arbitrageur
  and the price process are fitted on the per-step gap, trade and return series. The RQ3
  design ("no loss on tails") is enforced by construction.
- The liquidator's only free parameters are costs. The optimal sale size and the capacity
  limit follow from the DEX pool, as the methodology prescribes.
- Counterfactuals condition on the realised exogenous innovations and keep each model's
  own endogenous impact (`ReplayPriceProcess`), which is M2's conditioning on x_{1:H}.

## Validation on the synthetic world (`tests/test_agents.py`, `experiments/`)

The synthetic world (`wmcredit/data/synthetic_world.py`) uses the exact rules, three true
borrower types in the same family, a true profit-gated liquidator, a true arbitrageur, a
true heteroskedastic price process and six exogenous inputs of which three are causal.

| Check | Result (n = 150 to 300 addresses, two calm regimes) |
|---|---|
| Latent types recovered (best permutation accuracy) | 0.93 to 1.00 across seeds; 1.00 at n = 200, T = 900 |
| Liquidator costs | alpha 0.072 to 0.078 (true 0.08), gas units 390k to 440k (true 450k), margin 10 (true 15; margin and gas trade off) |
| Price impact and volatility | psi -0.33 to -0.47 (true -0.5), sigma0 0.0115 to 0.0124 (true 0.012) |
| Gate selection (sparse arm) | borrower: gas; liquidator: gas; price: vol index (sometimes plus the correlated spurious copy); pure-noise inputs always dropped |
| Held-out crisis price NLL | sparse and dense about -2.0; none +1.7 to +1.9 (cannot see the vol index) |

The dense arm is not worse than the sparse arm on this synthetic world: the spurious
inputs are weak enough that an unconstrained model ignores them. That is the right outcome
for a world not designed to punish density; whether sparsity helps on real crises is RQ2's
empirical question and is not prejudged here.

## What remains for the real data

- Feature construction from the replayed state (W1 gives z per address and block).
- Address-level data cleaning: contracts, bots and aggregators act differently from
  individuals; the type model will absorb some of this, but liquidator addresses must be
  separated from borrowers first.
- The arbitrageur's gap series needs DEX swap logs and the matching CEX price at the block.
- Hyperparameters (K, hidden size, penalties) by held-out likelihood on a pre-crisis
  regime, never on a crisis.
