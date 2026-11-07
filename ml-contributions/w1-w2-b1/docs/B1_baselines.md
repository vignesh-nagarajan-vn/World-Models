# B1: baselines

Work item B1: "DreamerV3-style recurrent world model, transformer world model, hand-coded
agent-based simulator, Hawkes and GARCH tail models, and a single aggregate borrower."
Paper placement: rows in every results table. All six are in `wmcredit/baselines/` with
one evaluation interface, and the tracker's rule applies: same data, tuning budget and
evaluation as the world model.

| Baseline | File | Sees | Fitted on | Predicts |
|---|---|---|---|---|
| DreamerV3-style RSSM | `rssm.py` | aggregate state (11 dims) and conditioning inputs (6 exogenous + 3 parameters) | training regimes, sequence windows | open-loop imagination from a posterior context |
| Transformer world model | `transformer_wm.py` | same | same | autoregressive sampling with a sliding context |
| Hand-coded ABM (Kao et al. style) | `abm.py` | the exact protocol layer, rule agents | a coarse grid on two rule parameters against training moments, volatility from returns | simulation |
| Hawkes | `hawkes.py` | liquidation event times and sizes | exact exponential-kernel MLE | Ogata thinning, empirical marks |
| GARCH(1,1)-t | `garch.py` | CEX returns and an aggregate liquidation response | MLE plus least squares | simulated returns and response |
| Single aggregate borrower | `aggregate_borrower.py` | the world model with the book collapsed to one position and one borrower type | the pooled per-address data (K = 1) | simulation |

Details that matter for fairness:

- The RSSM keeps DreamerV3's ingredients at small scale: GRU deterministic state,
  categorical stochastic state with 1% unimix, symlog targets, KL balancing with free bits.
  The decoder is Gaussian on the symlog of the aggregates, with a hurdle (Bernoulli activity
  plus Gaussian size) on the zero-inflated dims (liquidated volume, number of liquidations,
  bad-debt increment). Without the hurdle a Gaussian in log space samples absurd volumes.
  Sampled trajectories are clipped to the training range in standardised units.
- The transformer uses the same inputs, targets, hurdle and clipping.
- The ABM uses the same exact rules, slippage and arbitrage mechanics as the world model;
  only the agents differ (fixed rules, no types, nothing learned per address). Its price
  model is a constant-volatility GBM with the impact term, so it has no exogenous interface.
- Hawkes and GARCH never see positions. By M1 Proposition 4 they can fit past tails but not
  how tails shift with the liquidation map; the RQ3 tables test exactly that.
- The aggregate borrower is the ablation M1 Proposition 4 speaks to: its liquidation map is
  one atom, so it liquidates all or nothing.

Validation (`tests/test_baselines.py`): Hawkes recovers mu, the branching ratio and beta
from its own simulation; GARCH recovers a, b and nu from its own simulation; RSSM and
transformer train, their loss falls, rollouts are finite; the ABM calibrates and rolls out.

Evaluation protocol shared with the world model (`wmcredit/eval/`): CRPS and NLL on window
outcomes, Hill index, CVaR at 99%, upper-tail KS and jump frequency on cascade sizes, with
cascades defined as liquidation clusters separated by a quiet gap fixed in advance (6 steps).
Simulators are compared both generating their own prices and conditioned on the realised
exogenous innovations; the aggregate sequence models always generate their own series.
