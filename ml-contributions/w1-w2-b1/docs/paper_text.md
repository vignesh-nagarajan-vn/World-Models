# Draft paper text for W1, W2 and B1

Written to the page budget in `ml-contributions/README.md`: one sentence plus an appendix
for W1, about 1.25 pages for the model section (W2), and baseline rows in every table (B1).
Citations use the repo's #n numbering and the novelty-boundary references. No result from
the synthetic experiments is quoted as a paper result.

## Model section (about 1.25 pages)

**Three layers.** The world model is a simulator with three layers. The *protocol layer*
re-implements the lending contracts of Aave v2 and Compound v2: health factors,
interest-rate curves, liquidation eligibility, close factors and bonuses, with the
contracts' integer arithmetic, so that it reproduces every on-chain liquidation given the
same balances and prices (Appendix A). It has no learned parameters. The *agent layer*
holds learned policies for borrowers, liquidators and arbitrageurs. Each policy observes
the market only through the quantities z the protocol computes for that agent (health
factor, rates, bonus, headroom) and the prices, so governance parameters reach agents only
through z; this is the policy invariance that RQ1 tests rather than assumes. The *exogenous
interface* is a learned gate that decides which external inputs (centralized-exchange
returns and volatility, gas, stablecoin pegs) each agent type and the price process may read.

**Borrowers.** Each address has a latent type k in {1, ..., K}. A type-k policy maps
(z, gated x) to a distribution over {do nothing, top up, repay, borrow more, withdraw} and
a Beta distribution over the size of the chosen action as a fraction of the relevant
balance. Types are learned by EM on per-address action sequences: the E-step gives each
address a posterior over types from all of its actions, the M-step fits the policies by
weighted maximum likelihood. The posterior is a behavioural segmentation of the user base
that we report but never supervise.

**Liquidators.** A liquidator who repays debt d of an eligible position receives
d(1 + b)/p of collateral, sells it on the DEX and earns the proceeds minus d, gas and a
margin. We model participation as a logistic function of this profit, with the sale size at
the point where the DEX marginal price equals p/(1 + b) and capped by the close factor, so
capacity is limited by DEX liquidity (#10). Only the cost parameters (gas units, margin,
slope) are fitted, by logistic regression on eligible position-blocks. REFLEX (#15) found
that response models anchored to market structure stay stable where free-form ones fail.

**Arbitrageurs.** The DEX price is endogenous: forced sales move it, and an arbitrageur
closes a learned fraction of the gap to the centralized-exchange price when the gap exceeds
the round-trip cost. Its offsetting trade on the centralized exchange is the channel by
which forced selling reaches the oracle, with a fitted permanent-impact coefficient. This
is what gives the simulator a price-impact map phi with an explicit Lipschitz constant
(Appendix B), the quantity our cascade theory takes as given.

**Exogenous interface.** The price process is a heteroskedastic Gaussian whose volatility
reads the gated inputs. The gate is one sigmoid per (consumer, input), trained jointly with
all consumers across several pre-crisis regimes with an L1 penalty on open gates and a
variance-of-risk penalty across regimes (Krueger et al., 2021). The "dense" and "none"
arms of RQ2 fix the gate open or closed and share everything else. The theory for why
sparse causal inputs should transfer is known (Peters et al., 2016; Rojas-Carulla et al.,
2018; Christiansen et al., 2022); RQ2 contributes evidence.

**Training and counterfactuals.** Borrower types and the liquidator are fitted on
per-address and per-position-block likelihoods; the arbitrageur and the price process,
and the gates they read, are fitted on the per-block gap, trade and return series. No
loss touches liquidation volumes, cascade sizes or tails. Counterfactual rollouts hold the
realised exogenous innovations fixed and keep the model's endogenous feedback (forced
sales, arbitrage, impact), which is the common-random-numbers conditioning of our RQ1
estimands. Training uses the exact rules: every fitted parameter sees exact eligibility
and exact z, and no gradient passes through the protocol layer. A smoothed threshold with
an explicit tolerance is available for a differentiable-rollout objective (Appendix B),
which this paper does not use.

## W1 sentence for the main text

The protocol layer is an integer-exact re-implementation of the Aave v2 and Compound v2
contracts, validated by replaying the full history and matching every on-chain liquidation
(Appendix A); exact simulators of this kind exist (Spadea and Seneviratne, 2026), so we
treat it as infrastructure.

## Appendix A: exact protocol layer

A.1 Scope. For Aave v2: the lending pool's deposit, withdraw, borrow (stable and variable),
repay, collateral toggling and flash-loan premium; reserve indices (linear supply interest,
cubic-binomial compounded borrow interest), treasury minting; the default interest-rate
strategy; account data (collateral, debt, average LTV and liquidation threshold, health
factor); and the liquidation call with its close factor (50%), bonus and collateral cap.
For Compound v2: cToken interest accrual, exchange rates, borrow balances, mint, redeem,
borrow, repay, liquidation and seize (with the protocol seize share); the Comptroller's
account liquidity, borrow caps, close factor and liquidation incentive; the WhitePaper and
JumpRate (v1, v2) models. Arithmetic follows the libraries' rounding (half-up in Aave's
WadRayMath and PercentageMath, truncation in Compound's Exponential).

A.2 Validation. Every library function is checked against an independent rational
reference with the documented rounding; the engines against hand-computed vectors and
invariants; and the whole against a replay in which each on-chain liquidation is tested for
eligibility (health factor below one, or shortfall), close-factor compliance and the exact
seized amount, with Compound's accrual events checked as well. [Insert the real-history
replay statistics once D1 delivers the event streams: number of liquidations replayed,
match rate, and the explanation of every mismatch.]

A.3 Parameters. Governance changes are applied at their execution block from the event set
of Section X. Rate-strategy constants are read from the strategy contracts. The protocol
seize share is applied from each market's upgrade block.

## Appendix B: smoothing tolerance and price impact

B.1 The liquidation indicator 1[log HF < 0] can be replaced by sigmoid(-log HF / h) when
an objective needs gradients through eligibility; the fits reported here do not. For
outcomes that are weighted sums over positions, the error is at most the weight within
distance d of the threshold, halved, plus the total weight times sigmoid(-d / h); with a
density bound rho near the threshold this is at most rho h (1 + log(W / rho h)). For a map
with density at most rho the forced-sale curve's sup error is at most rho h log 2, which is
attained, so when L_phi rho < 1 Theorem 1 puts the smoothed cascade within
L_phi rho h log 2 / (1 - L_phi rho) of the exact one. A discrete book has no density: each
atom keeps the sup error at half its mass or more for every h, so the smoothed map is the
model's, not the book's. Statements and proofs: math-derivations/model-layer-guarantees.md.

B.2 On a constant-product pool with collateral reserve X and fee f, selling v moves the
log price by log(X + v) + log(X + (1 - f) v) - 2 log X, a concave function with Lipschitz
constant (2 - f)/X. The arbitrage trade that closes a log gap g costs about
g (1 - f) X / (2 - f) of collateral, which is sold on the exchange with permanent impact psi
per unit of flow (collateral over the fitted reserve X0); since the exchange move narrows
the gap, the resolved exchange move is k g / (1 + k) with k = psi (1 - f) X / ((2 - f) X0).
The map phi that enters eligibility therefore has L_phi = psi (1 - f) / (X0 (1 + k)),
independent of how fast arbitrage closes the gap; an arbitrage threshold tau adds a shock
error of at most k tau / (1 + k). The liquidator's optimal sale is
(sqrt(X Y (1 - f)(1 + b)/p) - X)/(1 - f), capped by the close factor.

## Baseline paragraph (experiments section)

We compare against six baselines trained on the same data with the same tuning budget: a
DreamerV3-style recurrent world model (#2) and a transformer world model, both on the
aggregate protocol state with the exogenous inputs and parameters as conditioning; a
hand-coded agent-based simulator in the style of Kao et al. (#13) that shares our exact
protocol layer but uses rule-based agents calibrated on training moments; a marked Hawkes
process on liquidation events and a GARCH-t model with an aggregate liquidation response,
both aggregate tail models; and an ablation that replaces the agent layer with a single
aggregate borrower. The sequence models use hurdle decoders for the zero-inflated
liquidation series, without which Gaussian decoders in log space sample implausible volumes.

## Table rows

Every results table carries the rows: world model (sparse), world model (dense), world
model (none), RSSM, transformer, ABM, Hawkes, GARCH, aggregate borrower; RQ1 and RQ3 tables
omit Hawkes and GARCH where the outcome is not a liquidation statistic.
