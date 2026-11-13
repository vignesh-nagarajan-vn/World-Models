# World-Models, layer 2: W1, W2, B1

The next layer of work for the World-Models paper (ICML 2027 main track), built on the
repository's methodology, math derivations and RQ1 event count, without changing the
repository. It delivers the three tracker items that were "Not started":

| Item | What it is | Where |
|---|---|---|
| **W1** Exact protocol layer | Integer-exact Aave v2 and Compound v2 rules, a float fast path, the smoothed threshold with its tolerance, a governance-parameter schedule from the repo's CSV, and a history-replay harness that checks every on-chain liquidation | `wmcredit/protocol/`, `docs/W1_protocol_layer.md` |
| **W2** Learned layers | Latent-type borrower policy (EM), profit-gated liquidator with fitted costs, DEX-CEX arbitrageur, heteroskedastic price process, sparse exogenous gate with sparsity and invariance penalties, joint trainer, composed world model with M2's counterfactual estimators and M1's cascade objects | `wmcredit/agents/`, `wmcredit/world_model.py`, `docs/W2_learned_layers.md` |
| **B1** Baselines | DreamerV3-style RSSM, transformer world model, hand-coded ABM (Kao et al. style), marked Hawkes, GARCH(1,1)-t with an aggregate liquidation response, single-aggregate-borrower ablation; shared metrics (CRPS, NLL, Hill, CVaR, upper-tail KS, jump frequency) and cascade clustering | `wmcredit/baselines/`, `wmcredit/eval/`, `docs/B1_baselines.md` |

Also included: an independent verification of every result in M1 and M2
(`VERIFICATION.md`), the M3 statements W1 relies on (now reviewed in `math-derivations/model-layer-guarantees.md`),
the data schemas D1 must deliver (`docs/data_schema.md`), draft paper text for the model
section, the W1 sentence, two appendices and the baseline paragraph (`docs/paper_text.md`),
a synthetic ground-truth world for end-to-end validation, a test suite, and an end-to-end
experiment that runs the RQ1, RQ2 and RQ3 protocols on the synthetic world
(`experiments/run_smoke.py`, results in `experiments/results/`).

## Status, honestly

- W1 is complete as code and validated against hand-computed contract arithmetic and
  engine-generated histories. **The replay of real mainnet history has not been run**:
  no chain-data host was reachable from the session that built this, and data access is
  the open D1 decision in the tracker. The harness and the exact field list are ready.
- W2 and B1 are complete as code and validated on the synthetic world: the learned layers
  recover the true types, costs, impact and causal inputs; the baselines recover their own
  parameters and run through the same evaluation. **Nothing here is a paper result**; the
  numbers in `experiments/results/` test the pipeline and the estimators.
- The package went through an adversarial review (five reviewers, every finding handed to
  a sceptic): 37 confirmed findings were fixed, 11 were refuted. The list is in
  `VERIFICATION.md`, section 4.
- The experiment follows the paper's protocols (held-out governance change with
  composition and behavioural split and placebo p-values; held-out crisis with the three
  exogenous-interface arms; cascade tails with the M1 error check), so the real-data
  experiments E1 to E3 are a matter of swapping the data in.

## What the full synthetic run shows (`experiments/results/results.md`)

300 addresses, two calm training regimes of 1500 hourly steps, a held-out crisis, a held-out
governance change, 26 minutes on 4 CPU cores. Numbers are pipeline validation on a world
whose truth is known, not paper results.

| Protocol | Result |
|---|---|
| W2 recovery | Latent types recovered exactly in all three arms (accuracy 1.000); liquidator slope 0.078 to 0.079 (true 0.080), gas units 434k to 535k (true 450k); price volatility 0.0118 to 0.0121 (true 0.012), impact -0.53 to -0.62 (true -0.50); the sparse gate keeps gas for borrowers and the vol index for prices and drops every spurious input |
| RQ2, held-out crisis | Price likelihood: sparse -1.94 and dense -1.99 against none +2.61 (none cannot see the vol index). Rollout CRPS on liquidated volume: dense 2.8e4, sparse 5.6e4, none 3.0e5, transformer 2.4e5, RSSM 4.4e5, aggregate ablations 4.9e5 to 5.5e5, ABM 5.7e5. On this synthetic world dense is not worse than sparse: the spurious inputs are too weak to hurt an unconstrained model. Whether sparsity helps on real crises is the empirical question RQ2 asks, and nothing here prejudges it |
| RQ1, governance change | Composition estimates agree with the truth within Monte Carlo error (truth -4.9e3 against 2.1e3 +/- 7.6e3, 4.9e3 +/- 5.9e3, -1.4e3 +/- 4.8e3). Without a true behaviour change the placebo p-values are 0.71 to 0.86 (no false rejection); with one, the behavioural estimates are -7.9e4 and -6.2e4 against a truth of -6.9e4 and the p-values reach the smallest value six placebos allow (0.14) |
| RQ3, cascade tails | Against 207 realised cascades (Hill 1.25, bootstrap 0.99 to 2.13): the world model matches the tail best (dense Hill 1.25, KS 0.13; sparse 1.55, KS 0.20), Hawkes is next (1.71, KS 0.25), GARCH, RSSM and the transformer are off (KS 0.40 to 0.45), and both aggregate-book ablations fail the way M1 Proposition 4 predicts (one atom, jump frequency 1.0). The hand-coded ABM has no exogenous interface, so with its own constant-volatility prices it produces no crisis cascades at all; conditioned on the realised innovations it gets 76 cascades with KS 0.50 |
| M1 check | On 108 (map error, shock) cases the Corollary 1 bound holds (max error over bound 0.69) and the error correlates with eta / (1 - lambda) at 0.55 |

The quick configuration (`--quick`) under-trains the types (150 addresses, 6 EM rounds) and
is only a pipeline check.

## Layout

```
wmcredit/
  protocol/   fixedpoint.py aave_v2.py compound_v2.py fast.py smooth.py params.py replay.py
  agents/     features.py borrower.py liquidator.py arbitrageur.py price_process.py exogate.py train.py
  sim/        amm.py exogenous.py simulator.py
  baselines/  common.py rssm.py transformer_wm.py abm.py hawkes.py garch.py aggregate_borrower.py
  eval/       metrics.py cascades.py
  data/       synthetic_history.py (replay validation) synthetic_world.py (W2/B1 validation)
  world_model.py
tests/        pytest suite (W1 exactness and replay, W2 recovery, B1 recovery, metrics)
experiments/  run_smoke.py and results/
docs/         W1, W2, B1, M3, data schema, paper text
VERIFICATION.md
```

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                       # about 15 minutes on 4 cores; the smoothing check is the slow one
python experiments/run_smoke.py --quick    # about 6 minutes, pipeline check only
python experiments/run_smoke.py            # the full-size run behind experiments/results/, about 26 minutes
python experiments/scan_gate.py            # gate penalty selection on a held-out pre-crisis regime
```

Python 3.11+ with numpy, scipy, pandas and torch (CPU is enough). On Windows Git Bash,
set `PYTHONIOENCODING=utf-8` or call `sys.stdout.reconfigure(encoding="utf-8")` as the
repo's CLAUDE.md notes.

## How this maps onto the paper

- Model section (1.25 pages): `docs/paper_text.md`, from the implemented W2.
- W1 sentence and Appendix A: `docs/paper_text.md`; appendix statistics wait for D1.
- Appendix B (M3): `math-derivations/model-layer-guarantees.md`.
- Baseline rows: every table produced by `experiments/run_smoke.py` already carries them.
- Novelty: nothing here claims new mathematics or a new result; the two M3 statements are
  labelled elementary and the gate's theory is cited, following the repo's rules.

## What to do next, in order

1. Decide D1 data access (archive node, Dune, The Graph or BigQuery), export the event
   streams in `docs/data_schema.md`, run `Replayer` on Aave v2 and Compound v2, and record
   the match rate and every mismatch in Appendix A.
2. G1 outcome check on 10 to 15 clean proposals with the replayed state, before E1.
3. Build the per-address datasets from the replayed state, fit W2 per protocol with
   hyperparameters chosen on pre-crisis held-out likelihood, and run E1 to E3 with the
   runner's protocol.
