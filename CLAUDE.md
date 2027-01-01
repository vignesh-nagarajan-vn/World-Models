# CLAUDE.md

Orientation for agents working in World-Models. Read this before making changes.
**Last verified: 2026-12-22.**

## What this project is

A research repository for one paper, targeting the ICML main track: world models for credit, using on-chain (DeFi) lending as the testbed. The authors are Vignesh Nagarajan and Shriraghav Ashok. The repo is public on GitHub (`vignesh-nagarajan-vn/World-Models`; Vignesh decided on 2026-12-22 to leave it public). The repo holds the literature review, the chosen methodology, the math derivations, the RQ1 governance-event count, and the model code (`wmcredit`). Real chain data arrived on 2026-11-22: every Aave v2 and Compound v2 log from 2019 to 2024, extracted keylessly from AWS Open Data. The exact protocol layer replays it (W1 done). G1 has run per position on both protocols, the Compound run under a protocol frozen in advance, and real cascade tails, position snapshots and the composition effect at each event are measured. Exchange prices and depth entered D1 on 2026-12-06 (`d1-data-pipeline/EXCHANGE_PRICES.md`). All four learned layers are fitted to real data (`w1-w2-b1/docs/W2_real_fit.md`, 2026-11-29 and 2026-12-06), with three recorded fallbacks: the price impact is pinned to the Kyle bound, the Compound v2 liquidator uses the Aave v2 costs, and the arbitrage dead zone is the pool fee. E1 to E3 and the baselines ran on real data on 2026-12-06, E3 and the ablations over five seeds on 2026-12-14, and E2 over five seeds, the sequence-baseline tails and two sensitivities (type redraw, the June 2022 window) on 2026-12-20, all with gas before London imputed from block congestion (archived in `w1-w2-b1/experiments/results/archive_2026-12-06_imputed_gas/`). The paid gas series replaced the imputation on 2026-12-20 (protocol revision v4, archived in `archive_2026-12-20_v4_single_action/`), and on 2026-12-21 the size of a simulated borrower action was corrected (revision v5, hashes bc9a9ab66425f946 for the real sections and a2cf6713111648c9 with the ablation section). The v5 cause was found on the test windows, and the paper says so. E1 also had a missing borrower reset between rollouts, fixed and rerun the same day (the earlier output is in `archive_2026-12-21_v5_utilization/real_e1/before_reset_fix/`). The first one-month forecast test then showed the learned borrowers losing to borrowers who never act; the cause was found on 2021 data (`w1-w2-b1/docs/M1_borrower_diagnosis.md`) and fixed as revision v6 the same day (pool utilization, the Compound v2 rate curve, size groups, the limit check, a size calibration; hashes b9db82fef96e4efa and fb51522d6902ccc3). The real-data folders hold the v6 runs, the v5 runs are in `archive_2026-12-21_v5_utilization/`, and the paper quotes v6. Vignesh checked the paper's v5 numbers on 2026-12-21; the numbers v6 changed were compared with their files by Claude on 2026-12-22 at Vignesh's request and are `[CHECKED: ...]` too (`paper/README.md` lists what changed). The authors agreed on 2026-11-23 to lead with RQ3; the abstract, introduction, Section 5 and conclusion follow it, the methodology and the bold RQ sentences do not yet. Every paper section and appendix is drafted in `paper/`, with checked real-data numbers written `[CHECKED: candidate ..., file; author check]` and any new one `[TBD: candidate ...]`, and `paper/latex/main.pdf` is the ICML build (8-page main text).

A 4-page theory version of the paper (M1 to M3 only, no experiments) is in a separate public repo, `vignesh-nagarajan-vn/AAAI-FinFM`, for the non-archival FinFM workshop at AAAI 2027. Edit that repo through the GitHub API only; keep no local clone of it.

The framing is fixed: world models for systems whose rules are known code and whose agents are strategic. The model has three layers: an exact re-implementation of the protocol rules, learned policies for borrowers, liquidators, and arbitrageurs, and a sparse learned interface for external factors. Pitch every contribution as general ML, with DeFi as the fully observable testbed. A pure DeFi framing reads as a finance application to ICML reviewers.

The paper must be novel and honest about it. The first analysis (2026-10-18) proposed four theorems, and a novelty check found three were already known in whole or in large part. Since then, every claim goes through the novelty rules in [`methodology/README.md`](methodology/README.md#rules-for-future-work) before it is written down as a contribution.

## Vocabulary

| Term | Meaning |
| --- | --- |
| **RQ1, RQ2, RQ3** | The three research questions in [`README.md`](README.md): interventional validity, robustness under regime shift, tail dynamics from agent structure |
| **Exact protocol layer** | Contract logic re-implemented with no learned parameters. Infrastructure, not a contribution, since exact Aave simulators already exist |
| **z** | Quantities the protocol computes for an agent (health factor, rates, liquidation bonus). Agent policies see the market only through z and prices |
| **Policy invariance** | The assumption that agents depend on governance parameters only through z |
| **Composition effect** | Part of an intervention's effect explained by the known rules moving agents to new z, with behavior fixed |
| **Behavioral effect** | The rest: agents changing how they respond. Our measurement of the Lucas critique |
| **Liquidation map (μ)** | Collateral that positions would force-sell, as a measure over their liquidation drops. The RQ3 state variable |
| **λ, λ̄** | Local branching ratio of a cascade (price impact times forced selling per unit move), and its bound on the interval the cascade can reach |
| **Novelty boundary** | A prior result the paper must cite and must not claim. Listed in two synced tables (see Conventions) |
| **#n** | Paper n of the 15 selected papers in `vignesh-literature` |
| **Governance event** | A timestamped risk-parameter change on Aave or Compound, used as a held-out intervention in RQ1 |

## Architecture map

```
README.md                 overview, RQs (with method notes), Repo Roadmap diagram
CLAUDE.md                 this file
methodology/README.md     stable plan: design per RQ, theory plan, novelty-boundary table,
                          corrections log, rules for future work, scope and risks
literature-review/
  vignesh-literature/
    README.md             field summary, gaps, the 15 selected papers, novelty-boundary references
    writeup.md            one entry per selected paper and its tie to the RQs
    references.bib        15 selected entries, then 33 novelty-boundary entries
    papers/               PDFs of the 15, named NN_firstauthor-year-shortname.pdf; local only, git-ignored since 2026-12-22
  shriraghav-literature/  Shriraghav's review, empty (.gitkeep)
ml-contributions/
  README.md                tracker: ICML bar, page budget, work items, status, links
  d1-data-pipeline/        AWS_SOURCE.md, scripts/aws_extract.py (the keyless log extract, with a side output
                           for governance and DEX logs), scripts/aws_blocks.py (base fee per block),
                           scripts/aws_gas_prices.py (price paid per transaction per day, for gas before London), and
                           EXCHANGE_PRICES.md with scripts/exchange_prices.py (Binance public dump and Coinbase
                           candles: hourly and daily prices, Kyle's lambda per asset-day for L_phi);
                           README.md and scripts/bq_logs.py (BigQuery route, drafted, not run)
  rq1-governance-events/   on-chain count of risk-parameter changes for RQ1: README with results,
                           CSV, raw Blockscout logs, fetch and analysis scripts, and the G1 pilot
                           (outcomes_llama.py, out/outcome_check.*), announcement dates (out/announcements.csv)
  backward-error-bench/    PROPOSAL (2026-12-31): tests of backward-error.md. Synthetic books, network contagion, and month-ahead forecasts on
                           MakerDAO and Liquity v1 under protocol.json (frozen and run once, 2026-12-31: exact rules beat learned rivals, its prototype
                           learned agents, not the wmcredit ones, lose to frozen ones). explore.py is post hoc. README says what not to quote
  shock-matching/          SUPERSEDED PROPOSAL (2027-01-01), not agreed by the authors: a loss that divides a rollout's error by its sensitivity to the shock.
                           train.py (six synthetic systems), discrete.py (exact cascades), certificate.py (intervals across regimes), epidemic.py,
                           onchain.py. protocol.json was frozen and committed before the test runs, each run once; summarize.py makes every number
  fragility-memory/        PROPOSAL (2027-01-01), not agreed by the authors: a recurrent layer whose state is a conserved population over distance
                           to failure. Second version: hidden.py (layer, GRU, state-space), hidden_attn.py, hidden_trees.py, all trained and scored with the
                           running hour hidden on Hyperliquid (hl_*.py). protocol_hidden.json was frozen before the 2026 files existed, amended (a leak) before any
                           model touched them, and run once by hidden_test.sh: 8 of 13 predictions held, results/sealed2026/ holds scores and packed predictions. protocol_transfer.json
                           (second exchange) failed. hidden_repair.py and hidden_after.py are post hoc. First version (core.py, perp.py, unseen.py, chain.py,
                           protocol.json, protocol_hole.json) measured an easier task and is superseded. README: results, failures, what not to quote
  w1-w2-b1/                Shriraghav's model build for W1, W2, B1: README with status
    wmcredit/              Python package: protocol/ (exact Aave v2, Compound v2, replay, and
                           aave_chain.py, compound_chain.py rebuilding state from mainnet logs),
                           agents/, sim/, baselines/, eval/ (incl. both position panels, position_snapshots.py, action_panel.py
                           and exchange_depth.py for L_phi from Kyle's lambda), data/ (synthetic worlds, log decoders, rpc_logs.py,
                           aws_logs.py, d1_spec.py, and real_world.py: the collapsed real-data world and the fitted-layer adapters),
                           world_model.py
    tests/                 pytest suite (997 tests, 4 to 17 minutes), cross-checked against cascade_checks.py
    experiments/           run_smoke.py runs RQ1 to RQ3 on the synthetic world; run_multiseed, run_ablations, run_rq1_checks,
                           run_m1_learned, run_m3_learned and run_fairness add seeds, ablations and checks;
                           run_p2_dead_zone and run_s1_scaling revise two M3 predictions; d1_confirm_topics
                           checks decoder topic hashes; run_w1_real_replay, run_g1_* and the 2026-11-23 scripts listed
                           in the package README run on real data; run_w2_*_real fit the learned layers, run_real_e1/e2/e3
                           and run_real_ablations run the experiments on real data (real_common.py shared, run_real_pipeline.sh the chain);
                           aggregate_real_e2_seeds and aggregate_real_e3_seeds pool seeds; run_real_e3_seq_tails and run_real_e3_types
                           add the sequence-baseline tails and the type-redraw sensitivity; run_w2_sizes_real fits and checks the action sizes, run_w2_calibration_real the v6 size calibration, diagnose_borrowers_2021/ holds the scripts behind v6, check_real_e3_defence
                           asks whether borrowers the simulator liquidates defended themselves, check_real_e3_same_liquidator compares the world model with the ABM under one liquidator, run_real_m1_forecast tests the cascade theory on one-month forecasts (fixed in m1_forecast_protocol.json), check_lambda_precascade and plot_lambda_timeline make Figure 3; run_real_e3_refits refits the agents on resampled addresses (refit_protocol.json), check_real_e3_windows splits Table 1 by test state, check_real_m1_null scores the forecast test against predicting no cascade, run_rq1_rule_learner_sets is the third rule learner (rule_learner_sets_protocol.json); check_gas_imputation scores the archived
                           congestion imputation against the paid gas series; check_real_e3_exposure puts cascade counts on matched exposure
                           (pooled counts cover six rollouts, the realised count one history) and check_real_e1_power gives E1's p-value floor; results/ holds the output, with the imputed-gas runs
                           under results/archive_2026-12-06_imputed_gas/
    docs/                  W1, W2, B1, M3 notes, real replay, G1 notes, data schema, methods, draft model text
    VERIFICATION.md        independent re-check of M1 and M2, and the review log for this package
math-derivations/
  README.md                 tracker: the 3 derivations the paper needs, page budget, status, links
  cascade-amplification.md  cascade error results (Lemma 1 to Theorem 8), predictions, search log
  cascade_checks.py         numerical checks for every result in that file (numpy)
  intervention-evaluation.md  RQ1 estimands, overlap diagnostic, placebo test (all cited technique)
  intervention_checks.py      numerical checks for that file (numpy, about 10 seconds)
  model-layer-guarantees.md   M3: smoothing tolerance (S1 to S5), price impact from pool and arbitrage (P1 to P4)
  model_layer_checks.py       numerical checks for that file (numpy, about 10 seconds)
  backward-error.md           PROPOSAL (2026-12-31), not agreed by the authors: one-step error as a shock error, average-error bound,
                              certificate, smooth-model floor. arXiv searched 2026-12-31: main statement not found, every tool in it classical
  backward_error_checks.py    numerical checks for that file (numpy, seconds)
  shock-matching.md           PROPOSAL (2027-01-01), not agreed by the authors: the shock loss, nine theorems, limits, novelty log
  shock_matching_checks.py    numerical checks for that file (numpy, under a minute)
  fragility-memory.md         PROPOSAL (2027-01-01), not agreed by the authors: theory of the fragility-memory layer, calm-to-crash bound, novelty log
  fragility_memory_checks.py  numerical checks for that file, and the layer against a simulated crowd (numpy, jax, seconds)
  lean/                       Lean 4 proofs: BackwardError (Theorems A to F), ShockMatching and FragilityMemory; README maps names to theorems and gives the status
paper/
  README.md               section plan with pages, sources, status; placeholder and citation rules
  0-abstract.md, 1-introduction.md, 2-related-work.md, 3-model.md, 4-theory.md, 5-experiments.md, 6-conclusion.md
                          every section, drafted; a new real-data number stays [TBD: candidate ...] until an author checks it, then [CHECKED: ...]
  appendix-A-protocol-layer.md, appendix-B-model-layer.md, appendix-C-proofs.md, appendix-D-data.md,
  appendix-E-protocols.md, appendix-F-additional-results.md   the six appendices
  latex/                  ICML build made from the Markdown by md2tex.py; never edit latex/sections/*.tex. paper_only.bib holds
                          the citations that are not in references.bib. icml2027.sty and .bst are the official files; main.pdf is committed,
                          and main-check.tex builds it with every unchecked number in red
  supplement/             build_supplement.py makes the anonymized supplement.zip (not tracked) from git-tracked files and README.supplement.md:
                          strips names, numbers the wallets, drops liquidation hashes, and stops if any is left; --checked for the submission build
  submission-options.md   decisions on title, contribution type, statements, license and reviewer, with the options and dates (2026-12-22)
  proposal-rq3-lead.md    proposed RQ3-first reframing, draft introduction and novelty log (2026-11-23)
  proposal-backward-error.md  proposed reframing around backward-error.md: system architecture, paper changes, mock-review fixes, schedule (2026-12-31)
  fragility-memory/           PROPOSED separate paper (2027-01-01), ICML-style draft in LaTeX on the fragility-memory layer, with the sealed 2026 results.
                              Sentences with results are in claims.tex; tab_*.tex, numbers_hidden.tex and fig_calm.* are generated by
                              ml-contributions/fragility-memory (hidden_tables.py, hidden_predictions.py, hidden_after_tables.py, hidden_figs.py)
  shock-matching/             SUPERSEDED draft (2027-01-01) on the shock loss; its PDF is first-batch only and stamped, the .tex does not build
```

## Authoritative sources

| Path | Status | Notes |
| --- | --- | --- |
| `methodology/README.md` | **Source of truth for the design** | When asked about "the plan" or "the method", this is it. It is a stable plan, not a todo list: no status, dates, or open items. Change it only when the design changes, and ask first |
| `README.md` RQ bullets | **Authors' wording** | The bold RQ sentences are the authors' own text. Add method notes beneath them; do not rewrite the questions without asking |
| `vignesh-literature/` | **Curated and verified** | Changes must keep the balance rules below |
| `shriraghav-literature/` | **Shriraghav's space** | Do not add files unless asked |
| `math-derivations/README.md` | **Tracker for all math work** | Three derivations sized to about 1.5 of the 8 main-text pages. Update a row's status and links when it is done. Add a row only if it fits the budget |
| `paper/README.md` | **Tracker for the paper draft** | Sections, page budget, status. Results sentences stay `[TBD: ...]` until real-data experiments run |
| `ml-contributions/README.md` | **Tracker for all ML work** | Nine work items sized to the ICML page budget. Update a row's status and links when it is done. Add a row only if it fits the budget |
| `ml-contributions/` | **Model, data, and experiment work** | One folder per work item, each with a README, except W1, W2, and B1, which share `w1-w2-b1/`. New work must follow the novelty rules. `rq1-governance-events/README.md` is the source for RQ1 event counts. Numbers in `w1-w2-b1/experiments/` are synthetic pipeline checks; never quote them as paper results. The real-data result folders (w1_real, g1_positions, d1_aws, d1_gas, d1_prices, dex_panel, real_cascades, real_maps, composition, position_snapshots, action_panel, w2_real, real_e1, real_e2, real_e3, real_e3_seed0 to real_e3_seed4, real_e3_seeds, rq1_rule_learner, rq1_rule_learner_sets, real_e3_windows, real_e3_refits, real_ablations, real_e2_seed0 to real_e2_seed4, real_e2_seeds, real_e2_extra, real_e3_seq_tails, real_e3_types, real_m1_forecast, and the two archive_* folders, which hold the runs those folders replace) are the exception, and still need an author's check before entering the paper |

## Conventions

**Novelty discipline.** Before adding any claim to `ml-contributions/`, `math-derivations/`, or the paper:
- Check it against the novelty-boundary tables first.
- Search at least three phrasings across ML, economics, finance, and physics. Most prior art found so far came from outside ML.
- Record the search date and the closest paper.
- Claim the narrowest true statement, and pair every theorem with the experiment it predicts.

**Known results we cite but do not claim.**
- Identification under invariant mechanisms, and the simulation-lemma χ² bound.
- Sparse or causal inputs beating dense or no inputs under shift.
- Fire-sale fixed points and jumps.
- Lipschitz Gaussian models having light tails.
- The contraction perturbation bound, and Granovetter's point that threshold distributions, not aggregates, decide cascades.
- The 1/(1−λ) shock multiplier and its matrix form (Brunnermeier and Pedersen; Greenwood, Landier, and Thesmar).
- Placebo inference (Abadie, Diamond, and Hainmueller), classifier density ratios (Bickel et al.), and the mechanical and behavioral split of a policy effect (Saez, Slemrod, and Giertz).

The one candidate new result is cascade error amplification near criticality, proved in `math-derivations/cascade-amplification.md` and searched on 2026-10-22. Claim it only as a package (map error as shock error, the 1/(1−λ) slope, sharpness, breach shocks, tails, the threshold identity), not as new mathematics.

**Two corrections that must not regress.**
- Garcia Seuma (2026, arXiv:2608.03616) measured a first-order jump in cross-asset correlation, not in the price drop, and studied crypto perpetual futures, not lending.
- Richens and Everitt (#5) prove only one direction: robust agents must have learned causal models. Never claim the converse.

**Citations.**
- Verify every reference's title, authors, and venue against the arXiv API or the publisher before it enters `references.bib`.
- Every BibTeX entry uses the same fields in the same order: author, title, venue, year, note, url.
- The selected 15 are balanced: 3 world models, 4 causality, 5 DeFi lending, 3 simulation; at most one paper per research group; REFLEX (#15, the authors' own work, ICAIF 2026) cited once. The paper also cites the authors' Herd Immunity preprint (arXiv:2612.15545, at Vignesh's request, 2026-12-21) from `paper/latex/paper_only.bib`; it is not one of the 15. Adding or swapping a selected paper means rebalancing and updating the counts in the lit-review README.
- Novelty-boundary references are cited by arXiv link only. Do not store PDFs for them.

**Keep in sync.**
- RQ wording: `README.md`, the RQ summary at the top of `vignesh-literature/README.md`, and the RQ sections of `methodology/README.md`.
- Novelty: the boundary table in `vignesh-literature/README.md` and `references.bib`. Design-level boundaries also go in `methodology/README.md`; math-level ones go in the derivation file's Novelty section instead.
- Structure: the Repo Roadmap diagram in `README.md` and this file's architecture map, whenever folders change.

**Writing style.** No em dashes. Start on the claim, one hedge per sentence at most, and bullets under about 40 words. Run the prose-guard linter on edited Markdown. "Robust", "utilization", and financial "leverage" are technical terms here and stay.

**Git.**
- Commit and push only when asked.
- Commits are authored by the user and carry **no Claude co-author or attribution line**. This is a standing instruction from the user and overrides any default attribution guidance.
- Use short to moderate commit messages, and one or two commits per request unless told otherwise.
- `git fetch` before pushing: the user also commits outside this checkout (the target-venue commit arrived on origin first).

**PDFs.** The repo is public and the PDFs are copyrighted. `papers/` is git-ignored and exists only in local copies: never commit or redistribute the files. They were tracked until 2026-12-22 and are still in the git history.

## Commands

There is no build step. Three scripts check the math derivations, two reproduce the RQ1 event count and outcome pilot, and the model package has a test suite and a synthetic experiment. These are the commands sessions have used.

```bash
# Verify arXiv metadata (title, authors, date, journal_ref, comment) for a list of IDs
curl -sSL "https://export.arxiv.org/api/query?id_list=2608.16155,2301.04104&max_results=50" -o meta.xml

# Check every result in math-derivations/cascade-amplification.md (about 1.5 minutes, exits nonzero on failure)
python math-derivations/cascade_checks.py

# Check every result in math-derivations/intervention-evaluation.md (about 10 seconds)
python math-derivations/intervention_checks.py

# Check every result in math-derivations/model-layer-guarantees.md (about 10 seconds)
python math-derivations/model_layer_checks.py

# Rebuild the RQ1 event CSV and summary from the saved raw logs (seconds; re-fetching takes hours)
cd ml-contributions/rq1-governance-events/scripts && SP="$(cd .. && pwd -W)" python analyze.py && SP="$(cd .. && pwd -W)" python summary.py > ../out/summary.txt

# G1 pilot: supply around the clean Aave v2 events from the saved DefiLlama copy (seconds; --protocol aave_v3_core for v3, --refresh re-downloads)
cd ml-contributions/rq1-governance-events/scripts && SP="$(cd .. && pwd -W)" python outcomes_llama.py

# D1 log extract from AWS Open Data (dry run prints sizes; the full pass reads 658 GB, about 3 hours on this machine's link)
python ml-contributions/d1-data-pipeline/scripts/aws_extract.py --out DIR --side-out DIR2 --start 2019-05-07 --end 2024-12-31

# W1 replay on the extract (about 15 minutes, no network), and G1 per position from the saved panel (seconds)
cd ml-contributions/w1-w2-b1 && python experiments/run_w1_real_replay.py --logs DIR
cd ml-contributions/w1-w2-b1 && python experiments/run_g1_positions.py --window 7 --curve crisis

# Figure 3 and the pre-cascade comparison (seconds); the action sizes with their held-out check, and the size calibration every rollout needs
cd ml-contributions/w1-w2-b1 && python experiments/plot_lambda_timeline.py && python experiments/check_lambda_precascade.py
cd ml-contributions/w1-w2-b1 && python experiments/run_w2_sizes_real.py --actions ACT_DIR && python experiments/run_w2_calibration_real.py --actions ACT_DIR --protocol aave_v2

# W2 on real data: per-address action panel (about 16 minutes, both protocols), then the borrower K sweep (about 25) and liquidator costs (a minute)
cd ml-contributions/w1-w2-b1 && python experiments/run_action_panel.py --logs DIR --out ACT_DIR
cd ml-contributions/w1-w2-b1 && python experiments/run_w2_borrower_real.py --actions ACT_DIR && python experiments/run_w2_liquidator_real.py --actions ACT_DIR

# One-month forecast test of the cascade theory (six shards, about 15 minutes three at a time; then --merge), and the same-liquidator comparison (seconds)
cd ml-contributions/w1-w2-b1 && python experiments/run_real_m1_forecast.py --snapshots SNAP_DIR --actions ACT_DIR --protocol aave_v2 --shard 0/3
cd ml-contributions/w1-w2-b1 && python experiments/run_real_m1_forecast.py --merge && python experiments/check_real_e3_same_liquidator.py

# 2026-12-22 checks: test states (3 minutes), the no-cascade null (seconds), agent refits (fits about 2 hours, rollouts about 2 hours, both protocols side by side)
cd ml-contributions/w1-w2-b1/experiments && python check_real_e3_windows.py --render && python check_real_m1_null.py
cd ml-contributions/w1-w2-b1/experiments && python run_real_e3_refits.py --stage roll --protocol aave_v2 --refits frozen 0 1 2 --actions ACT_DIR --work WORK_DIR --snapshots SNAP_DIR --prices results/d1_prices

# Gas prices per day from the AWS transactions table (two columns per day, about 13 minutes for 2019 to 2024, per-day cache in CACHE)
python ml-contributions/d1-data-pipeline/scripts/aws_gas_prices.py --out CACHE --start 2019-05-07 --end 2024-12-31

# E2 over seeds (about a minute each), then the pooled table; --extra-crisis NAME=DATE adds a sensitivity window
cd ml-contributions/w1-w2-b1 && python experiments/run_real_e2.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR --seed 1 --out experiments/results/real_e2_seed1
cd ml-contributions/w1-w2-b1 && python experiments/aggregate_real_e2_seeds.py

# Sequence-baseline tails (about 25 minutes per seed) and the type-draw sensitivity (about 10 minutes per protocol and seed)
cd ml-contributions/w1-w2-b1 && python experiments/run_real_e3_seq_tails.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR --seed 0 && python experiments/run_real_e3_seq_tails.py --aggregate
cd ml-contributions/w1-w2-b1 && python experiments/run_real_e3_types.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR

# Exchange prices into D1 (Binance monthly dumps and Coinbase candles, about 40 minutes the first time; cached afterwards)
python ml-contributions/d1-data-pipeline/scripts/exchange_prices.py --out PRICES_DIR --start 2020-11-01 --end 2024-12-31

# The whole real-data chain after the extract: STAGE=a (DEX panels, snapshots, action panel, W2 fits), STAGE=fits (action panel and fits only),
# STAGE=b (arbitrageur and price process, real maps with exchange depth, E3, E2, E1). Hours; writes experiments/results/{w2_real,real_e1,real_e2,real_e3}
cd ml-contributions/w1-w2-b1 && EXTRACT=DIR PRICES=PRICES_DIR STAGE=all bash experiments/run_real_pipeline.sh

# Real-data ablation grid, one protocol per process (25 to 40 minutes each, two side by side with WM_THREADS=7), then merge the tables
cd ml-contributions/w1-w2-b1 && python experiments/run_real_ablations.py --snapshots SNAP_DIR --prices experiments/results/d1_prices --actions ACT_DIR --protocol aave_v2
cd ml-contributions/w1-w2-b1 && python experiments/run_real_ablations.py --render


# Model package tests (numpy, scipy, pandas, torch; about 4 minutes on this machine, longer on Shriraghav's)
cd ml-contributions/w1-w2-b1 && python -m pytest -q

# Synthetic end-to-end run of the RQ1 to RQ3 protocols (--quick about 6 minutes; full run about 26)
cd ml-contributions/w1-w2-b1 && python experiments/run_smoke.py --quick

# Build the paper PDF from the Markdown (about a minute)
python paper/latex/md2tex.py && cd paper/latex && latexmk -pdf main.tex

# Build the anonymized supplement (about a minute); --checked is the submission build, --dry writes nothing
python paper/supplement/build_supplement.py --checked

# Extract PDF text to check a quoted number or claim
pdftotext literature-review/vignesh-literature/papers/09_qin-2021-empirical-defi-liquidations.pdf - | grep -i "807"
```

The prose linter is `prose_lint.py` in the prose-guard skill (`--fail-on medium <files>`). Check this file's own references with the agent-contract skill's `verify_claude_md.py`.

## Gotchas

- **Windows shell.** Git Bash on Windows. Python prints with cp1252 by default, so non-ASCII author names crash `print`; call `sys.stdout.reconfigure(encoding='utf-8')` first. `PYTHONIOENCODING` is ignored under `python -I`.
- **Quoting.** Long heredocs with mixed quotes and backslashes (BibTeX accents) broke in bash. Write the script to the scratchpad and run it instead.
- **Downloads.** Put downloaded files in a fresh scratch folder, run Python on them with `-I`, and check the first bytes are `%PDF-` before trusting them.
- **Blocked sources.** `gauntlet.xyz` fails TLS verification; do not bypass it. The Kao et al. PDF comes from https://scfab.github.io/2020/FAB2020_p5.pdf. The BIS link https://www.bis.org/publ/work1062.pdf returns an HTML landing page; the real PDF is at https://www.bis.org/publications/working-paper-1062-systemic-fragility-decentralised-markets.pdf.
- **Blockscout and public nodes.** Blockscout's keyless API rate-limits hard (penalties up to an hour), and on 2026-11-19 its topic-filtered `getLogs` returned no logs for queries that have them. Public Ethereum RPC nodes (publicnode, llamarpc, drpc and others) failed the TLS handshake from this machine; do not bypass it.
- **Flashbots RPC.** `https://rpc.flashbots.net` serves keyless `eth_getLogs` over at most 2,000 blocks, with timestamps. Only recent blocks are reliable; many backends answer "pruned history" even for 2024. Two processes at once trigger HTTP 429, so run one, through `ml-contributions/w1-w2-b1/wmcredit/data/rpc_logs.py`.
- **AWS Open Data.** `https://aws-public-blockchain.s3.us-east-2.amazonaws.com/v1.0/eth/logs/date=YYYY-MM-DD/` serves ethereum-etl tables keylessly, one Parquet file per day (150 to 530 MB), read whole. Needs `pyarrow`; the link here caps near 60 MB/s. The extract and snapshots sit outside the repo in `C:/Users/nrvig/Projects/wm-d1-extract/`.
- **DefiLlama.** `https://api.llama.fi/protocol/aave-v2` is keyless and gives daily tokens held and borrowed per asset since 2020-11-29. Aave v2 is no longer in its yields API.
- **Replays start on 2019-05-07.** The Aave oracle needs Chainlink's access grants and answers logged before Aave v2 launched; a replay from 2020-11-30 leaves most feeds without a price.
- **Compound v2 has no prices from 2024-09-17.** Its last oracle logs nothing, so later snapshots hold positions with no priced borrower. Filter on `borrowers > 0`: the 2024-10-28 rule change was counted as exposing nobody until 2026-12-22.
- **Heredocs and stdin.** `python - <<'EOF' ... < /dev/null` runs nothing, because the redirect replaces the heredoc. A bare `cat > file` with no input blocks until the tool times out.
- **Line endings.** LF to CRLF warnings on commit are expected and harmless.
- **Open items.**
  - The decisions list in `ml-contributions/README.md` is current. The three fit fallbacks, the learned liquidator, the frozen type draw and the validation pick in Table 1 were settled on 2026-12-22: all stay, with no rerun. New real-data results still need an author's check before they enter the paper.
  - Protocol revision v6 (2026-12-21) is current. `WM_IMPUTED_GAS=1` and `--gas-price-csv ""` still rebuild the oldest archive. v5 and v6 need action panels with net flows: `ACT_DIR` is the extract's `actions_v3/`, not `actions_v2/`.
  - `run_real_e3.py --seq-from DIR` copies the RSSM and transformer rows from an earlier run of the same seed. They never read the simulator, and RSSM training is not bit-reproducible across thread counts, so the v5 and v6 runs reuse the v4 rows that `real_e3_seq_tails` was made from.
  - `PRICES_DIR` can be the repo's `experiments/results/d1_prices` (daily.csv.gz, depth_daily.csv.gz) for E1, E3, the ablations and the checks. E2's price likelihoods need `hourly.parquet`, which is not on this machine (checked 2026-12-21): rebuild it with `exchange_prices.py`, or copy the likelihoods with `run_real_e2.py --price-nll-from OLD/e2.json`, since they never read the simulator.
  - E1's frozen overlap rule counts positions that closed during a rollout, so it admits 7 of 55 events under v6. The `active` field of each event in `e1.json` repeats it on live positions, post hoc; there 4 of 15 Aave v2 and 0 of 12 Compound v2 events are detected, about what chance gives over both.
  - E1 needs yearly refits (`borrower_*_beforeYYYY.pt` and their `calib_*.npz`) of whichever arm E3 seed 0 selects. An arm without them makes E1 skip that protocol's events and still exit cleanly, so check `skipped` in `e1.json`.
  - ICML 2027 dates and rules were read on 2026-12-22: abstract January 14, paper and supplement January 22 (AoE), fee January 28. The author list freezes and a reciprocal reviewer is named on January 14; `paper/submission-options.md` has the rules, links and options. The title, contribution type (General), licenses, impact statement and reviewer exemption were decided on 2026-12-22. The AI disclosure is still open: it must stay complete, and both authors confirm it.
  - The supplement build includes git-tracked files only, so commit new scripts and results before running it.
