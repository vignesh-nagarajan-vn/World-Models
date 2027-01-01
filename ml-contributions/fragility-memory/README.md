# Fragility memory: experiments

**Proposal, 2027-01-01. Not agreed by the authors. Every number is a candidate until an author checks it.**

A recurrent layer whose hidden state is a population of unseen agents, sorted by how far each is from failing. Theory: [`math-derivations/fragility-memory.md`](../../math-derivations/fragility-memory.md). Paper draft: [`paper/fragility-memory/`](../../paper/fragility-memory/README.md).

## Results of the second version: the sealed stress test on 2026

Every model gets the price path of the next hour and nothing else of it. Fitted on 2025, scored once on all of 2026. Share of Poisson deviance explained in hours with a price move of more than 4%. One is perfect.

| Falls over 4% | 58 contracts of the fit | 50 new crypto contracts | 123 stocks, indices, commodities, currencies |
| --- | --- | --- | --- |
| Ours, trained on calm hours | **0.51** | **0.45** | 0.31 |
| Ours, trained on all hours | 0.50 | 0.44 | **0.36** |
| Best rival, trained on calm hours | 0.30 (First Passage Attention) | 0.28 (First Passage Attention) | 0.21 (GRU) |
| Best rival, trained on all hours | 0.46 (GRU) | 0.40 (GRU) | 0.36 (boosted trees) |
| Gap, ours calm to best calm rival | 0.21 [0.13, 0.34] | 0.17 [0.06, 0.34] | 0.10 [0.02, 0.19] |
| Gap, ours calm to best of all rivals | 0.06 [0.01, 0.11] | 0.05 [-0.01, 0.13] | -0.05 [-0.11, 0.01] |

| Rises over 4% | Contracts of the fit | New crypto | Other assets |
| --- | --- | --- | --- |
| Ours, trained on calm hours | 0.29 | 0.33 | **0.28** |
| Best of all rivals | 0.26 (GRU) | **0.35** (GRU) | 0.06 (boosted trees) |
| Gap | 0.03 [-0.07, 0.13] | -0.03 [-0.10, 0.06] | 0.23 [0.15, 0.30] |

**8 of 13 frozen predictions held, the primary one among them.** What carries the result is the memory: redrawing the crowd at every step cuts the score in falls from 0.51 to 0.22.

### What failed or is weak

- **Rises in crypto.** No clear lead over a GRU trained on all hours (H4, H7 failed).
- **One month of training.** Ours 0.36, best rival 0.16, gap 0.20 [-0.02, 0.58]. The interval includes zero, and ours does not match rivals with seven months (H10, H11 failed).
- **The correction step** was predicted to change nothing. It adds 0.04 (H13 failed).
- **A second exchange, nothing refitted** (`protocol_transfer.json`): both predictions failed. Every sequence rival predicts 5 to 53 times too much there, ours 1.4 to 6 times. With totals set right, ours scores 0.51 and 0.78 in falls, the best rival 0.57 and 0.72.
- **Twelve-hour paths.** 0.58 against 0.56 for the GRU in falls. In rises the GRU is ahead.
- **The hidden crowd is not the real one.** A four-day price move follows the real crowd better.
- **Group C needed a repair after scoring.** The first record of xyz:ARM has no open interest, and every neural model then gave no number. The contract is left out for all models. With it repaired, scores move by at most 0.015 (`hidden_repair.py`).

Intervals resample days. For the twelve-hour paths they resample blocks of twelve days, because of how the script groups them. Of the 61 contracts of the fit, 58 still trade in 2026.

## The first version

> Its results below **do not measure a stress test**: hours are scored by adding up predictions of about five minutes each, and every sequence model sees the liquidations earlier in the same hour. With the running hour hidden, its lead is gone in test 1 (0.55 against 0.60) and small in test 2 (0.79 against 0.77).

### Short-range forecasts

Share of Poisson deviance explained in hours with a price fall of more than 4%. One is perfect.

| | Test 1, June to October 2024 | Test 2, March to June 2024 |
| --- | --- | --- |
| Ours, trained on calm hours | **0.70** | **0.87** |
| Best of eight rivals, trained on all hours | 0.65 (state-space) | 0.81 (First Passage Attention) |
| Best of eight rivals, trained on calm hours | 0.56 (transformer) | 0.74 (First Passage Attention) |
| Gap to the best rival, either mode | 0.06 [0.04, 0.15] | 0.06 [0.03, 0.13] |
| New contracts: ours, calm | **0.59** | **0.85** |
| New contracts: best rival | 0.44 | 0.64 |
| New contracts: gap | 0.16 [0.00, 0.24] | 0.21 [0.09, 0.47] |

Of 11 predictions for the first tests, 6 held. Of 4 for the second, 3 held. They are in `protocol.json` and `protocol_hole.json`.

#### What failed or is weak

- **On-chain.** We predicted the lowest error in dollars at risk for falls of 20% and 30%. Ours has 1.25 and 1.14, the best rival 0.75 and 0.71. An empty map scores 1.
- **Level in a crash.** First Passage Attention, trained on calm hours, gets the total of large falls about as right as ours. Our lead is in which contract and when.
- **Erasing those who failed does not help** in any test. On the exchange only about 7% of the crossed crowd is liquidated.
- **Few crashes.** Three days hold 81% and 89% of the liquidations in hours with a fall of more than 4%.
- **New contracts, first test.** The interval touches zero. With 20,000 resamples its lower end is slightly negative, so the prediction counts as not met.
- **The first test as frozen** includes one wrong hour per contract. There ours scores 0.20 and the best rival 0.01, with an interval from -5.11 to 0.85.

## The two tests, and the hole

1. `protocol.json` was committed before any test file was built. Each run was made once. A run that was killed by a time limit was repeated unchanged.
2. The exchange's archive has no open interest from 2024-03-04 to 2024-06-08. We found this after the first scores. `protocol_amendment.json` says what changed: the validation window of `trees.py`, and a second score without the hours after a hole. `freeze.py check` therefore lists `trees.py` as changed.
3. `protocol_hole.json` is the **second test**, inside the hole, with open interest filled from the sister market. It was frozen after some first-test scores were known, before its data were built. It says that no liquidation in the hole had been looked at. That is not exact: we had counted the orders of 7 to 9 June.
4. Written after scoring, and marked as such: `rescore.py`, `trees_more.py`, `after_checks.py`, all figures, and two more seeds for the attention rivals.

## Files

| File | What it does |
| --- | --- |
| `core.py` | The layer, its loss and its optimizer (JAX) |
| `fetch.py`, `perp_data.py`, `hole_data.py` | Binance's public coin-margined dump: liquidation orders from June 2023 to October 2024, prices, open interest |
| `perp.py`, `rivals.py`, `trees.py` | Train one model on calm hours or on all hours and score it. Rivals: GRU, state-space model, transformer, First Passage Attention, Preisach relays, no memory, boosted trees, log-linear |
| `unseen.py`, `hole_test.py`, `trees_more.py` | The same fitted models on contracts nobody trained on, and on the second test |
| `chain_data.py`, `chain.py`, `chain_score.py` | MakerDAO and Liquity: infer the hidden liquidation map from daily totals, compare it with the true one in dollars |
| `leak_check.py`, `calm_range.py` | No model may see the step it predicts. How much of a crash lies inside the calm range |
| `stress.py`, `stress_table.py` | The saved models scored again with the running hour hidden, and its intervals (`results/hidden/scores.json`). This is the fair stress test, and it replaces the claims above |
| `hl_extract.py`, `hl_steps.py`, `hl_census.py` | Hyperliquid, a second exchange whose record names the trader of every fill: complete liquidations, model steps, and the real crowd by distance from entry. Development on 2025, sealed test on 2026 |
| `hidden.py`, `hidden_attn.py`, `hidden_trees.py` | **Second version, the stress-test layer**, and its rivals. All are trained and scored with the running hour hidden. `leak_check_raw.py` changes raw data inside a hidden hour and checks every model. It replaces `leak_check_hidden.py`, which missed a leak |
| `hidden_apply.py`, `hidden_score.py`, `hidden_tables.py`, `hidden_test.sh` | Apply fitted models to new files, scores with intervals, tables, and the list of every test run |
| `protocol_hidden.json`, `hidden_settings.json`, `freeze_hidden.py`, `contracts_*.txt` | The sealed test on 2026, frozen before any 2026 file was built. `hidden_settings.json` also lists what development showed, failures included. `protocol_hidden_amendment.json` (`amend_hidden.py`): volume of the hidden hour leaked into every sequence model, fixed before any 2026 score. `protocol_transfer.json`: rules for a check on a second exchange |
| `hidden_parts.py`, `hidden_predictions.py`, `hidden_figs.py`, `hidden_history.py` | Step files in batches, the outcome of each frozen prediction, the figure, and the first version rescored |
| `hidden_repair.py`, `hidden_after.py`, `hidden_after_tables.py`, `hidden_pack.py` | Written after the scores: the missing value of group C, checks by day, quarter, contract and level, their tables, and packed predictions |
| `hidden_crowd.py` | The hidden crowd against real positions (`results/hl/crowd_check.json`). It fails: a plain four-day price move follows the real crowd better |
| `summarize.py`, `rescore.py`, `hole_score.py` | Scores and intervals: first test as frozen, first test corrected, second test |
| `after_checks.py` | Checks added after scoring: resampling, offsets, start date, listing days, extra seeds |
| `paper_tables.py`, `figs.py` | Every number, table and figure of the draft |
| `protocol.json`, `protocol_amendment.json`, `protocol_hole.json`, `freeze.py`, `queue_test.py` | The frozen protocols, their check, the test runs |
| `results/sealed2026/` | The sealed test: scores, packed predictions (hours with moves over 4%), our fitted numbers, and the second exchange |
| `results/` | First version: packed predictions (hours with moves over 2%), scores, and our fitted parameters. `pack.py` makes them, and they give the same scores |

## Rebuild the tables

```bash
cd ml-contributions/fragility-memory && R=results/sealed2026 && O=../../paper/fragility-memory && python3 hidden_tables.py $R/main.json $R/short.json $R/long.json $R/ablation.json $O && python3 hidden_predictions.py $R/main.json $R/short.json $R/long.json $R/ablation.json $O && python3 hidden_after_tables.py $R/after.json $R/second_exchange.json $R/group_C_all124.json $O
```

Scores from the packed predictions:

```bash
cd ml-contributions/fragility-memory && python3 hidden_pack.py unpack results/sealed2026/predictions /tmp/sealed && python3 hidden_score.py /tmp/sealed/main /tmp/sealed/main.json A=A0,A1 B=B0,B1 C=C0d,C1
```

## Do not quote

Development scores, synthetic checks, and the frozen first-test scores without the note on the wrong hour.
