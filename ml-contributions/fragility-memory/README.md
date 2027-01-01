# Fragility memory: experiments

**Proposal, 2027-01-01. Not agreed by the authors.** A world model whose hidden state is a population of unseen agents, sorted by how far each is from failing. Theory: [`math-derivations/fragility-memory.md`](../../math-derivations/fragility-memory.md).

**Status: development only.** The test periods have not been opened. The protocol is committed before they are.

## Files

| File | What it does |
| --- | --- |
| `core.py` | The layer, its loss and its optimizer (JAX) |
| `fetch.py`, `perp_data.py` | Binance's public coin-margined dump: every liquidation order from June 2023 to October 2024, prices, open interest |
| `perp.py` | The liquidation benchmark. Trains one model on calm hours or on all hours, scores it on large moves |
| `rivals.py`, `trees.py` | GRU, state-space model, transformer, First Passage Attention, Preisach relays, a memoryless network, gradient boosting, log-linear regression. Same inputs |
| `unseen.py` | The same trained models on contracts nobody trained on |
| `chain_data.py`, `chain.py` | MakerDAO and Liquity: infer the hidden liquidation map from daily totals, compare it with the true one |
| `leak_check.py` | No model may see the step it predicts |
| `calm_range.py` | How much of a crash lies inside the calm training range |
| `chain_score.py` | The on-chain benchmark in dollars: how much debt a given fall would liquidate |
| `summarize.py` | Scores, day-block intervals, comparisons |
| `protocol.json`, `freeze.py`, `queue_test.py` | The frozen protocol, its check, the test runs |
