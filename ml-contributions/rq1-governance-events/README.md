# RQ1 governance-event count

The count of real, timestamped risk-parameter changes that RQ1 can use as held-out interventions. It answers the methodology's largest risk: whether there are enough clean events to test interventional validity.

**Verdict: RQ1 is viable on volume.** There are 85 clean governance proposals with large collateral-parameter changes, across 98 assets. Whether each one has a measurable outcome is a separate question and is not checked yet (see [Next step](#next-step)).

Data run: Ethereum mainnet, 2020-01-01 to 2026-10-16 (block 26,221,339). Pulled from Blockscout's keyless logs API on 2026-10-18. The analysis was re-run from the saved raw logs on 2026-10-22 and reproduced the CSV byte for byte.

## Results

| Tier | Rows | Transactions | Proposals | Assets |
|---|---|---|---|---|
| All non-initial parameter changes | 3,303 | 1,138 | n/a | n/a |
| Large: LTV or liquidation threshold moved at least 2 pp | 525 | 114 | 101 (+13 unlinked tx) | 105 |
| **Clean**: large, outside every crisis window, isolated | **455** | **93** | **85 (+8 unlinked tx)** | **98** |

A transaction often changes many assets at once (median 1 row, maximum 80), so the unit of intervention is the proposal, not the row.

**Clean transactions by protocol.** Aave v2: 33. Compound v2: 30. Aave v3 Core: 21. Compound v3: 11. Aave v3 Prime: 0. These sum to 95 because two transactions changed two protocols at once (Aave proposal 277, Compound #295).

**Clean rows by year.** 2020: 4. 2021: 77. 2022: 51. 2023: 150. 2024: 117. 2025: 38. 2026: 18.

**Changes near crises (within 30 days).** Black Thursday: 0. Terra: 18 large. FTX: 13 large. USDC depeg: 3 large. These 34 large rows are excluded from the clean tier.

Full tables by protocol, parameter class and year are in [`out/summary.txt`](out/summary.txt). Every row is in [`out/risk_parameter_changes.csv`](out/risk_parameter_changes.csv).

## What this means for RQ1

- **Usable levers.** Collateral parameters, reserve factors, caps and rate models vary. Close factor never changed on any covered protocol, and Compound v2's liquidation incentive never changed, so neither can be a held-out intervention.
- **Black Thursday.** No parameter changes fall in its window, so it cannot test RQ1. It remains a valid RQ2 crisis holdout.
- **Scope.** Aave v2 and Compound v2 hold 63 of the 93 clean transactions, run 2020 to 2024, and are almost entirely voted governance. They are the natural first targets for the exact protocol layer, with Aave v3 and Compound v3 as an out-of-sample test.
- **Shift after 2025.** Most Aave v3 changes since 2025 are not tied to a governance vote (about 19% linked in 2025), so voted-governance events thin out in recent years.
- **Timing and confounding.** Most large changes follow risk-vendor recommendations (Gauntlet, Chaos Labs) posted on the forum days or weeks earlier. The treatment time for anticipation is the announcement, not the on-chain execution. Announcement dates are not collected yet.
- **Splits.** Split train and test by proposal or by time, so that assets changed by one proposal never straddle the split.

## Definitions

| Term | Rule |
|---|---|
| Change | A parameter event whose new value differs from the previous one, excluding values set at listing (within 7 days of the asset's listing) |
| Parameter classes | LTV, liquidation threshold, liquidation bonus, close factor, reserve factor, interest rate model, supply cap, borrow cap. E-mode category rows are excluded from the headline counts |
| Large | LTV or liquidation threshold, previous value above 0, moved by at least 2 percentage points. Compound v2's collateral factor counts as LTV; it acts as both LTV and liquidation threshold |
| Crisis window | Within 30 days either side of Black Thursday (2020-03-12), Terra (2022-05-09), FTX (2022-11-08) or the USDC depeg (2023-03-11) |
| Isolated | No other transaction changed the same asset on the same protocol within 7 days |
| Governance-linked | The change executed in the same transaction as a governance vote execution (Aave governance v2, Aave v3 payloads controller, Compound Governor Alpha or Bravo) |

## Coverage

| Protocol | Contract | Address |
|---|---|---|
| Aave v2 main | LendingPoolConfigurator | `0x311Bb771e4F8952E6Da169b425E7e92d6Ac45756` |
| Aave v2 AMM | LendingPoolConfigurator | `0x23A875eDe3F1030138701683e42E9b16A7F87768` |
| Aave v3 Core | PoolConfigurator | `0x64b761D848206f447Fe2dd461b0c635Ec39EbB27` |
| Aave v3 Prime (Lido) | PoolConfigurator | `0x342631c6CeFC9cfbf97b2fe4aa242A236e1fd517` |
| Compound v2 | Comptroller, and each cToken | `0x3d9819210A31b4961b30EF54bE2aeD79B9c9Cd3B` |
| Compound v3 | Configurator | `0x316f9708bB98af7dA9c68C1C3b5e79039cD336E3` |

Governance executions come from Aave governance v2 (`0xEC568fffba86c094cf06b22134B23074DFE2252c`), the Aave v3 payloads controller (`0xdAbad81aF85554E9ae636395611C58F7eC1aAEc5`), and Compound Governor Bravo (`0xc0Da02939E1441F497fd74F78cE7Decb17B66529`) and Alpha (`0xc0dA01a04C3f3E0be433606045bB7017A7323E38`).

## Gaps

- **Compound v2 reserve factor and rate model are partial.** Reserve-factor logs cover 11 of 20 cTokens and rate-model logs 2 of 20, because Blockscout's rate limits stopped the fetch. Those counts are lower bounds. The collateral-parameter counts, which drive the clean tier, are complete.
- **Not covered.** Aave v1, Aave v3 EtherFi and Horizon, Compound v3 on other chains, and other chains generally. The interest-rate values behind Aave v2 strategy-contract swaps are not decoded.
- **Verification.** Compound proposals #39 and #218, Aave proposal 137 and the Aave CVX listing (proposal 80) match forum and governance sources. Compound #153 and #103 have no independent source yet. A check against a public Ethereum node failed here on TLS.

## Files

| Path | Contents |
|---|---|
| `out/risk_parameter_changes.csv` | One row per parameter change, with old and new values, flags for large, crisis, isolated and clean, and the linked proposal |
| `out/summary.txt`, `out/extras.txt` | Count tables, crisis-window detail, and top assets |
| `raw/` | Raw event logs from Blockscout, one JSON file per contract and event |
| `ext/` | Asset symbol lookups: Aave address book files (MIT) and Compound's `networks/mainnet.json` |
| `scripts/` | `fetch*.py` pull logs, `decode.py` turns logs into changes, `analyze.py` adds flags and writes the CSV, `summary.py` and `extras.py` print the tables |

## Reproduce

The analysis runs from `raw/` in seconds. Run it from `scripts/`, with `SP` pointing at this folder:

```bash
cd ml-contributions/rq1-governance-events/scripts
SP="$(cd .. && pwd -W)" python analyze.py
SP="$(cd .. && pwd -W)" python summary.py > ../out/summary.txt
```

`pwd -W` gives a Windows path in Git Bash; use `pwd` elsewhere. The scripts need `requests` and `pycryptodome`.

Re-fetching is slow. Blockscout's keyless API rate-limits hard, so `lib.py` waits 9 seconds per call, and `fetch3.py` and `fetch4.py` sleep up to an hour to let penalties expire. `fetch4.py` resumes the missing cToken logs, since cached files are skipped.

## Next step

Check that the clean interventions have measurable outcomes before building the model. For 10 to 15 clean proposals, reconstruct borrow volume, liquidations and the health-factor distribution 30 days before and after, and compare each effect with ordinary day-to-day noise. Collect forum or Snapshot announcement dates for the same sample. If the effects sit inside the noise, RQ1 needs reframing.
