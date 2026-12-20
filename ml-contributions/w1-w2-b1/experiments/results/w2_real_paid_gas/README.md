# W2 fits under the paid gas series (sensitivity, 2026-12-20)

The frozen fits of 2026-12-06 live in `../w2_real` and impute gas before London (2021-08-05) from block congestion. This folder refits the layers that read gas with the price paid per transaction per day (`../d1_gas/gas_price_daily.csv`) filling the pre-London days instead. It is a sensitivity, outside the frozen protocol; the rollouts of the paper use `../w2_real`.

Only the files that differ from `../w2_real` are committed here:

- `arbitrageur.pt`, `arbitrageur_daily.pt`, `w2_arb_price_real.{json,md}`: `run_w2_arb_price_real.py --gas-price-csv ../d1_gas/gas_price_daily.csv --out .`
- `price_process_*.pt`, `price_process_daily_*.pt`: the same run (none, dense and sparse gates)
- `w2_liquidator_real.{json,md}`: `run_w2_liquidator_real.py --out .` with the sensitivity rows (paid gas, fixed gas units), 12 rows

The borrower checkpoints are identical to the frozen ones and are not duplicated. To use this folder as `--w2` for `run_real_e2.py` or `run_real_e3.py`, copy them in first:

```bash
cp -n ../w2_real/borrower_*.pt ../w2_real/w2_borrower_real*.json ../w2_real/w2_borrower_real*.md .
```

and set `WM_PAID_GAS=1` so the daily exogenous features read the paid series too. `docs/W2_real_fit.md` records what changes.
