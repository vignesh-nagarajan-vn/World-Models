# Sizes of borrower actions: net daily flows against the single recorded action

Held-out addresses before 2022, outside crisis windows. Each cell gives the share of acting positions that end the day with a health factor under 1.05, then the 10% quantile of the change in log health factor net of prices.

## aave_v2

| Action | Debt from | Rows | Days with several kinds | Real | Single action (to v4) | Net flows (v6 groups and limit) |
| --- | --- | --- | --- | --- | --- | --- |
| all | $0 | 25184 | 40% | 1.6%, -0.28 | 1.1%, -0.29 | 0.8%, -0.27 |
| all | $1,000,000 | 2897 | 51% | 1.9%, -0.15 | 3.0%, -0.17 | 1.0%, -0.15 |
| top up | $0 | 8768 | 47% | 1.7%, -0.15 | 0.1%, +0.03 | 0.8%, -0.13 |
| top up | $1,000,000 | 832 | 58% | 3.4%, -0.10 | 0.1%, +0.00 | 1.7%, -0.09 |
| repay | $0 | 5578 | 24% | 0.3%, +0.02 | 0.1%, +0.08 | 0.1%, +0.05 |
| repay | $1,000,000 | 646 | 40% | 0.2%, +0.00 | 0.0%, +0.04 | 0.0%, +0.00 |
| borrow | $0 | 7129 | 30% | 2.6%, -0.51 | 0.6%, -0.44 | 1.4%, -0.49 |
| borrow | $1,000,000 | 808 | 37% | 0.1%, -0.26 | 0.2%, -0.26 | 0.2%, -0.28 |
| withdraw | $0 | 3709 | 69% | 1.6%, -0.22 | 5.6%, -0.73 | 1.0%, -0.23 |
| withdraw | $1,000,000 | 611 | 71% | 4.3%, -0.16 | 13.6%, -0.34 | 2.3%, -0.15 |

## compound_v2

| Action | Debt from | Rows | Days with several kinds | Real | Single action (to v4) | Net flows (v6 groups and limit) |
| --- | --- | --- | --- | --- | --- | --- |
| all | $0 | 31760 | 51% | 5.0%, -0.26 | 13.6%, -0.40 | 5.6%, -0.27 |
| all | $1,000,000 | 3952 | 59% | 22.6%, -0.10 | 22.2%, -0.14 | 22.4%, -0.11 |
| top up | $0 | 9842 | 57% | 9.2%, -0.14 | 4.5%, +0.01 | 9.9%, -0.14 |
| top up | $1,000,000 | 1538 | 61% | 38.7%, -0.04 | 23.3%, +0.00 | 39.2%, -0.03 |
| repay | $0 | 4993 | 27% | 1.0%, +0.02 | 0.4%, +0.05 | 1.1%, +0.02 |
| repay | $1,000,000 | 509 | 43% | 4.9%, +0.00 | 2.0%, +0.01 | 4.9%, +0.00 |
| borrow | $0 | 8284 | 34% | 2.7%, -0.51 | 3.0%, -0.45 | 3.3%, -0.51 |
| borrow | $1,000,000 | 810 | 36% | 3.0%, -0.22 | 5.2%, -0.23 | 3.8%, -0.25 |
| withdraw | $0 | 8641 | 74% | 4.9%, -0.19 | 41.6%, -0.78 | 5.4%, -0.20 |
| withdraw | $1,000,000 | 1095 | 81% | 22.8%, -0.09 | 42.6%, -0.31 | 20.7%, -0.12 |
