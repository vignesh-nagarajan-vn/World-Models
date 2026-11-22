"""Daily per-position outcomes of the Aave v2 market, read off the replayed
chain state (`protocol/aave_chain.py`). This is the outcome data the G1 check
waits for: health factors and liquidations per position, per collateral asset
and for the whole market, where the 2026-11-19 pilot had aggregate supply only.

`PositionPanel` hooks into `aave_chain.replay`. For each UTC day it takes one
snapshot of every position as of the day's last second (balances and prices
as the day's last log left them, interest accrued to that second) and writes

  one market row (asset "ALL")
      debt and collateral value in ETH, utilization, number of borrowers,
      health-factor quantiles over solvent borrowers, the share of their debt
      in positions with a health factor under 1.1, bad debt, and the day's flows
  one row per reserve
      tokens supplied and borrowed, the oracle price, the risk parameters,
      the tokens posted as collateral by borrowers, the debt those tokens
      back (each borrower's debt split over their collateral assets by
      value), how much of the collateral sits in positions with a health
      factor under 1.0, 1.05 and 1.1, health-factor quantiles over the
      borrowers who post it, and the day's flows

Health factors here are floats computed from the exact scaled balances,
indices and oracle prices. They are for distribution statistics, not for the
wei-exact liquidation check, which uses the engine's integers.

Three position statistics are written, because they answer different things:
  hf_*        the health factor, collateral value times liquidation threshold
              over debt, of solvent borrowers. It contains the threshold, so a
              threshold change moves it on the day by definition, with nobody
              acting.
  cr_*        collateral value over debt with no threshold weight, of the same
              borrowers. It moves only when positions or prices do.
  hf_q05_all  the health factor over every priced borrower, bad debt included.

Stable-rate debt is written twice per reserve. `borrowed_stable` is the sum
of what the users owe, each balance compounding at its own rate; it is what
the health factors use. `stable_token_supply` is the stable debt token's own
total supply, which compounds at the average rate and which the token sets to
zero when a repayment trips its rounding guard. The second can sit well below
the first. It is what the contract's rate strategy and any outside reader of
total supplies see, so it is the figure to set against outside data.

Conventions, fixed before any outcome around a governance event was computed:
  - a borrower is an address whose debt is worth at least `dust_eth` (0.01 ETH);
  - a health factor above `hf_cap` (10) counts as `hf_cap`;
  - a position with debt and no price for one of its assets is left out of
    that day's statistics and counted in `n_unpriced`; one that has flagged as
    collateral, or owes, a reserve the chain module does not support (AMPL)
    is counted in `n_unsupported`;
  - a position whose collateral is worth less than its debt is bad debt. No
    rule of the protocol moves it any more, and by 2023 such positions are
    more than 5% of the addresses with debt, enough to pin a 5% health-factor
    quantile at zero. They are left out of the health-factor, collateral and
    debt-backed statistics and reported in `n_insolvent` and
    `insolvent_debt_eth`. `total_debt_eth` and `utilization` keep them, as the
    protocol does.
"""
from __future__ import annotations

import datetime as _dt
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from ..protocol.aave_chain import ADDR, DATA, T1, T2, T3, TS, USD_KEY, AaveChainState, _a, _w
from ..protocol.fixedpoint import RAY, compounded_interest

MARKET_COLUMNS = ["date", "asset", "total_debt_eth", "solvent_debt_eth", "insolvent_debt_eth", "total_collateral_eth", "total_supply_eth",
                  "utilization", "n_borrowers", "n_insolvent", "n_unpriced", "n_unsupported", "hf_q05", "hf_q25", "hf_q50",
                  "cr_q05", "cr_q25", "cr_q50", "hf_q05_all", "debt_share_hf_below_1_1", "eth_usd"]
FLOW_COLUMNS = ["deposit", "withdraw", "borrow", "repay", "liq_collateral", "liq_debt", "n_liq_collateral", "n_liq_debt", "flashloan",
                "n_deposit", "n_withdraw", "n_borrow", "n_repay"]
ASSET_COLUMNS = ["date", "asset", "supplied", "borrowed_variable", "borrowed_stable", "stable_token_supply", "price_eth", "ltv_bps", "lt_bps",
                 "bonus_bps",
                 "n_collateral_borrowers", "collateral_in_use", "debt_backed_eth", "collateral_hf_below_1", "collateral_hf_below_1_05",
                 "collateral_hf_below_1_1", "hf_q05", "hf_q25", "hf_q50", "cr_q05", "cr_q25", "cr_q50", "hf_q05_all"]


def _day(ts: int) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).date().isoformat()


def _day_end(date: str) -> int:
    """Timestamp of the last second of a UTC day."""
    d = _dt.datetime.fromisoformat(date).replace(tzinfo=_dt.timezone.utc)
    return int(d.timestamp()) + 86_399


class PositionPanel:
    def __init__(self, state: AaveChainState, dust_eth: float = 0.01, hf_cap: float = 10.0, start: Optional[str] = None):
        self.state = state
        self.dust, self.cap, self.start = dust_eth, hf_cap, start
        self.rows: List[dict] = []
        self.day: Optional[str] = None
        self._flows: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        state.action_hooks.append(self._on_action)

    # ---- hooks ------------------------------------------------------------------------------
    def on_block_time(self, ts: int, state: AaveChainState) -> None:
        """Called before the first log of each block. When the block opens a
        new day, the days since the last one seen are written first, so the
        panel has one row per calendar day even where the stream is silent."""
        d = _day(ts)
        if self.day is not None and d != self.day:
            self._close_days(d)
        self.day = d

    def _close_days(self, until: str) -> None:
        day = self.day
        while day < until:
            if self.start is None or day >= self.start:
                self.snapshot(day, _day_end(day))
            self._flows = defaultdict(lambda: defaultdict(float))
            day = (_dt.date.fromisoformat(day) + _dt.timedelta(days=1)).isoformat()

    def finish(self) -> None:
        """Write the last day seen, as of its last second."""
        if self.day is not None:
            self._close_days((_dt.date.fromisoformat(self.day) + _dt.timedelta(days=1)).isoformat())
            self.day = None

    def _on_action(self, kind: str, row, state: AaveChainState) -> None:
        f = self._flows
        if kind == "liquidation":
            coll, debt = _a(row[T1]), _a(row[T2])
            f[coll]["liq_collateral"] += _w(row[DATA], 1)
            f[coll]["n_liq_collateral"] += 1
            f[debt]["liq_debt"] += _w(row[DATA], 0)
            f[debt]["n_liq_debt"] += 1
        elif kind == "flashloan":
            f[_a(row[T3])]["flashloan"] += _w(row[DATA], 0)
        elif kind in ("deposit", "borrow"):
            f[_a(row[T1])][kind] += _w(row[DATA], 1)
            f[_a(row[T1])]["n_" + kind] += 1
        elif kind in ("withdraw", "repay"):
            f[_a(row[T1])][kind] += _w(row[DATA], 0)
            f[_a(row[T1])]["n_" + kind] += 1

    # ---- one snapshot -----------------------------------------------------------------------
    def snapshot(self, date: str, now: int) -> None:
        st, pool = self.state, self.state.pool
        coll_v: Dict[str, float] = defaultdict(float)      # threshold-weighted collateral value per user, ETH
        coll_raw: Dict[str, float] = defaultdict(float)
        debt_v: Dict[str, float] = defaultdict(float)
        unpriced = set()                                   # holds as collateral, or owes, an asset with no price
        owes_unpriced = set()
        unsupported = set()
        per_asset = {}
        flags = pool.using_as_collateral
        if st.unsupported:
            # the collateral flag is the contract's word that the user holds the reserve; the tracked balance of an
            # unsupported reserve is not
            unsupported.update(u for u, fl in flags.items() if any(fl.get(a) for a in st.unsupported))
        for asset, r in pool.reserves.items():
            if asset in st.unsupported:
                unsupported.update(u for u, v in r.scaled_variable_debt.items() if v)
                unsupported.update(r.stable_debt)
            c = r.config
            unit = 10.0 ** c.decimals
            p = st.oracle.price(asset)
            price = p / 1e18 if p is not None else None
            income = r.normalized_income(now) / RAY
            vdebt = r.normalized_debt(now) / RAY
            lt = c.liquidation_threshold_bps / 1e4
            if asset == st.steth:
                book = {u: v * st.steth_index // RAY for u, v in st.steth_internal.items()}
            else:
                book = r.scaled_atoken
            supplied = 0.0
            holders = []
            for user, scaled in book.items():
                bal = scaled * income / unit
                supplied += bal
                if lt > 0 and flags.get(user, {}).get(asset):
                    if price is None:
                        unpriced.add(user)
                    else:
                        coll_v[user] += bal * price * lt
                        coll_raw[user] += bal * price
                    holders.append((user, bal))
            bv = 0.0
            for user, scaled in r.scaled_variable_debt.items():
                d = scaled * vdebt / unit
                bv += d
                if price is None:
                    unpriced.add(user)
                    owes_unpriced.add(user)
                else:
                    debt_v[user] += d * price
            bs = 0.0
            for user, sd in r.stable_debt.items():
                d = sd.principal * (compounded_interest(sd.rate, sd.timestamp, now) / RAY) / unit if sd.rate else sd.principal / unit
                bs += d
                if price is None:
                    unpriced.add(user)
                    owes_unpriced.add(user)
                else:
                    debt_v[user] += d * price
            per_asset[asset] = {"supplied": supplied, "borrowed_variable": bv, "borrowed_stable": bs, "price": price, "holders": holders, "cfg": c,
                                "stable_token_supply": r.stable_total_supply(now) / unit}
        hf: Dict[str, float] = {}                          # health factor of each solvent borrower
        cr: Dict[str, float] = {}                          # collateral value over debt, no threshold weight
        hf_all: Dict[str, float] = {}                      # health factor of every priced borrower, bad debt included
        n_insolvent, insolvent_debt, n_unpriced, n_unsupported = 0, 0.0, 0, 0
        for user in set(debt_v) | owes_unpriced:
            d = debt_v.get(user, 0.0)
            if user in unsupported:
                n_unsupported += d >= self.dust or user in owes_unpriced
            elif user in unpriced:
                n_unpriced += d >= self.dust or user in owes_unpriced
            elif d < self.dust:
                continue
            else:
                hf_all[user] = min(coll_v.get(user, 0.0) / d, self.cap)
                if coll_raw.get(user, 0.0) < d:
                    n_insolvent += 1
                    insolvent_debt += d
                else:
                    hf[user] = hf_all[user]
                    cr[user] = min(coll_raw.get(user, 0.0) / d, self.cap)
        vals = np.array(list(hf.values())) if hf else np.zeros(0)
        ratios = np.array(list(cr.values())) if cr else np.zeros(0)
        vals_all = np.array(list(hf_all.values())) if hf_all else np.zeros(0)
        debts = np.array([debt_v[u] for u in hf]) if hf else np.zeros(0)
        tot_debt = float(sum(debt_v.values()))
        tot_supply = float(sum(a["supplied"] * a["price"] for a in per_asset.values() if a["price"] is not None))
        usd = st.oracle.price(USD_KEY)                       # the feed quotes USD per ETH with 8 decimals
        q = (lambda x, k: float(np.quantile(x, k)) if len(x) else float("nan"))
        market = {"date": date, "asset": "ALL", "total_debt_eth": tot_debt, "solvent_debt_eth": float(debts.sum()),
                  "insolvent_debt_eth": insolvent_debt,
                  "total_collateral_eth": float(sum(coll_raw[u] for u in hf)), "total_supply_eth": tot_supply,
                  "utilization": tot_debt / tot_supply if tot_supply > 0 else float("nan"),
                  "n_borrowers": len(hf), "n_insolvent": n_insolvent, "n_unpriced": n_unpriced, "n_unsupported": n_unsupported,
                  "hf_q05": q(vals, 0.05), "hf_q25": q(vals, 0.25), "hf_q50": q(vals, 0.50),
                  "cr_q05": q(ratios, 0.05), "cr_q25": q(ratios, 0.25), "cr_q50": q(ratios, 0.50), "hf_q05_all": q(vals_all, 0.05),
                  "debt_share_hf_below_1_1": float(debts[vals < 1.1].sum() / debts.sum()) if len(vals) and debts.sum() > 0 else float("nan"),
                  "eth_usd": usd / 1e8 if usd else float("nan")}
        tot_flows: Dict[str, float] = defaultdict(float)
        for asset, a in per_asset.items():
            c = a["cfg"]
            hs = [(hf[u], b, cr[u]) for u, b in a["holders"] if u in hf]
            h = np.array([x[0] for x in hs]) if hs else np.zeros(0)
            b = np.array([x[1] for x in hs]) if hs else np.zeros(0)
            k_ = np.array([x[2] for x in hs]) if hs else np.zeros(0)
            h_all = np.array([hf_all[u] for u, _ in a["holders"] if u in hf_all])
            # debt backed by this asset: each borrower's debt, split over their collateral assets by value
            backed = 0.0
            if a["price"] is not None:
                for u, bal in a["holders"]:
                    if u in hf and coll_raw[u] > 0:
                        backed += debt_v[u] * (bal * a["price"]) / coll_raw[u]
            row = {"date": date, "asset": st.symbol.get(asset, asset), "supplied": a["supplied"], "borrowed_variable": a["borrowed_variable"],
                   "borrowed_stable": a["borrowed_stable"], "stable_token_supply": a["stable_token_supply"],
                   "price_eth": a["price"] if a["price"] is not None else float("nan"),
                   "ltv_bps": c.ltv_bps, "lt_bps": c.liquidation_threshold_bps, "bonus_bps": c.liquidation_bonus_bps,
                   "n_collateral_borrowers": len(hs), "collateral_in_use": float(b.sum()), "debt_backed_eth": backed,
                   "collateral_hf_below_1": float(b[h < 1.0].sum()), "collateral_hf_below_1_05": float(b[h < 1.05].sum()),
                   "collateral_hf_below_1_1": float(b[h < 1.1].sum()),
                   "hf_q05": q(h, 0.05), "hf_q25": q(h, 0.25), "hf_q50": q(h, 0.50),
                   "cr_q05": q(k_, 0.05), "cr_q25": q(k_, 0.25), "cr_q50": q(k_, 0.50), "hf_q05_all": q(h_all, 0.05)}
            fl = self._flows.get(asset, {})
            unit = 10.0 ** c.decimals
            for k in FLOW_COLUMNS:
                v = fl.get(k, 0.0)
                row[k] = float(v) if k.startswith("n_") else float(v) / unit
                if a["price"] is not None:
                    tot_flows[k] += row[k] if k.startswith("n_") else row[k] * a["price"]
            self.rows.append(row)
        for k in FLOW_COLUMNS:
            market[k] = float(tot_flows.get(k, 0.0))             # market flows are in ETH at the day-end price
        self.rows.append(market)

    def frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows)


def market_outcomes(frame, value: str = "usd") -> Dict[str, np.ndarray]:
    """The daily series `eval.outcome_check.outcome_check` reads, for the whole
    market: borrow growth (change in log debt value), liquidated volume,
    the 5% health-factor quantile and utilization. Days come back in order;
    the caller keeps `dates` to place proposals.

    Debt is valued in US dollars (`value="usd"`, the oracle's ETH/USD price of
    the day) because most of it is stablecoins: in ETH terms its growth would
    mostly be the ETH price. `value="eth"` keeps the oracle's unit."""
    m = frame[frame["asset"] == "ALL"].sort_values("date")
    debt = m["solvent_debt_eth"].to_numpy(float)              # the debt of positions the rules can still move
    if value == "usd":
        debt = debt * m["eth_usd"].to_numpy(float)
    elif value != "eth":
        raise ValueError("value is 'usd' or 'eth'")
    with np.errstate(divide="ignore", invalid="ignore"):
        ld = np.log(np.where(debt > 0, debt, np.nan))
    out = {"dates": m["date"].tolist(), "borrow_growth": np.nan_to_num(np.diff(np.concatenate([[ld[0]], ld])), nan=0.0),
           "liq_volume": m["liq_debt"].to_numpy(float), "n_liq": m["n_liq_debt"].to_numpy(float),
           "hf_q05": m["hf_q05"].to_numpy(float), "hf_q25": m["hf_q25"].to_numpy(float), "hf_q50": m["hf_q50"].to_numpy(float),
           "utilization": m["utilization"].to_numpy(float)}
    for extra in ("cr_q05", "hf_q05_all"):
        if extra in m.columns:
            out[extra] = m[extra].to_numpy(float)
    return out
