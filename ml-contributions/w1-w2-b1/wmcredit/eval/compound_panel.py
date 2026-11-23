"""Daily per-position outcomes of Compound v2, read off the replayed chain
state (`protocol/compound_chain.py`). The Compound twin of
`position_panel.PositionPanel`, written for the confirmatory G1 check of
`experiments/g1_confirmatory_protocol.json` (frozen 2026-11-23, before this
module existed or any Compound outcome was computed).

It writes the same columns as the Aave panel (`position_panel.MARKET_COLUMNS`,
`ASSET_COLUMNS`, `FLOW_COLUMNS`), so `run_g1_positions.py` reads both. Rows are
keyed by cToken symbol (cETH, cDAI, ...). What the columns mean here:

  values           in ETH. The oracle quotes in ETH until the Open Price Feed
                   (2020-08) and in US dollars after; dollar values are turned
                   into ETH at the oracle's own ETH price of that moment.
  eth_usd          the oracle's ETH price: cETH's price under the Open Price
                   Feed, and the inverse of USDC's ETH price under the v1 oracle
  supplied         underlying held by the market: cash plus borrows minus
                   reserves (what the cTokens are worth at the stored rate)
  borrowed_variable  total borrows; Compound v2 has no stable-rate debt, so
                   borrowed_stable and stable_token_supply are 0
  ltv_bps, lt_bps  the collateral factor, which plays both roles in Compound
  bonus_bps        the liquidation incentive minus one
  hf_*             sum of collateral factor times collateral value, over debt:
                   the Comptroller's liquidity as a ratio. It contains the
                   collateral factor, so a change moves it by definition
  cr_*             collateral value over debt, no collateral-factor weight

Conventions, as in the Aave panel and the frozen protocol:
  - collateral is a market the account has entered (`MarketEntered`) and holds
    cTokens in. A market whose collateral factor is 0 still counts in cr_*,
    because a liquidator can seize it; it adds nothing to hf_*.
  - a borrower is an account with debt worth at least `dust_eth` (0.01 ETH);
  - a health factor or collateral ratio above `hf_cap` (10) counts as `hf_cap`;
  - an account that holds as collateral, or owes, a market with no oracle
    price is left out of the day's statistics and counted in `n_unpriced`;
  - an account whose collateral is worth less than its debt is insolvent: it is
    left out of the position, collateral and debt-backed statistics and
    counted in `n_insolvent` and `insolvent_debt_eth`;
  - balances are the stored ones: borrows at the market's last accrued
    borrow index, cTokens at the stored exchange rate. Interest since a
    market's last accrual is not added (Compound accrues on every action, so
    this is at most the interest of a quiet market's idle hours).

Nothing here is a claim. It is outcome data for G1 and later for E1.
"""
from __future__ import annotations

import datetime as _dt
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from ..protocol.compound_chain import ADDR, DATA, CompoundChainState, _w, _wa
from .position_panel import FLOW_COLUMNS, _day, _day_end

EXP = 10**18


class CompoundPositionPanel:
    def __init__(self, state: CompoundChainState, dust_eth: float = 0.01, hf_cap: float = 10.0, start: Optional[str] = None):
        self.state = state
        self.dust, self.cap, self.start = dust_eth, hf_cap, start
        self.rows: List[dict] = []
        self.day: Optional[str] = None
        self._flows: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        state.action_hooks.append(self._on_action)

    # ---- hooks ------------------------------------------------------------------------------
    def on_block_time(self, ts: int, state: CompoundChainState) -> None:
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
        if self.day is not None:
            self._close_days((_dt.date.fromisoformat(self.day) + _dt.timedelta(days=1)).isoformat())
            self.day = None

    def _on_action(self, kind: str, row, state: CompoundChainState) -> None:
        """Flows in underlying wei, per cToken symbol. LiquidateBorrow is logged by the borrowed market and names
        the collateral market and the cTokens seized from it."""
        f = self._flows
        sym = state.symbol.get(row[ADDR])
        if sym is None:
            return
        d = row[DATA]
        if kind == "liquidation":
            repay, coll, seize = _w(d, 2), _wa(d, 3), _w(d, 4)
            f[sym]["liq_debt"] += repay
            f[sym]["n_liq_debt"] += 1
            csym = state.symbol.get(coll)
            if csym is not None and csym in state.comp.markets:
                f[csym]["liq_collateral"] += seize * state.comp.markets[csym].exchange_rate_stored() / EXP
                f[csym]["n_liq_collateral"] += 1
        elif kind == "mint":
            f[sym]["deposit"] += _w(d, 1)
            f[sym]["n_deposit"] += 1
        elif kind == "redeem":
            f[sym]["withdraw"] += _w(d, 1)
            f[sym]["n_withdraw"] += 1
        elif kind == "borrow":
            f[sym]["borrow"] += _w(d, 1)
            f[sym]["n_borrow"] += 1
        elif kind == "repay":
            f[sym]["repay"] += _w(d, 2)
            f[sym]["n_repay"] += 1

    # ---- prices -----------------------------------------------------------------------------
    def _unit(self):
        """(price of one wei of each market in the oracle's unit as a float per symbol, eth per unit, eth_usd)."""
        st, comp = self.state, self.state.comp
        oracle = st.oracle
        prices: Dict[str, Optional[float]] = {}
        for sym in comp.markets:
            p = oracle.price(sym) if oracle is not None else None
            prices[sym] = p / 1e36 if p else None
        kind = oracle.kind() if oracle is not None else "unknown"
        if kind.startswith("view"):
            eth = prices.get("cETH")
            eth_usd = eth * 1e18 if eth else None              # one ETH in US dollars
            eth_per_unit = 1.0 / eth_usd if eth_usd else None
        else:
            usdc = prices.get("cUSDC")
            eth_usd = 1.0 / (usdc * 1e6) if usdc else None     # one USDC in ETH, inverted
            eth_per_unit = 1.0
        return prices, eth_per_unit, eth_usd

    # ---- one snapshot -----------------------------------------------------------------------
    def snapshot(self, date: str, now: int) -> None:
        st, comp = self.state, self.state.comp
        prices, to_eth, eth_usd = self._unit()
        nan = float("nan")
        mk = {}
        for sym, m in comp.markets.items():
            p = prices.get(sym)
            pe = p * to_eth if (p is not None and to_eth is not None) else None     # ETH per underlying wei
            mk[sym] = {"m": m, "p": pe, "xr": m.exchange_rate_stored(), "unit": 10.0 ** m.underlying_decimals,
                       "cf": m.collateral_factor / EXP}
        coll_v: Dict[str, float] = defaultdict(float)
        coll_raw: Dict[str, float] = defaultdict(float)
        debt_v: Dict[str, float] = defaultdict(float)
        unpriced = set()
        holders: Dict[str, list] = defaultdict(list)
        borrowers = set()
        for sym, a in mk.items():
            m = a["m"]
            for user in m.account_borrows:
                b = m.borrow_balance_stored(user)
                if not b:
                    continue
                borrowers.add(user)
                if a["p"] is None:
                    unpriced.add(user)
                else:
                    debt_v[user] += b * a["p"]
        for user in borrowers:
            for sym in comp.account_assets.get(user, ()):
                a = mk.get(sym)
                if a is None:
                    continue
                tok = a["m"].account_tokens.get(user, 0)
                if not tok:
                    continue
                wei = tok * a["xr"] / EXP
                if a["p"] is None:
                    unpriced.add(user)
                    continue
                v = wei * a["p"]
                coll_raw[user] += v
                coll_v[user] += v * a["cf"]
                holders[sym].append((user, wei / a["unit"]))
        hf: Dict[str, float] = {}
        cr: Dict[str, float] = {}
        hf_all: Dict[str, float] = {}
        n_insolvent, insolvent_debt, n_unpriced = 0, 0.0, 0
        for user in borrowers:
            d = debt_v.get(user, 0.0)
            if user in unpriced:
                n_unpriced += 1
                continue
            if d < self.dust:
                continue
            hf_all[user] = min(coll_v.get(user, 0.0) / d, self.cap)
            if coll_raw.get(user, 0.0) < d:
                n_insolvent += 1
                insolvent_debt += d
            else:
                hf[user] = hf_all[user]
                cr[user] = min(coll_raw.get(user, 0.0) / d, self.cap)
        q = (lambda x, k: float(np.quantile(x, k)) if len(x) else nan)
        vals = np.array(list(hf.values())) if hf else np.zeros(0)
        ratios = np.array(list(cr.values())) if cr else np.zeros(0)
        vals_all = np.array(list(hf_all.values())) if hf_all else np.zeros(0)
        debts = np.array([debt_v[u] for u in hf]) if hf else np.zeros(0)
        tot_debt = float(sum(m["m"].total_borrows * m["p"] for m in mk.values() if m["p"] is not None))
        tot_supply = float(sum((m["m"].cash + m["m"].total_borrows - m["m"].total_reserves) * m["p"] for m in mk.values() if m["p"] is not None))
        market = {"date": date, "asset": "ALL", "total_debt_eth": tot_debt, "solvent_debt_eth": float(debts.sum()),
                  "insolvent_debt_eth": insolvent_debt, "total_collateral_eth": float(sum(coll_raw[u] for u in hf)),
                  "total_supply_eth": tot_supply, "utilization": tot_debt / tot_supply if tot_supply > 0 else nan,
                  "n_borrowers": len(hf), "n_insolvent": n_insolvent, "n_unpriced": n_unpriced, "n_unsupported": 0,
                  "hf_q05": q(vals, 0.05), "hf_q25": q(vals, 0.25), "hf_q50": q(vals, 0.50),
                  "cr_q05": q(ratios, 0.05), "cr_q25": q(ratios, 0.25), "cr_q50": q(ratios, 0.50), "hf_q05_all": q(vals_all, 0.05),
                  "debt_share_hf_below_1_1": float(debts[vals < 1.1].sum() / debts.sum()) if len(vals) and debts.sum() > 0 else nan,
                  "eth_usd": eth_usd if eth_usd else nan}
        tot_flows: Dict[str, float] = defaultdict(float)
        bonus = comp.liquidation_incentive / EXP - 1.0
        for sym, a in mk.items():
            m = a["m"]
            hs = [(hf[u], b, cr[u]) for u, b in holders.get(sym, []) if u in hf]
            h = np.array([x[0] for x in hs]) if hs else np.zeros(0)
            b = np.array([x[1] for x in hs]) if hs else np.zeros(0)
            k_ = np.array([x[2] for x in hs]) if hs else np.zeros(0)
            h_all = np.array([hf_all[u] for u, _ in holders.get(sym, []) if u in hf_all])
            backed = 0.0
            if a["p"] is not None:
                for u, bal in holders.get(sym, []):
                    if u in hf and coll_raw[u] > 0:
                        backed += debt_v[u] * (bal * a["unit"] * a["p"]) / coll_raw[u]
            supplied = (m.cash + m.total_borrows - m.total_reserves) / a["unit"]
            row = {"date": date, "asset": sym, "supplied": supplied, "borrowed_variable": m.total_borrows / a["unit"],
                   "borrowed_stable": 0.0, "stable_token_supply": 0.0,
                   "price_eth": a["p"] * a["unit"] if a["p"] is not None else nan,
                   "ltv_bps": round(a["cf"] * 1e4), "lt_bps": round(a["cf"] * 1e4), "bonus_bps": round(bonus * 1e4),
                   "n_collateral_borrowers": len(hs), "collateral_in_use": float(b.sum()), "debt_backed_eth": backed,
                   "collateral_hf_below_1": float(b[h < 1.0].sum()), "collateral_hf_below_1_05": float(b[h < 1.05].sum()),
                   "collateral_hf_below_1_1": float(b[h < 1.1].sum()),
                   "hf_q05": q(h, 0.05), "hf_q25": q(h, 0.25), "hf_q50": q(h, 0.50),
                   "cr_q05": q(k_, 0.05), "cr_q25": q(k_, 0.25), "cr_q50": q(k_, 0.50), "hf_q05_all": q(h_all, 0.05)}
            fl = self._flows.get(sym, {})
            for k in FLOW_COLUMNS:
                v = fl.get(k, 0.0)
                row[k] = float(v) if k.startswith("n_") else float(v) / a["unit"]
                if a["p"] is not None:
                    tot_flows[k] += row[k] if k.startswith("n_") else row[k] * a["p"] * a["unit"]
            self.rows.append(row)
        for k in FLOW_COLUMNS:
            market[k] = float(tot_flows.get(k, 0.0))
        self.rows.append(market)

    def frame(self):
        import pandas as pd
        return pd.DataFrame(self.rows)
