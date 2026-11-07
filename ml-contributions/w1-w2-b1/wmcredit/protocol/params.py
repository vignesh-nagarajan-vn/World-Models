"""Governance parameter schedule built from the repo's RQ1 event CSV
(`ml-contributions/rq1-governance-events/out/risk_parameter_changes.csv`).

Gives the protocol parameters in force at any timestamp for each market, and
applies the timestamped changes to the exact engines during replay. Only the
parameter classes the engines model are applied: ltv, liquidation_threshold,
liquidation_bonus (Aave), collateral_factor (Compound), reserve_factor, and
borrow caps. Interest-rate strategy swaps are recorded by address; the rate
constants behind them must be supplied separately (the event count does not
decode them, see its Gaps section).
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .fixedpoint import PERCENTAGE_FACTOR, EXP_SCALE


@dataclass(frozen=True)
class ParamChange:
    timestamp: int
    block: int
    protocol: str
    market: str
    symbol: str
    parameter: str
    old: object
    new: object
    tx: str
    proposal: str
    clean: bool


class ParameterSchedule:
    def __init__(self, changes: List[ParamChange]):
        self.changes = sorted(changes, key=lambda c: (c.timestamp, c.block))
        self._by_key: Dict[Tuple[str, str, str], List[ParamChange]] = defaultdict(list)
        for c in self.changes:
            self._by_key[(c.protocol, c.market.lower(), c.parameter)].append(c)
        self._ts = {k: [c.timestamp for c in v] for k, v in self._by_key.items()}

    @classmethod
    def from_csv(cls, path: str, protocols: Optional[List[str]] = None) -> "ParameterSchedule":
        df = pd.read_csv(path)
        if protocols:
            df = df[df["protocol"].isin(protocols)]
        out = []
        for row in df.itertuples(index=False):
            out.append(ParamChange(int(row.timestamp), int(row.block), str(row.protocol), str(row.market),
                                   str(row.symbol), str(row.parameter), row.old, row.new, str(row.tx),
                                   str(row.proposal_label) if isinstance(row.proposal_label, str) else "",
                                   bool(int(row.clean_candidate)) if not pd.isna(row.clean_candidate) else False))
        return cls(out)

    def value_at(self, protocol: str, market: str, parameter: str, timestamp: int):
        """Most recent `new` value at or before `timestamp` (None if no change
        was recorded by then: the listing value applies)."""
        key = (protocol, market.lower(), parameter)
        ts = self._ts.get(key)
        if not ts:
            return None
        i = bisect.bisect_right(ts, timestamp)
        return None if i == 0 else self._by_key[key][i - 1].new

    def changes_between(self, t0: int, t1: int, protocol: Optional[str] = None) -> List[ParamChange]:
        return [c for c in self.changes if t0 < c.timestamp <= t1 and (protocol is None or c.protocol == protocol)]

    def clean_proposals(self, protocol: Optional[str] = None) -> Dict[str, List[ParamChange]]:
        out: Dict[str, List[ParamChange]] = defaultdict(list)
        for c in self.changes:
            if c.clean and (protocol is None or c.protocol == protocol):
                out[c.proposal or c.tx].append(c)
        return dict(out)


def apply_aave_change(pool, change: ParamChange, asset_key: Optional[str] = None) -> bool:
    """Apply one Aave v2 change to an `AaveV2Pool`. The CSV stores the bonus as
    bonus - 10000; the pool stores it as the contract does (10500)."""
    asset = asset_key or change.market.lower()
    if asset not in pool.reserves:
        return False
    c = pool.reserves[asset].config
    p = change.parameter
    try:
        new = int(float(change.new))
    except (TypeError, ValueError):
        return False
    if p == "ltv":
        pool.configure_collateral(asset, new, c.liquidation_threshold_bps, c.liquidation_bonus_bps)
    elif p == "liquidation_threshold":
        pool.configure_collateral(asset, c.ltv_bps, new, c.liquidation_bonus_bps)
    elif p == "liquidation_bonus":
        pool.configure_collateral(asset, c.ltv_bps, c.liquidation_threshold_bps, new + PERCENTAGE_FACTOR if new < PERCENTAGE_FACTOR else new)
    elif p == "reserve_factor":
        pool.set_reserve_factor(asset, new)
    else:
        return False
    return True


def apply_compound_change(comp, change: ParamChange, symbol: Optional[str] = None) -> bool:
    """Apply one Compound v2 change to a `CompoundV2`. The CSV stores fractions."""
    sym = symbol or change.symbol
    if sym not in comp.markets:
        return False
    p = change.parameter
    try:
        new = float(change.new)
    except (TypeError, ValueError):
        return False
    if p == "collateral_factor":
        comp.set_collateral_factor(sym, int(round(new * EXP_SCALE)))
    elif p == "reserve_factor":
        comp.set_reserve_factor(sym, int(round(new * EXP_SCALE)))
    elif p == "borrow_cap":
        comp.set_borrow_cap(sym, int(new))
    else:
        return False
    return True
