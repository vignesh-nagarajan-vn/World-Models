"""Every position of the replayed chain state at chosen blocks, as the matrices
the cascade code takes: the raw material for the liquidation map on real data.

`aave_snapshot(state, now)` and `compound_snapshot(state)` return a
`PositionSnapshot`: for n borrowers and k assets,

  users        n addresses
  assets       k asset symbols
  collateral   n x k tokens posted as collateral (whole tokens)
  debt         n x k tokens owed (whole tokens)
  price        k oracle prices in ETH per whole token (NaN where the oracle has none)
  lt           k liquidation thresholds (Aave) or collateral factors (Compound)
  bonus        k liquidation bonuses (Aave per reserve; Compound one incentive for all)
  close_factor the share of a borrower's debt one liquidation may repay

`fast.liquidation_drop(collateral, debt, price, lt, asset=j)` then gives each
position's log drop in asset j's price at which it becomes liquidatable, and
`eval.cascades.liquidation_map` turns that into the map M1 calls mu. Choosing
which asset to shock, and how to read the map, is left to the analysis: this
module only records state.

Conventions are the panels' (`position_panel.py`, `compound_panel.py`):
collateral is what the protocol counts (Aave: the user's collateral flag;
Compound: entered markets), balances accrue to the snapshot second on Aave and
are the stored ones on Compound, and only borrowers are kept. Positions on an
unsupported reserve (Aave's AMPL) and positions holding or owing an unpriced
asset are kept, and `flags` says which, so nothing is dropped silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from ..protocol.fixedpoint import RAY, compounded_interest

EXP = 10**18


@dataclass
class PositionSnapshot:
    protocol: str
    block: int
    timestamp: int
    users: List[str]
    assets: List[str]
    collateral: np.ndarray
    debt: np.ndarray
    price: np.ndarray
    lt: np.ndarray
    bonus: np.ndarray
    close_factor: float
    eth_usd: float
    flags: Dict[str, List[str]] = field(default_factory=dict)

    def save(self, path: str) -> None:
        np.savez_compressed(path, protocol=self.protocol, block=self.block, timestamp=self.timestamp, users=np.array(self.users),
                            assets=np.array(self.assets), collateral=self.collateral, debt=self.debt, price=self.price, lt=self.lt,
                            bonus=self.bonus, close_factor=self.close_factor, eth_usd=self.eth_usd,
                            unsupported=np.array(self.flags.get("unsupported", [])), unpriced=np.array(self.flags.get("unpriced", [])))

    @staticmethod
    def load(path: str) -> "PositionSnapshot":
        z = np.load(path, allow_pickle=False)
        return PositionSnapshot(str(z["protocol"]), int(z["block"]), int(z["timestamp"]), list(z["users"]), list(z["assets"]), z["collateral"],
                                z["debt"], z["price"], z["lt"], z["bonus"], float(z["close_factor"]), float(z["eth_usd"]),
                                {"unsupported": list(z["unsupported"]), "unpriced": list(z["unpriced"])})


def aave_snapshot(state, block: int, now: int) -> PositionSnapshot:
    from ..protocol.aave_chain import USD_KEY
    pool = state.pool
    reserves = list(pool.reserves.items())
    assets = [state.symbol.get(a, a) for a, _ in reserves]
    k = len(reserves)
    flags_by_user = pool.using_as_collateral
    coll: Dict[str, np.ndarray] = {}
    debt: Dict[str, np.ndarray] = {}
    price = np.full(k, np.nan)
    lt, bonus = np.zeros(k), np.zeros(k)
    for j, (asset, r) in enumerate(reserves):
        c = r.config
        unit = 10.0 ** c.decimals
        p = state.oracle.price(asset)
        if p is not None:
            price[j] = p / 1e18
        lt[j] = c.liquidation_threshold_bps / 1e4
        bonus[j] = c.liquidation_bonus_bps / 1e4 - 1.0 if c.liquidation_bonus_bps else 0.0
        income = r.normalized_income(now) / RAY
        vdebt = r.normalized_debt(now) / RAY
        for user, scaled in r.scaled_variable_debt.items():
            if scaled:
                debt.setdefault(user, np.zeros(k))[j] += scaled * vdebt / unit
        for user, sd in r.stable_debt.items():
            amt = sd.principal * (compounded_interest(sd.rate, sd.timestamp, now) / RAY) / unit if sd.rate else sd.principal / unit
            if amt:
                debt.setdefault(user, np.zeros(k))[j] += amt
        book = ({u: v * state.steth_index // RAY for u, v in state.steth_internal.items()} if asset == state.steth else r.scaled_atoken)
        for user, scaled in book.items():
            if flags_by_user.get(user, {}).get(asset):
                coll.setdefault(user, np.zeros(k))[j] += scaled * income / unit
    users = sorted(debt)
    C = np.array([coll.get(u, np.zeros(k)) for u in users]) if users else np.zeros((0, k))
    D = np.array([debt[u] for u in users]) if users else np.zeros((0, k))
    unsup = {state.symbol.get(a, a) for a in state.unsupported}
    uj = [j for j, s in enumerate(assets) if s in unsup]
    pj = [j for j in range(k) if not np.isfinite(price[j])]
    held = lambda cols: [u for i, u in enumerate(users) if cols and ((C[i, cols] > 0).any() or (D[i, cols] > 0).any())]
    usd = state.oracle.price(USD_KEY)
    return PositionSnapshot("aave_v2", block, now, users, assets, C, D, price, lt, bonus, 0.5, usd / 1e8 if usd else float("nan"),
                            {"unsupported": held(uj), "unpriced": held(pj)})


def compound_snapshot(state, block: int, now: int) -> PositionSnapshot:
    comp = state.comp
    syms = list(comp.markets)
    k = len(syms)
    raw = {}
    for s in syms:
        p = state.oracle.price(s) if state.oracle is not None else None
        raw[s] = p / 1e36 if p else None
    kind = state.oracle.kind() if state.oracle is not None else "unknown"
    if kind.startswith("view"):
        eth_usd = raw["cETH"] * 1e18 if raw.get("cETH") else float("nan")
        to_eth = 1.0 / eth_usd if raw.get("cETH") else float("nan")
    else:
        eth_usd = 1.0 / (raw["cUSDC"] * 1e6) if raw.get("cUSDC") else float("nan")
        to_eth = 1.0
    price = np.array([raw[s] * to_eth * 10.0 ** comp.markets[s].underlying_decimals if raw[s] else np.nan for s in syms])
    lt = np.array([comp.markets[s].collateral_factor / EXP for s in syms])
    bonus = np.full(k, comp.liquidation_incentive / EXP - 1.0)
    debt: Dict[str, np.ndarray] = {}
    for j, s in enumerate(syms):
        m = comp.markets[s]
        unit = 10.0 ** m.underlying_decimals
        for user in m.account_borrows:
            b = m.borrow_balance_stored(user)
            if b:
                debt.setdefault(user, np.zeros(k))[j] += b / unit
    users = sorted(debt)
    C = np.zeros((len(users), k))
    for i, u in enumerate(users):
        for s in comp.account_assets.get(u, ()):
            if s in comp.markets:
                m = comp.markets[s]
                tok = m.account_tokens.get(u, 0)
                if tok:
                    C[i, syms.index(s)] = tok * m.exchange_rate_stored() / EXP / 10.0 ** m.underlying_decimals
    D = np.array([debt[u] for u in users]) if users else np.zeros((0, k))
    pj = [j for j in range(k) if not np.isfinite(price[j])]
    unpriced = [u for i, u in enumerate(users) if pj and ((C[i, pj] > 0).any() or (D[i, pj] > 0).any())]
    return PositionSnapshot("compound_v2", block, now, users, syms, C, D, price, lt, bonus, comp.close_factor / EXP, eth_usd,
                            {"unsupported": [], "unpriced": unpriced})


class SnapshotTaker:
    """Takes a snapshot when the replay first reaches each target block, before that block's logs.

    Use: `rows = taker.watch(rows)` to wrap the replay's row stream, and pass `taker.on_block_time` as the
    replay's hook. The hook runs after the previous block's last transaction is applied, so a snapshot at
    target block B is the state at the end of block B - 1 (or of the last block with a log before B)."""

    def __init__(self, state, targets: List[int], take, out_dir: str, prefix: str):
        self.state, self.targets, self.take = state, sorted(set(int(t) for t in targets)), take
        self.out_dir, self.prefix = out_dir, prefix
        self.block = None
        self.written: List[dict] = []

    def watch(self, rows):
        for row in rows:
            self.block = row[0]
            yield row

    def on_block_time(self, ts: int, state) -> None:
        import os
        while self.targets and self.block is not None and self.block >= self.targets[0]:
            t = self.targets.pop(0)
            snap = self.take(state, t, ts)
            path = os.path.join(self.out_dir, f"{self.prefix}_{t}.npz")
            snap.save(path)
            self.written.append({"target_block": t, "first_block_after": int(self.block), "timestamp": int(ts), "positions": len(snap.users),
                                 "file": os.path.basename(path)})
