"""Single-aggregate-borrower ablation (B1): the book collapsed into one
position holding the total collateral and total debt, driven by a one-type
borrower policy fitted on pooled per-address data. Its liquidation map is a
single atom, the case M1 Proposition 4 says cannot reproduce cascades.
"""
from __future__ import annotations

import numpy as np

from ..sim.simulator import WorldState
from ..sim.amm import ConstantProductPool
from ..world_model import WorldModel


def aggregate_state(state: WorldState) -> WorldState:
    coll = state.collateral.sum(0, keepdims=True)
    debt = state.debt.sum(0, keepdims=True)
    return WorldState(coll, debt, state.price.copy(), state.cex_price, ConstantProductPool(state.dex.x, state.dex.y, state.dex.fee),
                      state.params.copy(), state.lp_supply, state.t, state.pending_cex_flow, state.last_ret, state.bad_debt)


class AggregateBorrowerBaseline:
    name = "aggregate_borrower"

    def __init__(self, world_model_k1: WorldModel):
        self.wm = world_model_k1
        self.wm.types = None

    def with_price_path(self, eps):
        return AggregateBorrowerBaseline(self.wm.with_price_path(eps))

    def simulator(self):
        return self.wm.simulator()

    def rollout(self, state: WorldState, X: np.ndarray, n_samples: int = 20, seed: int = 0, params=None):
        return self.wm.rollout(aggregate_state(state), X, n_samples, seed, params)
