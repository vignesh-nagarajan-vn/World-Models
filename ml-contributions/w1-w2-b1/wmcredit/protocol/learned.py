"""Learned protocol layer: the ablation that removes the exact rules.

The exact layer evaluates the contract arithmetic with the governance
parameters in force. This replacement never reads the contract or the
governance parameters. It estimates the rule constants and the interest-rate
curve from what the protocol was observed to do in the training history:

  lt              the eligibility boundary on debt value / collateral value,
                  the midpoint between the largest ratio seen not eligible and
                  the smallest seen eligible (a one-dimensional max-margin fit)
  bonus           median of seized collateral value / debt repaid, minus 1
  close_factor    the largest share of a position's debt repaid in one liquidation
  ltv             median borrowing cap implied by the reported account data
  reserve_factor  median of 1 - supply rate / (borrow rate x utilization)
  rate curve      borrow rate against utilization, binned and interpolated,
                  held flat outside the utilization range seen in training

This keeps the true functional form of every rule, which is the best case for
a learned layer. Its two failure modes are the ones the ablation is meant to
show: it cannot respond to a parameter value that never varied in its
training data, and its rate curve does not extrapolate. On the synthetic
world the training regimes hold the governance parameters fixed, so the
learned layer ignores every intervention. On real data it should be fitted on
the pre-event history, which contains earlier parameter changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import fast
from ..sim.simulator import Simulator, StepLog, WorldState


@dataclass
class LearnedProtocol:
    lt: float
    ltv: float
    bonus: float
    close_factor: float
    reserve_factor: float
    u_grid: np.ndarray
    rate_grid: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, logs_list: List[List[StepLog]], n_bins: int = 40) -> "LearnedProtocol":
        logs = [l for logs in logs_list for l in logs]
        if not logs:
            raise ValueError("no logs to fit the learned protocol layer on")
        # ---- eligibility boundary from (leverage, eligible) pairs
        if logs[0].lev is None:
            raise ValueError("logs carry no leverage record (StepLog.lev); rerun the simulator to produce them")
        lev = np.concatenate([l.lev for l in logs])
        elig = np.concatenate([l.eligible for l in logs])
        ok = np.isfinite(lev)
        lev, elig = lev[ok], elig[ok]
        hi_safe = float(lev[~elig].max()) if (~elig).any() else float("nan")
        lo_elig = float(lev[elig].min()) if elig.any() else float("nan")
        if elig.any() and (~elig).any():
            lt = 0.5 * (hi_safe + lo_elig)
        elif (~elig).any():
            lt = hi_safe            # never saw a liquidatable position: the boundary is at least this high
        else:
            lt = lo_elig
        # ---- bonus and close factor from liquidations
        vol = np.array([l.liq_volume for l in logs]); coll = np.array([l.liq_collateral for l in logs])
        px = np.array([l.cex_price for l in logs])
        has = vol > 0
        bonus = float(np.median(coll[has] * px[has] / vol[has]) - 1.0) if has.any() else 0.0
        fr = np.concatenate([l.liq_frac for l in logs]) if logs[0].liq_frac is not None else np.zeros(0)
        fr = fr[np.isfinite(fr)]
        close_factor = float(fr.max()) if len(fr) else 0.5
        # ---- borrowing cap and reserve factor from the reported account data z
        z = np.concatenate([l.z for l in logs])
        inner = np.abs(z[:, 0]) < 2.9                    # log HF not clipped
        ltv = float(np.median(z[inner, 5] + z[inner, 4] * np.exp(-z[inner, 0]))) if inner.any() else lt
        bu = z[:, 1] * z[:, 3]
        pos = bu > 1e-9
        reserve_factor = float(np.clip(np.median(1.0 - z[pos, 2] / bu[pos]), 0.0, 1.0)) if pos.any() else 0.0
        # ---- rate curve: binned means of borrow rate against utilization
        u = np.array([l.utilization for l in logs]); br = np.array([l.borrow_rate for l in logs])
        edges = np.quantile(u, np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, n_bins - 1)
        ug, rg = [], []
        for b in range(n_bins):
            m = idx == b
            if m.any():
                ug.append(u[m].mean()); rg.append(br[m].mean())
        ug, rg = np.array(ug), np.array(rg)
        order = np.argsort(ug)
        diag = {"n_position_steps": int(len(lev)), "n_eligible": int(elig.sum()), "largest_safe_leverage": hi_safe,
                "smallest_eligible_leverage": lo_elig, "n_liquidations": int(len(fr)),
                "utilization_range": [float(u.min()), float(u.max())]}
        return cls(float(lt), ltv, bonus, close_factor, reserve_factor, ug[order], rg[order], diag)

    def effective_params(self, params: fast.MarketParams) -> fast.MarketParams:
        """The parameters the learned layer acts on. The argument is only used
        for its shape: the governance values in it are not read."""
        p = params.copy()
        p.lt = np.array([self.lt] + [0.0] * (len(p.lt) - 1))
        p.ltv = np.array([self.ltv] + [0.0] * (len(p.ltv) - 1))
        p.bonus = np.array([self.bonus] + [0.0] * (len(p.bonus) - 1))
        p.close_factor = self.close_factor
        return p

    def rates(self, u: float):
        br = float(np.interp(u, self.u_grid, self.rate_grid))        # flat outside the training range
        return br, br * u * (1.0 - self.reserve_factor)

    def summary(self) -> dict:
        return {"lt": self.lt, "ltv": self.ltv, "bonus": self.bonus, "close_factor": self.close_factor,
                "reserve_factor": self.reserve_factor, **self.diagnostics}


class LearnedProtocolSimulator(Simulator):
    """The simulator with the exact rules swapped for a LearnedProtocol."""

    def __init__(self, rules: LearnedProtocol, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rules = rules

    def rates(self, state: WorldState):
        u = float(state.utilization())
        br, sr = self.rules.rates(u)
        return u, br, sr

    def step(self, state: WorldState, x, rng, record: bool = True) -> Optional[StepLog]:
        governance = state.params
        state.params = self.rules.effective_params(governance)
        try:
            return super().step(state, x, rng, record)
        finally:
            state.params = governance
