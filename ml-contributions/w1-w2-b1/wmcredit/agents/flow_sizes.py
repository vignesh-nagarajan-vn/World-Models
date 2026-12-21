"""Sizes of borrower actions on real data: the net daily flow behind an action.

The policy of borrower.py picks one action per position and day. On chain a day often holds several linked actions
(withdraw and repay, deposit and borrow), and the action panel records the largest by value. Rolling that action out
alone at its own size leaves positions closer to liquidation than the day did: the repayment that made a withdrawal safe
is lost. `FlowSizes` keeps the whole day. It holds the pairs

    net_coll = (deposits - withdrawals) / collateral,    net_debt = (borrows - repayments) / debt

of the training days, grouped by action and debt size and ordered by health factor. An acting position draws one of the
K_NEAREST training days of its group closest to it in log health factor. A group with fewer rows pools the debt sizes.
Fixed bins of the health factor do not work here: a withdrawal at a health factor of 10 is a large share of collateral,
and a bin open at the top hands it to positions near 2, which then end at their limit.

A day on which the address repays and is gone from the panel the day after closed its position. Accrued interest makes
the recorded repayment 0.999 of the day-start debt, which would leave dust at the limit, so the fit sets it to 1.

A drawn pair is scaled down, both legs together, when the position would end above its loan-to-value limit, the check
the contracts make on a borrow or a withdrawal.
"""
from __future__ import annotations

import json

import numpy as np

DEBT_EDGES = (1e5, 1e6, 1e7)                       # USD
K_NEAREST = 50
N_DEBT = len(DEBT_EDGES) + 1


def group_of(action, debt_usd) -> np.ndarray:
    """Group index of acting positions, action in 1..4."""
    return (np.asarray(action, int) - 1) * N_DEBT + np.digitize(debt_usd, DEBT_EDGES)


class FlowSizes:
    def __init__(self, pairs: np.ndarray, log_hf: np.ndarray, start: np.ndarray, count: np.ndarray, meta: dict | None = None):
        """pairs [N, 2] and log_hf [N]; group g holds rows start[g]: start[g] + count[g], ascending in log_hf."""
        self.pairs, self.log_hf, self.start, self.count, self.meta = pairs, log_hf, start, count, dict(meta or {})

    @classmethod
    def fit(cls, action, debt_usd, log_hf, net_coll, net_debt, closed=None, meta=None) -> "FlowSizes":
        """closed [N] bool: the address has no position the day after (see the module text)."""
        action, debt_usd, log_hf = np.asarray(action, int), np.asarray(debt_usd, float), np.asarray(log_hf, float)
        v = np.stack([np.maximum(np.asarray(net_coll, float), -1.0), np.maximum(np.asarray(net_debt, float), -1.0)], 1)
        if closed is not None:
            v[np.asarray(closed, bool) & (v[:, 1] < 0), 1] = -1.0
        keep = (action > 0) & np.isfinite(v).all(1) & np.isfinite(debt_usd) & np.isfinite(log_hf)
        action, debt_usd, log_hf, v = action[keep], debt_usd[keep], log_hf[keep], v[keep]
        g = group_of(action, debt_usd)
        pairs, lhf, start, count, pos, pooled = [], [], [], [], 0, 0
        for c in range(4 * N_DEBT):
            m = g == c
            if m.sum() < K_NEAREST:
                m = action == c // N_DEBT + 1; pooled += 1
            o = np.flatnonzero(m)[np.argsort(log_hf[m], kind="stable")]
            pairs.append(v[o]); lhf.append(log_hf[o]); start.append(pos); count.append(len(o)); pos += len(o)
        return cls(np.concatenate(pairs).astype(np.float32), np.concatenate(lhf).astype(np.float32), np.array(start), np.array(count),
                   {**(meta or {}), "rows": int(len(v)), "pooled_groups": pooled})

    def draw(self, action, debt_usd, log_hf, rng: np.random.Generator) -> np.ndarray:
        """[n, 2] (net_coll, net_debt) for n acting positions."""
        g = group_of(action, debt_usd)
        log_hf = np.asarray(log_hf, float)
        out, u = np.zeros((len(g), 2)), rng.random(len(g))
        for c in np.unique(g):
            n = int(self.count[c])
            if n == 0:
                continue
            m = np.flatnonzero(g == c)
            s = int(self.start[c]); k = min(K_NEAREST, n)
            at = np.searchsorted(self.log_hf[s: s + n], log_hf[m])
            lo = np.clip(at - k // 2, 0, n - k)
            out[m] = self.pairs[s + lo + (u[m] * k).astype(int)]
        return out

    def save(self, path: str) -> None:
        np.savez_compressed(path, pairs=self.pairs, log_hf=self.log_hf, start=self.start, count=self.count, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: str) -> "FlowSizes":
        with np.load(path, allow_pickle=False) as a:
            return cls(a["pairs"], a["log_hf"], a["start"], a["count"], json.loads(str(a["meta"])))


def limit_scale(debt, capacity, net_coll, net_debt) -> np.ndarray:
    """Largest s in [0, 1] with debt (1 + s net_debt) <= capacity (1 + s net_coll), capacity the LTV-weighted
    collateral value. A flow that does not raise debt relative to capacity, or that closes the debt, is never cut."""
    need = debt * net_debt - capacity * net_coll
    room = np.maximum(capacity - debt, 0.0)
    return np.where((need <= 0) | (net_debt <= -1.0), 1.0, np.minimum(room / np.where(need > 0, need, 1.0), 1.0))


def apply_flows(state, action: np.ndarray, sizes: FlowSizes, rng: np.random.Generator) -> None:
    """Apply the day's actions to a WorldState in place. Both columns of a position scale together; new USD debt is
    rationed to the pool's cash, as in Simulator._apply_borrower_actions."""
    j = np.flatnonzero(action > 0)
    if len(j) == 0:
        return
    C, D, price, p = state.collateral, state.debt, state.price, state.params
    dv = (D[j] * price).sum(1)
    j, dv = j[dv > 0], dv[dv > 0]
    if len(j) == 0:
        return
    w = (C[j] * price * p.lt).sum(1)
    cap = (C[j] * price * p.ltv).sum(1)
    f = sizes.draw(action[j], dv, np.log(np.maximum(w / dv, 1e-12)), rng)
    f *= limit_scale(dv, cap, f[:, 0], f[:, 1])[:, None]
    new = D[j, 1] * np.maximum(f[:, 1], 0.0)                 # USD column
    avail = max(state.lp_supply - D[:, 1].sum(), 0.0)
    if new.sum() > avail:
        f[:, 1] = np.where(f[:, 1] > 0, f[:, 1] * avail / new.sum(), f[:, 1])
    C[j] *= 1.0 + f[:, :1]
    D[j] *= 1.0 + f[:, 1:]
