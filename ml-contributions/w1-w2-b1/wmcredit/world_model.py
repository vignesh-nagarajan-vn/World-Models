"""The composed three-layer world model (exact protocol + learned agents +
sparse exogenous gate), with the rollouts the experiments need.

  rollout(state, X, n_samples)          outcome samples over a horizon
  composition_and_behavior(...)         RQ1 estimands with the fitted policies
                                        (M2: C = mu(theta', pi_hat) - mu(theta, pi_hat))
  cascade(state, shock)                 one-shot cascade size for RQ3 / M1 checks
Outcomes per rollout: liquidated volume (USD), bad debt, mean utilization,
borrow volume (debt growth), number of liquidations, max drawdown of the
oracle price.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .protocol import fast
from .sim.simulator import Simulator, WorldConfig, WorldState, StepLog, aggregates
from .agents.exogate import SparseGate

OUTCOMES = ["liq_volume", "bad_debt", "utilization", "borrow_volume", "n_liq", "max_drawdown"]


def outcomes_of(logs: List[StepLog], debt0: float, bad0: float = 0.0) -> np.ndarray:
    """Window outcomes: liquidated volume, bad-debt increment over the window
    (bad0 = cumulative bad debt at the window start), mean utilization, debt
    growth, number of liquidations, max drawdown of the oracle price."""
    a = aggregates(logs)
    liq = a[:, 0].sum(); bad = a[-1, 8] - bad0; util = a[:, 4].mean(); borrow = a[-1, 6] - debt0; n_liq = a[:, 1].sum()
    px = np.array([l.cex_price for l in logs])
    dd = float(np.max(1 - px / np.maximum.accumulate(px))) if len(px) else 0.0
    return np.array([liq, bad, util, borrow, n_liq, dd])


@dataclass
class WorldModel:
    cfg: WorldConfig
    borrower: object
    liquidator: object
    arbitrageur: object
    price: object
    gate: Optional[SparseGate]
    types: Optional[np.ndarray] = None       # per-address types (posterior mode) for known addresses
    protocol: Optional[object] = None        # None = exact rules; a protocol.learned.LearnedProtocol for the ablation

    def simulator(self) -> Simulator:
        b = self.borrower
        if self.types is not None and hasattr(b, "act"):
            types = self.types

            class _Typed:
                def act(_s, z, x, rng):
                    n = z.shape[0]
                    tt = types if len(types) == n else rng.choice(len(types), size=n)
                    return b.act(z, x, rng, types=tt if len(types) == n else types[tt])
            borrower = _Typed()
        else:
            borrower = b
        if self.protocol is not None:
            from .protocol.learned import LearnedProtocolSimulator
            return LearnedProtocolSimulator(self.protocol, self.cfg, borrower, self.liquidator, self.arbitrageur, self.price, self.gate)
        return Simulator(self.cfg, borrower, self.liquidator, self.arbitrageur, self.price, self.gate)

    def with_price_path(self, eps: np.ndarray) -> "WorldModel":
        """Copy of the model whose price process replays realised exogenous
        innovations, keeping the model's own fitted impact coefficient psi. Every
        rollout still puts a borrower with a history back at the window start."""
        from .agents.price_process import ReplayPriceProcess
        psi = float(getattr(self.price, "psi", 0.0)) if not hasattr(self.price, "fitted") else float(self.price.fitted.get("psi", 0.0))
        return WorldModel(self.cfg, self.borrower, self.liquidator, self.arbitrageur, ReplayPriceProcess(eps, psi, getattr(self.borrower, "reset", None)), self.gate, self.types, self.protocol)

    def rollout(self, state: WorldState, X: np.ndarray, n_samples: int = 20, seed: int = 0,
                params: Optional[fast.MarketParams] = None) -> np.ndarray:
        """Outcome samples [n_samples, len(OUTCOMES)] over the exogenous path X,
        optionally under different protocol parameters (the intervention)."""
        out = []
        sim = self.simulator()
        for s in range(n_samples):
            st = state.copy()
            if params is not None:
                st.params = params.copy()
            rng = np.random.default_rng(seed + 1000 * s)
            logs = sim.run(st, X, rng)
            out.append(outcomes_of(logs, state.debt[:, 1].sum(), state.bad_debt))
        return np.array(out)

    def composition_and_behavior(self, state: WorldState, X: np.ndarray, params_old: fast.MarketParams,
                                 params_new: fast.MarketParams, observed: np.ndarray, placebo_residuals: Optional[np.ndarray],
                                 n_samples: int = 20, seed: int = 0) -> Dict[str, np.ndarray]:
        """M2 estimators on the realised exogenous path:
        C_hat = mu(theta', pi_hat) - mu(theta, pi_hat), R_e = Y - mu(theta', pi_hat),
        B_hat = R_e - mean placebo residual."""
        s_old = self.rollout(state, X, n_samples, seed, params_old)
        s_new = self.rollout(state, X, n_samples, seed, params_new)
        mu_old, mu_new = s_old.mean(0), s_new.mean(0)
        C = mu_new - mu_old
        # Monte Carlo error of C_hat: the two rollouts are paired (same seeds and
        # replayed innovations, common random numbers), so use the paired difference
        C_se = np.sqrt((s_new - s_old).var(0, ddof=1) / n_samples)
        R = observed - mu_new
        B = R - (placebo_residuals.mean(0) if placebo_residuals is not None and len(placebo_residuals) else 0.0)
        return {"composition": C, "composition_se": C_se, "residual": R, "behavioral": B, "mu_old": mu_old, "mu_new": mu_new}

    # ---- one-shot cascade (M1 objects) -----------------------------------------
    def liquidation_map(self, state: WorldState) -> np.ndarray:
        """(drop_i, mass_i): liquidation drop in log price per position and the
        collateral it would force-sell (close factor x debt x (1+bonus) / price)."""
        p = state.params
        x = fast.liquidation_drop(state.collateral, state.debt, state.price, p.lt, asset=0)
        mass = p.close_factor * state.debt[:, 1] * state.price[1] * (1 + p.bonus[0]) / state.price[0]
        mass = np.minimum(mass, state.collateral[:, 0])        # the seizure is capped at the ETH balance (fast.apply_liquidation)
        ok = np.isfinite(x)
        return np.stack([x[ok], mass[ok]], 1)

    def transmitted_impact(self, state: WorldState):
        """The price-impact map phi that reaches liquidation eligibility once
        arbitrage has resolved (math-derivations/model-layer-guarantees.md,
        part 2): a DEX sale of v moves the DEX log price by phi_dex(v); closing
        a log gap g on the current reserve X takes about g (1 - f) X / (2 - f)
        ETH, which is sold on the exchange, where the price process moves by
        psi per unit of flow (ETH over the fitted reserve X0). The exchange move
        narrows the remaining gap, so the resolved move is k / (1 + k) * phi_dex(v)
        with k = psi (1 - f) X / ((2 - f) X0). The closing fraction a sets only
        the speed. Returns (phi, L_phi), with
        L_phi = phi'(0) = psi (1 - f) / (X0 (1 + k))."""
        dex = state.dex
        X0 = self.cfg.dex_eth_reserve
        X = dex.x
        f = dex.fee
        psi = abs(float(self.price.fitted.get("psi", 0.0))) if hasattr(self.price, "fitted") else abs(float(getattr(self.price, "psi", 0.0)))
        k = psi * (1.0 - f) * X / ((2.0 - f) * X0)
        coef = k / (1.0 + k)

        def phi(v):
            return coef * dex.log_impact_of_sale(v)
        return phi, coef * (2.0 - f) / X

    def cascade(self, state: WorldState, shock: float, max_rounds: Optional[int] = None) -> Dict[str, float]:
        """Deterministic cascade D* = least fixed point of D = shock + phi(V(D)):
        the quantity Theorem 1 of M1 bounds. Raises if the iteration does not
        converge (a finite book needs at most one round per position)."""
        m = self.liquidation_map(state)
        drops, mass = m[:, 0], m[:, 1]
        phi, L_phi = self.transmitted_impact(state)
        if max_rounds is None:
            max_rounds = len(drops) + 2
        D = shock
        for _ in range(max_rounds):
            V = mass[drops <= D].sum()
            D_new = shock + phi(V)
            if D_new <= D + 1e-12:
                break
            D = D_new
        else:
            raise RuntimeError("cascade iteration did not converge")
        V = mass[drops <= D].sum()
        return {"D_star": float(D), "sold": float(V), "L_phi": float(L_phi)}
