"""Hand-coded agent-based simulator in the style of Kao et al. (2020) (B1).

Same exact protocol layer, but agents follow fixed rules with hand-set
parameters, no latent types and nothing learned from per-address actions:
  borrowers:   top up by a fixed fraction when HF < hf_topup with probability
               p_topup per step; repay when HF < hf_repay; otherwise nothing
  liquidators: liquidate every eligible position whose bonus exceeds slippage
               plus a fixed gas cost (deterministic)
  arbitrageur: closes the whole DEX-CEX gap beyond the fee
  prices:      GBM with constant volatility calibrated to the training window
The only calibration is a coarse grid over (hf_topup, p_topup, sigma) to match
the training window's liquidation rate and action frequency, which is how
such simulators are tuned in practice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..sim.simulator import Simulator, WorldConfig, aggregates
from ..agents.liquidator import profit_inputs_for
from ..agents.arbitrageur import _trade_for_fraction


@dataclass
class RuleBorrower:
    hf_topup: float = 1.10
    p_topup: float = 0.3
    topup_frac: float = 0.25
    hf_repay: float = 1.05
    p_repay: float = 0.2
    repay_frac: float = 0.2

    def act(self, z, x, rng):
        log_hf = z[:, 0]
        n = len(log_hf)
        action = np.zeros(n, int); frac = np.full(n, 0.5)
        u = rng.random(n)
        top = (log_hf < math.log(self.hf_topup)) & (u < self.p_topup)
        rep = (log_hf < math.log(self.hf_repay)) & ~top & (u < self.p_topup + self.p_repay)
        action[top] = 1; frac[top] = self.topup_frac
        action[rep] = 2; frac[rep] = self.repay_frac
        return action, frac


@dataclass
class RuleLiquidator:
    gas_units: float = 400_000.0

    def profit_inputs(self, i, state, gas_usd_per_unit):
        return profit_inputs_for(i, state, gas_usd_per_unit, float(state.params.bonus[0]), state.params.close_factor)

    def decide(self, net, gas_unit, x, rng):
        return net - self.gas_units * gas_unit > 0


@dataclass
class RuleArbitrageur:
    fee: float = 0.003

    def act(self, gap, state, gas_price_gwei, x, rng):
        if abs(gap) <= self.fee:
            return 0.0
        return _trade_for_fraction(state, gap, 1.0)


@dataclass
class GBMPrice:
    sigma: float = 0.012
    psi: float = -0.5

    def sample(self, x, flow, rng):
        return self.psi * flow + self.sigma * rng.standard_normal()


class ABMBaseline:
    name = "abm"

    def __init__(self, cfg: WorldConfig = WorldConfig()):
        self.cfg = cfg
        self.borrower = RuleBorrower(); self.liquidator = RuleLiquidator(); self.arbitrageur = RuleArbitrageur(); self.price = GBMPrice()

    def simulator(self) -> Simulator:
        return Simulator(self.cfg, self.borrower, self.liquidator, self.arbitrageur, self.price, gate=None)

    def calibrate(self, train_logs: list, state0, X_train: np.ndarray, seed: int = 0, verbose: bool = False):
        """Coarse grid on (hf_topup, p_topup) and sigma from returns, matching
        the training window's mean liquidation count and action rate."""
        A = aggregates(train_logs)
        target_liq = A[:, 1].mean()
        target_act = np.mean([(l.action != 0).mean() for l in train_logs])
        self.price.sigma = float(np.std([l.ret for l in train_logs]))
        # liquidation rate among eligible position-steps, to set the gas-unit rule
        elig = sum(int(l.eligible.sum()) for l in train_logs); liqd = sum(int(l.liquidated.sum()) for l in train_logs)
        target_liq_rate = liqd / max(elig, 1)
        best, best_err = None, np.inf
        for hf in (1.03, 1.05, 1.1, 1.2):
            for p in (0.02, 0.05, 0.2, 0.5):
                for gas_units in (2e5, 4e5, 8e5):
                    self.borrower.hf_topup, self.borrower.p_topup, self.liquidator.gas_units = hf, p, gas_units
                    st = state0.copy(); rng = np.random.default_rng(seed)
                    logs = self.simulator().run(st, X_train[: min(400, len(X_train))], rng)
                    B = aggregates(logs)
                    act_rate = np.mean([(l.action != 0).mean() for l in logs])
                    e2 = sum(int(l.eligible.sum()) for l in logs); l2 = sum(int(l.liquidated.sum()) for l in logs)
                    err = abs(np.log((B[:, 1].mean() + 0.01) / (target_liq + 0.01))) + abs(np.log((act_rate + 1e-3) / (target_act + 1e-3))) \
                        + abs((l2 / max(e2, 1)) - target_liq_rate)
                    if verbose:
                        print(f"abm grid hf={hf} p={p} gas={gas_units:.0e} err={err:.3f}")
                    if err < best_err:
                        best, best_err = (hf, p, gas_units), err
        self.borrower.hf_topup, self.borrower.p_topup, self.liquidator.gas_units = best
        return self

    def with_price_path(self, eps):
        from ..agents.price_process import ReplayPriceProcess
        c = ABMBaseline(self.cfg)
        c.borrower, c.liquidator, c.arbitrageur = self.borrower, self.liquidator, self.arbitrageur
        c.price = ReplayPriceProcess(eps, self.price.psi)
        return c

    def rollout(self, state, X, n_samples=20, seed=0, params=None):
        from ..world_model import outcomes_of
        out = []
        sim = self.simulator()
        for s in range(n_samples):
            st = state.copy()
            if params is not None:
                st.params = params.copy()
            logs = sim.run(st, X, np.random.default_rng(seed + 1000 * s))
            out.append(outcomes_of(logs, state.debt[:, 1].sum(), state.bad_debt))
        return np.array(out)
