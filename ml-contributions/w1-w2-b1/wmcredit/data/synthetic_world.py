"""Synthetic ground-truth world for validating W2 and B1 end to end.

Everything in the true world is in the model family or hand-set:
  - the exact protocol rules (float fast path of W1), Aave v2 parameters
  - a book of n positions with heterogeneous health factors
  - three true borrower types (cautious / passive / leverage-seeking)
  - a true profit-gated liquidator (gas 450k units, margin 15 USD, slope 0.08)
  - a true arbitrageur (closes about 80% of the gap, less when gas is high)
  - a true price process (vol driven by the vol index, permanent impact psi)
  - six exogenous inputs, three causal and three spurious (sim/exogenous.py)
Regimes: two calm pre-crisis regimes for training, one crisis for holding out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..protocol import fast
from ..sim.amm import ConstantProductPool
from ..sim.exogenous import DEFAULT_REGIMES, Regime, sample_inputs
from ..sim.simulator import Simulator, WorldConfig, WorldState, StepLog
from ..agents.borrower import TrueBorrower, default_true_borrower
from ..agents.liquidator import TrueLiquidator
from ..agents.arbitrageur import TrueArbitrageur
from ..agents.price_process import TruePriceProcess
from ..agents.exogate import SparseGate


def aave_v2_params() -> fast.MarketParams:
    return fast.MarketParams(["ETH", "USDC"], ltv=np.array([0.80, 0.0]), lt=np.array([0.825, 0.0]),
                             bonus=np.array([0.05, 0.0]), close_factor=0.5,
                             optimal_u=np.array([0.9]), base_rate=np.array([0.0]), slope1=np.array([0.04]),
                             slope2=np.array([0.60]), reserve_factor=np.array([0.10]))


def build_book(n: int, rng: np.random.Generator, eth_price: float = 2000.0, params=None,
               hf_mix=((1.03, 1.25, 0.35), (1.25, 1.8, 0.4), (1.8, 4.0, 0.25))) -> WorldState:
    """n positions: ETH collateral lognormal, debt set from a target health factor
    drawn from a mixture of uniform bands (share in the third entry)."""
    p = params or aave_v2_params()
    coll = np.zeros((n, 2)); debt = np.zeros((n, 2))
    coll[:, 0] = np.exp(rng.normal(np.log(8.0), 1.0, n))
    bands = np.array([b[2] for b in hf_mix]); bands /= bands.sum()
    which = rng.choice(len(hf_mix), size=n, p=bands)
    hf = np.array([rng.uniform(hf_mix[w][0], hf_mix[w][1]) for w in which])
    debt[:, 1] = coll[:, 0] * eth_price * p.lt[0] / hf
    cfg = WorldConfig()
    dex = ConstantProductPool(cfg.dex_eth_reserve, cfg.dex_eth_reserve * eth_price)
    lp_supply = 1.4 * debt[:, 1].sum()
    return WorldState(coll, debt, np.array([eth_price, 1.0]), eth_price, dex, p, lp_supply)


@dataclass
class TrueWorld:
    cfg: WorldConfig
    borrower: TrueBorrower
    liquidator: TrueLiquidator
    arbitrageur: TrueArbitrageur
    price: TruePriceProcess
    gate: SparseGate

    def simulator(self) -> Simulator:
        return Simulator(self.cfg, self.borrower, self.liquidator, self.arbitrageur, self.price, self.gate)

    def with_price_path(self, eps) -> "TrueWorld":
        from ..agents.price_process import ReplayPriceProcess
        return TrueWorld(self.cfg, self.borrower, self.liquidator, self.arbitrageur, ReplayPriceProcess(eps, self.price.psi), self.gate)


def make_true_world(n: int, seed: int = 0) -> Tuple[TrueWorld, WorldState]:
    rng = np.random.default_rng(seed)
    state = build_book(n, rng)
    world = TrueWorld(WorldConfig(), default_true_borrower(n, rng), TrueLiquidator(), TrueArbitrageur(),
                      TruePriceProcess(), SparseGate(mode="dense"))
    return world, state


def world_in_regime(world: TrueWorld, regime: Regime) -> TrueWorld:
    """The true world with the regime's CEX drift in its price process."""
    import dataclasses
    return dataclasses.replace(world, price=dataclasses.replace(world.price, drift=regime.drift))


def run_regime(world: TrueWorld, state: WorldState, regime: Regime, T: int, seed: int) -> Tuple[List[StepLog], WorldState]:
    rng = np.random.default_rng(seed)
    X = sample_inputs(regime, T, rng)
    sim = world_in_regime(world, regime).simulator()
    logs = sim.run(state, X, rng)
    return logs, state


def generate_training_regimes(n: int = 300, T: int = 1200, seed: int = 0,
                              names=("calm_2021", "calm_2023")) -> Dict[str, dict]:
    """Each training regime starts from a fresh draw of the same book
    distribution (the same addresses keep their types), so the regimes
    differ in exogenous conditions, not in the population."""
    world, state0 = make_true_world(n, seed)
    out = {}
    for k, name in enumerate(names):
        rng = np.random.default_rng(seed + 100 + k)
        st = build_book(n, rng)
        logs, st_end = run_regime(world, st, DEFAULT_REGIMES[name], T, seed + 200 + k)
        out[name] = {"logs": logs, "state_end": st_end, "regime_id": k}
    return {"world": world, "regimes": out}
