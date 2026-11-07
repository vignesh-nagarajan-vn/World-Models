"""Exogenous inputs x_t and regimes for the synthetic world.

Inputs (all observable to the gate):
  0 gas        log gas price (gwei), AR(1)
  1 peg        stablecoin peg deviation (USDC price - 1), AR(1), wide in crises
  2 vol_index  drives the CEX return volatility: sigma_t = sigma0 * exp(vol_index_t)
  3 spur_a     = vol_index + regime-specific offset and noise  (spurious: correlated in-regime)
  4 spur_b     = regime-specific coefficient * gas + noise      (spurious: unstable coefficient)
  5 spur_c     pure noise
Only 0, 1, 2 enter the true mechanism. The causal set is {gas, peg, vol_index};
the sparse gate is expected to recover it and to drop 3, 4, 5. The innovation
of the CEX return itself is not an input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

INPUT_NAMES = ["gas", "peg", "vol_index", "spur_a", "spur_b", "spur_c"]
CAUSAL_INPUTS = [0, 1, 2]


@dataclass
class Regime:
    name: str
    gas_mean: float = 3.5          # log gwei
    gas_sd: float = 0.3
    peg_sd: float = 0.0005
    peg_mean: float = 0.0
    vol_mean: float = 0.0          # log vol multiplier
    vol_sd: float = 0.25
    drift: float = 0.0             # CEX log drift per step (applied through the true price process, synthetic_world.world_in_regime)
    spur_a_offset: float = 0.0
    spur_a_noise: float = 0.3
    spur_b_coef: float = 1.0
    spur_b_noise: float = 0.3
    ar: float = 0.9


DEFAULT_REGIMES: Dict[str, Regime] = {
    "calm_2021": Regime("calm_2021", gas_mean=4.3, vol_mean=-0.1, spur_a_offset=0.5, spur_b_coef=1.0),
    "calm_2023": Regime("calm_2023", gas_mean=3.2, vol_mean=-0.3, spur_a_offset=-0.5, spur_b_coef=-1.0),
    "crisis": Regime("crisis", gas_mean=5.0, gas_sd=0.5, peg_sd=0.01, peg_mean=-0.01, vol_mean=1.0,
                     vol_sd=0.3, drift=-0.0005, spur_a_offset=2.0, spur_b_coef=0.0, spur_b_noise=1.0),
}


def sample_inputs(regime: Regime, T: int, rng: np.random.Generator, x0: np.ndarray | None = None) -> np.ndarray:
    """AR(1) paths of the six inputs, shape [T, 6]."""
    x = np.zeros((T, 6))
    gas, peg, vol = (regime.gas_mean, regime.peg_mean, regime.vol_mean) if x0 is None else (x0[0], x0[1], x0[2])
    s = np.sqrt(1 - regime.ar**2)
    for t in range(T):
        gas = regime.gas_mean + regime.ar * (gas - regime.gas_mean) + s * regime.gas_sd * rng.standard_normal()
        peg = regime.peg_mean + regime.ar * (peg - regime.peg_mean) + s * regime.peg_sd * rng.standard_normal()
        vol = regime.vol_mean + regime.ar * (vol - regime.vol_mean) + s * regime.vol_sd * rng.standard_normal()
        x[t, 0], x[t, 1], x[t, 2] = gas, peg, vol
        x[t, 3] = vol + regime.spur_a_offset + regime.spur_a_noise * rng.standard_normal()
        x[t, 4] = regime.spur_b_coef * (gas - regime.gas_mean) + regime.spur_b_noise * rng.standard_normal()
        x[t, 5] = rng.standard_normal()
    return x
