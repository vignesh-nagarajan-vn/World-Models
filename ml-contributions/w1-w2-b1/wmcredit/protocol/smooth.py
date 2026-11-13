"""Smoothed liquidation threshold with a stated tolerance (math item M3, part 1).

The exact protocol layer liquidates a position when its health factor drops
below 1, an indicator 1[HF < 1]. For gradient-based training of the agent
layer the indicator is replaced by a logistic ramp in the log health factor:

    s_h(x) = sigmoid(-x / h),   x = log HF,   so  s_h(x) -> 1[x < 0]  as h -> 0.

Two tolerance statements, both checked numerically in `tests/test_smooth.py`
and in `smooth_checks()` below. The reviewed statements, with proofs and the
constants used here, are in math-derivations/model-layer-guarantees.md.

Proposition S1 (outcome error). For any weights w_i >= 0 (collateral at risk
per position) and any d > 0,

    | sum_i w_i 1[x_i < 0] - sum_i w_i s_h(x_i) |
        <= (1/2) sum_{i: |x_i| < d} w_i  +  W * sigmoid(-d / h),      W = sum_i w_i,

because |1[x < 0] - s_h(x)| = sigmoid(-|x| / h) <= 1/2. If the weights have a
density at most rho near the threshold (no wall at HF = 1), the first term is
at most rho d, and choosing d = h log(W / (rho h)) gives an error of at most
rho h (1 + log(W / (rho h))): linear in h up to a log.

Proposition S2 (map error, feeds M1). Let V_mu(D) = mu((-inf, D]) be the
forced-sale curve and V_mu^h(D) = int sigmoid((D - x) / h) dmu(x) its smoothed
version. If mu has a density at most rho then

    eta_h = sup_D |V_mu(D) - V_mu^h(D)| <= rho h log 2,

because the error at D is a difference of two nonnegative terms, one from
mass below D and one from mass above, each at most rho * int_0^inf
sigmoid(-u / h) du = rho h log 2. A block of uniform density attains it.
Theorem 1 of M1 then bounds the smoothed cascade:
|D*_mu - D*_{mu^h}| <= L_phi eta_h / (1 - lambda_bar). An atom of mass m puts
eta_h at m / 2 or more for every h, which is why the model's map is the one to
smooth (Corollary 1 of M1).

Both results are elementary; they are stated so that the paper can say the
protocol layer is exact up to a tolerance that the experiments set.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def smooth_indicator(log_hf: np.ndarray, h: float) -> np.ndarray:
    """Differentiable liquidation indicator s_h(log HF)."""
    return 1.0 / (1.0 + np.exp(np.clip(np.asarray(log_hf, float) / h, -60, 60)))


def exact_indicator(log_hf: np.ndarray) -> np.ndarray:
    return (np.asarray(log_hf, float) < 0).astype(float)


def outcome_error_bound(log_hf: np.ndarray, w: np.ndarray, h: float, d: float) -> float:
    """Right-hand side of Proposition S1."""
    x, w = np.asarray(log_hf, float), np.asarray(w, float)
    near = 0.5 * w[np.abs(x) < d].sum()
    return float(near + w.sum() / (1.0 + math.exp(d / h)))


def outcome_error(log_hf: np.ndarray, w: np.ndarray, h: float) -> float:
    x, w = np.asarray(log_hf, float), np.asarray(w, float)
    return float(abs((w * exact_indicator(x)).sum() - (w * smooth_indicator(x, h)).sum()))


def smoothed_forced_sale_curve(drops: np.ndarray, masses: np.ndarray, D: np.ndarray, h: float) -> np.ndarray:
    """V_mu^h(D) for a discrete map (drops x_i, masses m_i)."""
    D = np.atleast_1d(np.asarray(D, float))
    z = (D[:, None] - np.asarray(drops, float)[None, :]) / h
    return (np.asarray(masses, float)[None, :] / (1.0 + np.exp(-np.clip(z, -60, 60)))).sum(1)


def exact_forced_sale_curve(drops: np.ndarray, masses: np.ndarray, D: np.ndarray) -> np.ndarray:
    D = np.atleast_1d(np.asarray(D, float))
    return ((np.asarray(drops, float)[None, :] <= D[:, None]) * np.asarray(masses, float)[None, :]).sum(1)


def map_error_bound(rho: float, h: float) -> float:
    """Proposition S2: eta_h <= rho h log 2 for a map with density <= rho."""
    return rho * h * math.log(2.0)


def smooth_checks(seed: int = 20261105, n_cases: int = 60) -> dict:
    """Numerical checks of S1 and S2 on random books; returns worst ratios."""
    rng = np.random.default_rng(seed)
    worst_s1 = worst_s2 = 0.0
    for _ in range(n_cases):
        n = int(rng.integers(50, 400))
        h = float(10 ** rng.uniform(-3, -1))
        x = rng.normal(0, 0.3, n)
        w = rng.exponential(1.0, n)
        d = float(h * rng.uniform(1, 8))
        err, bound = outcome_error(x, w, h), outcome_error_bound(x, w, h, d)
        worst_s1 = max(worst_s1, err / bound if bound > 0 else 0.0)
        # S2: density-bounded map, approximated by many small atoms on a grid
        # with total mass rho * width per unit length (the atom spacing is far
        # below h so the discrete map is within rho*spacing of the density).
        rho = float(rng.uniform(0.2, 3.0))
        width = float(rng.uniform(1.0, 3.0))
        spacing = h / 20.0
        drops = np.arange(0.0, width, spacing)
        masses = np.full(len(drops), rho * spacing)
        grid = np.linspace(-0.5, width + 0.5, 600)
        eta = np.max(np.abs(exact_forced_sale_curve(drops, masses, grid) - smoothed_forced_sale_curve(drops, masses, grid, h)))
        # discretisation slack: the step function of atoms differs from the
        # density's cdf by at most one atom's mass.
        worst_s2 = max(worst_s2, (eta - rho * spacing) / map_error_bound(rho, h))
    return {"S1_max_error_over_bound": worst_s1, "S2_max_eta_over_bound": worst_s2,
            "pass": worst_s1 <= 1.0 + 1e-9 and worst_s2 <= 1.0 + 1e-9}


if __name__ == "__main__":
    print(smooth_checks())
