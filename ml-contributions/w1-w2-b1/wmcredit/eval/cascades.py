"""Cascade definitions and the M1 inputs estimated from data.

  cluster_cascades(events, gap)  liquidation events (step, volume) clustered
                                 into cascades separated by a quiet gap fixed
                                 before looking at results (methodology RQ3)
  liquidation_map(state)         (drop, mass) per position from the fast layer
  forced_sale_curve(map, D)      V_mu(D)
  map_error(map_a, map_b)        eta = sup_D |V_a - V_b| (Kolmogorov distance)
  lambda_hat(map, L_phi, lo, hi) L_phi times the max smoothed density of the
                                 map on [lo, hi], the local branching ratio
  least_fixed_point(map, shock, phi)  D* by the round-by-round iteration
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from ..protocol import fast


def cluster_cascades(events: np.ndarray, quiet_gap: int = 6) -> np.ndarray:
    """events: [m, 2] of (step, volume). Returns cascade sizes (summed volume)
    for clusters whose consecutive events are at most `quiet_gap` steps apart."""
    if len(events) == 0:
        return np.zeros(0)
    ev = events[np.argsort(events[:, 0])]
    sizes, cur, last = [], 0.0, None
    for t, v in ev:
        if last is not None and t - last > quiet_gap:
            sizes.append(cur); cur = 0.0
        cur += v; last = t
    sizes.append(cur)
    return np.array(sizes)


def cascade_counts(events: np.ndarray, quiet_gap: int = 6) -> np.ndarray:
    if len(events) == 0:
        return np.zeros(0)
    ev = events[np.argsort(events[:, 0])]
    counts, cur, last = [], 0, None
    for t, _ in ev:
        if last is not None and t - last > quiet_gap:
            counts.append(cur); cur = 0
        cur += 1; last = t
    counts.append(cur)
    return np.array(counts)


def liquidation_map(collateral, debt, price, params: fast.MarketParams) -> np.ndarray:
    x = fast.liquidation_drop(collateral, debt, price, params.lt, asset=0)
    mass = params.close_factor * debt[:, 1] * price[1] * (1 + params.bonus[0]) / price[0]
    ok = np.isfinite(x) & (mass > 0)
    return np.stack([x[ok], mass[ok]], 1)


def forced_sale_curve(m: np.ndarray, D: np.ndarray) -> np.ndarray:
    D = np.atleast_1d(np.asarray(D, float))
    return ((m[:, 0][None, :] <= D[:, None]) * m[:, 1][None, :]).sum(1)


def map_error(ma: np.ndarray, mb: np.ndarray, lo: float = -np.inf) -> float:
    """sup over D >= lo of |V_a(D) - V_b(D)|. The point lo itself is always
    evaluated, so a constant offset on [lo, inf) from atoms below lo counts."""
    pts = np.unique(np.concatenate([ma[:, 0], mb[:, 0]]))
    if np.isfinite(lo):
        pts = np.concatenate([[lo], pts[pts > lo]])
    if len(pts) == 0:
        return 0.0
    lpts = np.maximum(pts - 1e-12, lo) if np.isfinite(lo) else pts - 1e-12
    right = np.abs(forced_sale_curve(ma, pts) - forced_sale_curve(mb, pts))
    left = np.abs(forced_sale_curve(ma, lpts) - forced_sale_curve(mb, lpts))
    return float(max(right.max(), left.max()))


def smoothed_density(m: np.ndarray, grid: np.ndarray, h: float) -> np.ndarray:
    z = (grid[:, None] - m[:, 0][None, :]) / h
    return (m[:, 1][None, :] * np.exp(-0.5 * z * z)).sum(1) / (h * np.sqrt(2 * np.pi))


def lambda_hat(m: np.ndarray, L_phi: float, lo: float, hi: float, h: float = 0.01) -> float:
    grid = np.linspace(lo, hi, max(int((hi - lo) / (h / 2)) + 2, 10))
    return float(L_phi * smoothed_density(m, grid, h).max())


def least_fixed_point(m: np.ndarray, shock: float, phi: Callable[[float], float], max_rounds: int | None = None) -> float:
    """Round-by-round iteration D <- shock + phi(V(D)) from D = shock. For a
    finite book every productive round absorbs at least one atom, so at most
    len(m) + 1 rounds are needed; hitting the cap is an error, not a result."""
    if max_rounds is None:
        max_rounds = len(m) + 2
    D = shock
    for _ in range(max_rounds):
        V = float(forced_sale_curve(m, np.array([D]))[0])
        D_new = shock + phi(V)
        if D_new <= D + 1e-12:
            return D
        D = D_new
    raise RuntimeError(f"least_fixed_point did not converge in {max_rounds} rounds")


# ---- smoothed map (Corollary 1 of M1): Gaussian-kernel smoothing of a discrete book
def smoothed_forced_sale_curve(m: np.ndarray, D: np.ndarray, h: float) -> np.ndarray:
    from math import erf
    D = np.atleast_1d(np.asarray(D, float))
    z = (D[:, None] - m[:, 0][None, :]) / (h * np.sqrt(2.0))
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z))
    return (m[:, 1][None, :] * Phi).sum(1)


def smoothed_map_error(m: np.ndarray, h: float, grid: np.ndarray) -> float:
    """eta = sup_D |V_m(D) - V_m^h(D)| on a grid (at least half the largest atom)."""
    return float(np.max(np.abs(forced_sale_curve(m, grid) - smoothed_forced_sale_curve(m, grid, h))))


def corollary1_bound(m_true: np.ndarray, m_model: np.ndarray, shock: float, L_phi: float, h: float = 0.01) -> dict:
    """Corollary 1 of M1 with the smoothed map mu^h in the middle: both books
    are compared with mu^h (smoothing of the true book), T_{mu^h} is Lipschitz
    with constant lambda_h = L_phi * max density of mu^h on [shock, D*_h + r_h],
    r_h resolved by iteration, and |D*_true - D*_model| <= L_phi (eta_1 + eta_2) / (1 - lambda_h).
    Linear impact phi(v) = L_phi v. Returns the pieces and the bound (inf if supercritical)."""
    xs = np.concatenate([m_true[:, 0], m_model[:, 0]])
    grid = np.linspace(min(shock, xs.min()) - 6 * h, xs.max() + 6 * h, 4000)
    eta1 = smoothed_map_error(m_true, h, grid)
    eta2 = float(np.max(np.abs(forced_sale_curve(m_model, grid) - smoothed_forced_sale_curve(m_true, grid, h))))
    eta = max(eta1, eta2)
    # D*_h by iteration on the smoothed map
    D = shock
    for _ in range(10000):
        D_new = shock + L_phi * float(smoothed_forced_sale_curve(m_true, np.array([D]), h)[0])
        if D_new <= D + 1e-12:
            break
        D = D_new
    D_h = D
    lam, r = None, None
    for _ in range(100):
        r_try = L_phi * eta / (1 - (lam if lam is not None else 0.0)) if (lam is None or lam < 1) else np.inf
        if not np.isfinite(r_try):
            break
        lam_new = lambda_hat(m_true, L_phi, shock, D_h + r_try, h)
        if lam is not None and lam_new <= lam + 1e-12:
            r = L_phi * eta / (1 - lam)
            break
        lam = lam_new
        if lam >= 1:
            break
    sub = lam is not None and lam < 1 and r is not None
    return {"eta1": eta1, "eta2": eta2, "lambda_h": float(lam) if lam is not None else float("inf"), "D_h": float(D_h),
            "bound": float(L_phi * (eta1 + eta2) / (1 - lam)) if sub else float("inf"), "subcritical": bool(sub)}
