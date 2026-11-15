"""The measurements M1 predicts (math-derivations/cascade-amplification.md,
"Predictions to test"), written for learned models and not only for the
exact solver. Nothing here is a new claim: each function computes one side of
a statement proved there.

  cascade_case            D* under the true and the model's map, the map error
                          eta, lambda-hat, and the Corollary 1 bound
  breach_shock            Proposition 5: the smallest shock whose cascade
                          reaches a level w
  find_walls              mass concentrations of a map (Proposition 3's walls)
  aggregate_map           the one-atom map an aggregate-state model sees
  matched_aggregate_pair  Proposition 4's construction: two books with the same
                          total debt and total collateral and different local
                          mass near the price
  model_map               the liquidation map a model assigns to a state (with
                          the learned protocol's rules when it has them)

Maps are arrays [n, 2] of (liquidation drop, forced-sale mass), as in
eval/cascades.py. Impact is linear, phi(v) = L v, as in the existing M1 check.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.special import erf

from .cascades import forced_sale_curve, lambda_hat, least_fixed_point, liquidation_map, map_error


def lfp(m: np.ndarray, shock: float, L: float) -> float:
    return least_fixed_point(m, shock, lambda v: L * v) if len(m) else float(shock)


def _smooth_V(m: np.ndarray, D: np.ndarray, h: float) -> np.ndarray:
    z = (np.atleast_1d(D)[:, None] - m[:, 0][None, :]) / (h * np.sqrt(2.0))
    return (m[:, 1][None, :] * 0.5 * (1.0 + erf(z))).sum(1)


def corollary1(m_true: np.ndarray, m_model: np.ndarray, shock: float, L: float, h: float = 0.01, extra: float = 0.0) -> dict:
    """Corollary 1 of M1 with the smoothed true map in the middle (the same
    computation as cascades.corollary1_bound, vectorised). `extra` is a sup
    bound on any further difference between the two cascade maps, such as the
    impact-slope error |L_true - L_model| x total mass; it enters like a shock
    error, as in M3 Proposition P3."""
    xs = np.concatenate([m_true[:, 0], m_model[:, 0]]) if len(m_model) else m_true[:, 0]
    grid = np.linspace(min(shock, xs.min()) - 6 * h, xs.max() + 6 * h, 4000)
    Vh = _smooth_V(m_true, grid, h)
    eta1 = float(np.max(np.abs(forced_sale_curve(m_true, grid) - Vh)))
    eta2 = float(np.max(np.abs((forced_sale_curve(m_model, grid) if len(m_model) else 0.0) - Vh)))
    eta = max(eta1, eta2)
    D = shock
    for _ in range(10000):
        Dn = shock + L * float(_smooth_V(m_true, np.array([D]), h)[0])
        if Dn <= D + 1e-12:
            break
        D = Dn
    lam, r = None, None
    for _ in range(100):
        if lam is not None and lam >= 1:
            break
        r_try = (L * eta + extra) / (1 - (lam or 0.0))
        lam_new = lambda_hat(m_true, L, shock, D + r_try, h)
        if lam is not None and lam_new <= lam + 1e-12:
            r = (L * eta + extra) / (1 - lam)
            break
        lam = lam_new
    sub = lam is not None and lam < 1 and r is not None
    return {"eta1": eta1, "eta2": eta2, "lambda_h": float(lam) if lam is not None else float("inf"), "D_h": float(D),
            "bound": float((L * (eta1 + eta2) + 2 * extra) / (1 - lam)) if sub else float("inf"), "subcritical": bool(sub),
            "radius": float(r) if sub else float("inf")}


def cascade_case(m_true: np.ndarray, m_model: np.ndarray, shock: float, L_true: float, L_model: Optional[float] = None, h: float = 0.01) -> dict:
    """One (state, shock) comparison. `error_map` uses the true impact slope
    for both maps, which is the setting of Theorem 1. `error_full` lets the
    model use its own slope and widens the bound by the slope error."""
    L_model = L_true if L_model is None else L_model
    D_true = lfp(m_true, shock, L_true)
    D_map = lfp(m_model, shock, L_true)
    D_full = lfp(m_model, shock, L_model)
    eta = map_error(m_true, m_model, lo=shock) if len(m_model) else float(forced_sale_curve(m_true, np.array([np.inf]))[0])
    c1 = corollary1(m_true, m_model, shock, L_true, h)
    extra = abs(L_true - L_model) * float(m_model[:, 1].sum()) if len(m_model) else 0.0
    c1f = corollary1(m_true, m_model, shock, L_true, h, extra) if extra > 0 else c1
    return {"shock": float(shock), "D_true": float(D_true), "D_model_map": float(D_map), "D_model_full": float(D_full),
            "error_map": float(abs(D_true - D_map)), "error_full": float(abs(D_true - D_full)), "eta": float(eta),
            "lambda_hat": c1["lambda_h"], "bound_map": c1["bound"], "bound_full": c1f["bound"], "subcritical": c1["subcritical"],
            "radius": c1["radius"], "L_true": float(L_true), "L_model": float(L_model)}


def breach_shock(m: np.ndarray, w: float, L: float, tol: float = 1e-7) -> float:
    """inf{delta : D*(delta) >= w} (Proposition 5). D* is nondecreasing in the
    shock, D*(w) >= w, and D*(delta) <= delta + L x total mass, so the answer
    lies in [w - L M, w] and bisection finds it."""
    M = float(m[:, 1].sum()) if len(m) else 0.0
    lo, hi = w - L * M - 1e-9, w
    if lfp(m, lo, L) >= w:
        return float(lo)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if lfp(m, mid, L) >= w:
            hi = mid
        else:
            lo = mid
    return float(hi)


def find_walls(m: np.ndarray, mass_share: float = 0.05, width: float = 0.01, lo: float = 0.0, max_walls: int = 3) -> List[Tuple[float, float]]:
    """Mass concentrations: windows [w, w + width] above `lo` holding at least
    `mass_share` of the map's mass. Returns (level, mass), heaviest first,
    without overlap."""
    if len(m) == 0:
        return []
    order = np.argsort(m[:, 0])
    x, mass = m[order, 0], m[order, 1]
    total = mass.sum()
    c = np.concatenate([[0.0], np.cumsum(mass)])
    j = np.searchsorted(x, x + width, side="right")
    win = c[j] - c[np.arange(len(x))]
    cand = [(float(win[i]), float(x[i])) for i in range(len(x)) if x[i] > lo and win[i] >= mass_share * total]
    walls = []
    for wm, wx in sorted(cand, reverse=True):
        if all(abs(wx - q) > width for q, _ in walls):
            walls.append((wx, wm))
        if len(walls) >= max_walls:
            break
    return walls


def aggregate_map(m: np.ndarray) -> np.ndarray:
    """The map of the book collapsed to one position. Mass is proportional to
    debt and collateral to mass x e^{drop}, so the aggregate position's drop
    is log(sum m e^x / sum m) and its mass is the total."""
    if len(m) == 0:
        return np.zeros((0, 2))
    M = m[:, 1].sum()
    return np.array([[float(np.log((m[:, 1] * np.exp(m[:, 0])).sum() / M)), float(M)]])


def aggregates_of(m: np.ndarray) -> Tuple[float, float]:
    """(total debt, total collateral) up to constants: sum m and sum m e^x."""
    return float(m[:, 1].sum()), float((m[:, 1] * np.exp(m[:, 0])).sum())


def matched_aggregate_pair(m: np.ndarray, d0: float, t: float, x1: float, x2: float) -> Tuple[np.ndarray, np.ndarray]:
    """Proposition 4's construction for the two statistics an aggregate lending
    state carries (total debt and total collateral). The signed measure
    sigma = 1 at d0, w1 at x1, w2 at x2 has zero total mass and zero total
    collateral, with d0 < x1 < x2. The books m + t sigma+ and m + t sigma-
    agree on both aggregates and differ by mass t near the price."""
    assert d0 < x1 < x2
    w2 = (np.exp(x1) - np.exp(d0)) / (np.exp(x2) - np.exp(x1))
    w1 = -1.0 - w2
    plus = np.concatenate([m, [[d0, t], [x2, t * w2]]])
    minus = np.concatenate([m, [[x1, t * -w1]]])
    return plus, minus


def model_map(model, state) -> np.ndarray:
    """The liquidation map a model assigns to a state: the exact rules, or the
    learned protocol layer's when the model has one."""
    p = state.params
    rules = getattr(model, "protocol", None)
    if rules is not None:
        p = rules.effective_params(p)
    return liquidation_map(state.collateral, state.debt, state.price, p)
