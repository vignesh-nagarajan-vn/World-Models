"""The measurements M3 predicts (math-derivations/model-layer-guarantees.md,
"Predictions to test"), written for learned models and for logged series, not
only for the numpy checks next to the derivation. Nothing here is a new
claim: each function computes one side of a statement proved there, or a
textbook estimator of one of its inputs.

Part 1, smoothing the liquidation threshold (S1 to S4)
  log_hf_after_drop         x_i = log HF of each position after a price drop D
  outcome_smoothing_case    S1: exact and smoothed liquidated collateral at a
                            drop, the error, and the tightest S1 bound over d
  map_smoothing_error       eta_h = sup_D |V - V^h|, exact for a finite book,
                            with the S3 floor and S1 applied at every D
  smoothed_lfp              least fixed point of the smoothed cascade map
  smoothing_cascade_case    exact and smoothed cascade at one shock: D*, the
                            liquidated volume, and M1 Theorem 1's bound with
                            the smoothed map in the role of mu

Part 2, price impact from the pool and arbitrage (P1 to P4)
  pool_impact, transmission_k, transmitted_slope, p2_impact
                            phi_dex, k, L_phi and phi of P1 and P2
  resolved_impact           the exchange move once arbitrage has resolved,
                            round by round on an exact pool, with a dead zone
  impulse_response          the same quantity read off a model's own simulator
  reserve_path              the pool reserve at each step, rebuilt from logs
  p2_slope_regression       the check M3 names for P2: returns after sales on
                            sale size over pool depth, with an optional control
                            for the gap the sale did not cause
  p2_dead_zone_regression   P2 with the dead zone: the sale's and the rest of
                            the gap's coefficients, inside and outside it
  fit_dead_zone             tau from the (gap, trade) series
  dead_zone_shock_error     k tau / (1 + k)
  p3_cascade_case           P3: cascade under the resolved impact against the
                            cascade under P2's phi, with the bound
  capacity_c_star, marginal_sell_price, capacity_check
                            P4: each liquidation sale against c*
  RecordingPool, RecordingLiquidator, instrument
                            record the pool state each liquidation saw, without
                            touching the simulator

Maps are arrays [n, 2] of (liquidation drop, forced-sale mass), as in
eval/cascades.py. The smoothing kernel of Part 1 is the logistic one of
protocol/smooth.py. The middle map of p3_cascade_case is the Gaussian-smoothed
one of eval/cascades.py, so its lambda-hat is the number the M1 code reports.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import erf, expit

from ..sim.amm import ConstantProductPool
from .cascades import forced_sale_curve, least_fixed_point
from .tails import _z

LOG2 = math.log(2.0)


# ======================================================================== part 1
def _merge_atoms(m: np.ndarray) -> np.ndarray:
    """Positions with the same drop form one atom (S3 is about atoms)."""
    m = np.asarray(m, float).reshape(-1, 2)
    if len(m) == 0:
        return m
    x, inv = np.unique(m[:, 0], return_inverse=True)
    return np.stack([x, np.bincount(inv, weights=m[:, 1], minlength=len(x))], 1)


def log_hf_after_drop(m: np.ndarray, D: float) -> np.ndarray:
    """log HF of each position after the collateral price falls by D in log
    terms. With one collateral asset and stable debt, HF is proportional to
    the price, so log HF = drop_i - D (M1 Proposition 7)."""
    return np.asarray(m, float).reshape(-1, 2)[:, 0] - float(D)


def smoothed_curve(m: np.ndarray, D, h: float) -> np.ndarray:
    """V^h(D) = sum_i m_i sigmoid((D - x_i) / h), the logistic smoothing of S2."""
    m = np.asarray(m, float).reshape(-1, 2)
    D = np.atleast_1d(np.asarray(D, float))
    return (m[:, 1][None, :] * expit((D[:, None] - m[:, 0][None, :]) / h)).sum(1)


def smoothed_density(m: np.ndarray, D, h: float) -> np.ndarray:
    """Density of the smoothed map: sum_i m_i s(1 - s) / h, s = sigmoid((D - x_i) / h)."""
    m = np.asarray(m, float).reshape(-1, 2)
    D = np.atleast_1d(np.asarray(D, float))
    s = expit((D[:, None] - m[:, 0][None, :]) / h)
    return (m[:, 1][None, :] * s * (1.0 - s)).sum(1) / h


def s1_bound(x: np.ndarray, w: np.ndarray, h: float, d: float) -> float:
    """Right-hand side of Proposition S1 for log health factors x and weights w."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    return float(0.5 * w[np.abs(x) < d].sum() + w.sum() * expit(-d / h))


def outcome_smoothing_case(m: np.ndarray, D: float, h: float, d_multiples: Sequence[float] = (0.5, 1, 2, 4, 8, 16)) -> dict:
    """S1 at one price drop, with no feedback: the collateral the exact rule
    liquidates, the amount the smoothed rule does, their gap, and the S1 bound
    at d = c h for each c in `d_multiples` (the bound holds for every d, so the
    smallest is reported). `near_share` is the mass within the best d of the
    threshold over the total."""
    m = np.asarray(m, float).reshape(-1, 2)
    x, w = log_hf_after_drop(m, D), m[:, 1]
    W = float(w.sum())
    exact = float(w[x <= 0].sum())                  # V(D) counts x_i <= D; the edge has |error| = 1/2 either way
    smooth = float((w * expit(-x / h)).sum())
    bounds = [s1_bound(x, w, h, c * h) for c in d_multiples]
    j = int(np.argmin(bounds))
    return {"D": float(D), "h": float(h), "exact": exact, "smoothed": smooth, "error": abs(exact - smooth),
            "bound": float(bounds[j]), "d_best": float(d_multiples[j] * h), "total": W,
            "near_share": float(w[np.abs(x) < d_multiples[j] * h].sum() / W) if W > 0 else 0.0,
            "ok": bool(abs(exact - smooth) <= bounds[j] * (1 + 1e-9) + 1e-12)}


def map_smoothing_error(m: np.ndarray, h: float, lo: float = -np.inf, d_multiples: Sequence[float] = (0.5, 1, 2, 4, 8, 16)) -> dict:
    """eta_h = sup over D >= lo of |V(D) - V^h(D)| for a finite book, exactly.
    V is a step function and V^h is continuous and increasing, so on each
    stretch between atoms the gap is largest at an end: the sup is attained at
    an atom, from the right or from the left (or at lo).

    Also returned: the S3 floor (half the largest atom, with positions at the
    same drop merged, counting atoms above lo), and the largest ratio of
    the gap to S1's bound applied pointwise in D, which must stay at or below 1."""
    a = _merge_atoms(m)
    if len(a) == 0:
        return {"eta": 0.0, "at": float("nan"), "floor": 0.0, "max_gap_over_s1": 0.0, "h": float(h), "total": 0.0}
    x, w = a[:, 0], a[:, 1]
    cum = np.cumsum(w)
    keep = x > lo if np.isfinite(lo) else np.ones(len(x), bool)      # an atom at lo itself is covered by the point lo below
    pts, V_right, V_left = x[keep], cum[keep], (cum - w)[keep]
    Vh = smoothed_curve(a, pts, h)
    gaps = np.concatenate([np.abs(V_right - Vh), np.abs(V_left - Vh)])
    where = np.concatenate([pts, pts])
    if np.isfinite(lo):
        g0 = abs(float(w[x <= lo].sum()) - float(smoothed_curve(a, [lo], h)[0]))
        gaps, where = np.concatenate([gaps, [g0]]), np.concatenate([where, [lo]])
    j = int(np.argmax(gaps))
    # S1 pointwise: |V(D) - V^h(D)| <= 1/2 mu((D - d, D + d)) + M sigmoid(-d / h), at each atom
    M = float(w.sum())
    c0 = np.concatenate([[0.0], cum])
    b = np.full(len(pts), np.inf)
    for c in d_multiples:
        near = c0[np.searchsorted(x, pts + c * h, side="left")] - c0[np.searchsorted(x, pts - c * h, side="right")]
        b = np.minimum(b, 0.5 * near + M * float(expit(-c)))
    g = np.maximum(np.abs(V_right - Vh), np.abs(V_left - Vh))
    worst = float(np.max(np.where(b > 0, g / np.where(b > 0, b, 1.0), 0.0))) if len(pts) else 0.0
    return {"eta": float(gaps[j]), "at": float(where[j]), "floor": float(0.5 * w[keep].max()) if keep.any() else 0.0,
            "max_gap_over_s1": float(worst), "h": float(h), "total": M}


def smoothed_lfp(m: np.ndarray, shock: float, phi: Callable[[float], float], h: float, tol: float = 1e-13,
                 max_iter: int = 200_000) -> Tuple[float, bool]:
    """Least fixed point of D = shock + phi(V^h(D)) at or above the shock. The
    map is continuous and nondecreasing and T(shock) >= shock, so the iterates
    from the shock rise to the least fixed point. Returns (D, converged)."""
    m = np.asarray(m, float).reshape(-1, 2)
    if len(m) == 0:
        return float(shock), True
    x, w = m[:, 0], m[:, 1]
    D = float(shock)
    for _ in range(max_iter):
        Dn = shock + phi(float((w * expit((D - x) / h)).sum()))
        if Dn <= D + tol:
            return float(max(D, Dn)), True
        D = Dn
    # the increment never fell below tol: the iterates are still creeping (a near-tangent map)
    return float(D), False


def _gauss_lfp(m: np.ndarray, shock: float, phi: Callable[[float], float], h: float, tol: float = 1e-13,
               max_iter: int = 200_000) -> Tuple[float, bool]:
    """smoothed_lfp for the Gaussian-smoothed map of eval/cascades.py."""
    D = float(shock)
    if len(m) == 0:
        return D, True
    for _ in range(max_iter):
        Dn = shock + phi(float(_gauss_V(m, [D], h)[0]))
        if Dn <= D + tol:
            return float(max(D, Dn)), True
        D = Dn
    return float(D), False


def density_sup_upper(m: np.ndarray, lo: float, hi: float, h: float, kernel: str = "logistic", cells_per_h: int = 20) -> float:
    """An upper bound on the sup over [lo, hi] of the smoothed map's density,
    sum_i m_i K((D - x_i) / h) / h. The interval is cut into cells of width
    about h / cells_per_h. Both kernels fall with distance, so inside a cell
    each atom's term is at most its value at the cell's nearest point to the
    atom. Summing those gives a bound for the cell that no grid can miss, and
    that tightens as the cells shrink. A plain grid maximum can sit below the
    true sup, which would understate lambda; this cannot.
    kernel: "logistic" (K = s (1 - s), protocol/smooth.py) or "gaussian"
    (eval/cascades.py)."""
    m = np.asarray(m, float).reshape(-1, 2)
    if len(m) == 0:
        return 0.0
    hi = max(hi, lo)
    n = int(min(max(math.ceil((hi - lo) / (h / cells_per_h)), 1), 400_000))
    edges = np.linspace(lo, hi, n + 1)
    x, w = m[:, 0], m[:, 1]
    out = 0.0
    left, right = edges[:-1], edges[1:]
    for i in range(0, n, 4000):
        a, b = left[i:i + 4000][:, None], right[i:i + 4000][:, None]
        z = np.maximum(np.maximum(a - x[None, :], x[None, :] - b), 0.0) / h          # distance from each atom to the cell
        if kernel == "logistic":
            sgm = expit(-z)
            K = sgm * (1.0 - sgm)
        else:
            K = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        out = max(out, float((w[None, :] * K).sum(1).max()) / h)
    return out


def smoothing_cascade_case(m: np.ndarray, shock: float, phi: Callable[[float], float], L: float, h: float) -> dict:
    """The RQ3 cascade check at one smoothing width. The exact cascade D* of
    the book and the cascade D*_h of its smoothed map, the collateral each
    liquidates, and the consequence of S2 through M1's Theorem 1 with the
    smoothed map in the role of mu:

        |D* - D*_h| <= L eta_h / (1 - lambda_h),

    lambda_h = L x an upper bound on the smoothed density over [shock, D*_h + r]
    (density_sup_upper), r the bound itself (resolved by iteration, as in
    cascades.corollary1_bound).
    `phi` must be nondecreasing with Lipschitz constant L. The bound is inf
    when the smoothed map is not subcritical on that interval."""
    m = np.asarray(m, float).reshape(-1, 2)
    D = least_fixed_point(m, shock, phi) if len(m) else float(shock)
    Dh, conv = smoothed_lfp(m, shock, phi, h)
    V = float(forced_sale_curve(m, np.array([D]))[0]) if len(m) else 0.0
    Vh = float(smoothed_curve(m, [Dh], h)[0]) if len(m) else 0.0
    V_at_Dh = float(forced_sale_curve(m, np.array([Dh]))[0]) if len(m) else 0.0
    M = float(m[:, 1].sum()) if len(m) else 0.0
    eta = map_smoothing_error(m, h)["eta"]
    lam, r = None, None
    for _ in range(200):
        r_try = L * eta / (1.0 - (lam or 0.0))
        lam_new = L * density_sup_upper(m, shock, Dh + r_try, h, "logistic") if len(m) else 0.0
        if lam is not None and lam_new <= lam + 1e-12:
            r = L * eta / (1.0 - lam)
            break
        lam = lam_new
        if lam >= 1.0:
            break
    sub = lam is not None and lam < 1.0 and r is not None
    s1 = outcome_smoothing_case(m, Dh, h) if len(m) else {"bound": 0.0}
    return {"shock": float(shock), "h": float(h), "D_exact": float(D), "D_smooth": float(Dh), "converged": bool(conv),
            "D_error": abs(D - Dh), "V_exact": V, "V_smooth": Vh, "V_change": abs(V - Vh),
            "V_change_share": abs(V - Vh) / M if M > 0 else 0.0,
            # the two pieces of the volume change: the cascade ended elsewhere, and the rule is soft at the end point
            "V_piece_cascade": abs(V - V_at_Dh), "V_piece_rule": abs(V_at_Dh - Vh), "V_rule_s1_bound": float(s1["bound"]),
            "eta_h": float(eta), "lambda_h": float(lam) if lam is not None else float("inf"), "subcritical": bool(sub),
            "bound": float(r) if sub else float("inf"), "total": M}


# ======================================================================== part 2
def pool_impact(v, X: float, f: float):
    """P1: phi_dex(v) = log(X + v) + log(X + (1 - f) v) - 2 log X."""
    v = np.asarray(v, float)
    out = np.log(X + v) + np.log(X + (1.0 - f) * v) - 2.0 * math.log(X)
    return float(out) if out.ndim == 0 else out


def pool_slope(X: float, f: float) -> float:
    """P1: phi_dex'(0) = (2 - f) / X."""
    return (2.0 - f) / X


def transmission_k(psi: float, f: float, X: float, X0: float) -> float:
    """P2: k = |psi| (1 - f) X / ((2 - f) X0), X the current reserve and X0 the
    reserve the price process was fitted against."""
    return abs(float(psi)) * (1.0 - f) * X / ((2.0 - f) * X0)


def transmitted_slope(psi: float, f: float, X: float, X0: float) -> float:
    """P2: L_phi = |psi| (1 - f) / (X0 (1 + k))."""
    return abs(float(psi)) * (1.0 - f) / (X0 * (1.0 + transmission_k(psi, f, X, X0)))


def p2_impact(psi: float, f: float, X: float, X0: float) -> Tuple[Callable[[float], float], float]:
    """(phi, L_phi) of P2: phi(v) = k / (1 + k) phi_dex(v). The same map as
    WorldModel.transmitted_impact, from numbers instead of a model object."""
    k = transmission_k(psi, f, X, X0)
    coef = k / (1.0 + k)

    def phi(v: float) -> float:
        return coef * pool_impact(v, X, f) if v > 0 else 0.0
    return phi, coef * pool_slope(X, f)


def dimensionless_slope(psi: float, f: float, X: float, X0: float) -> float:
    """Slope of the transmitted move per unit of (sale / pool reserve):
    L_phi X = (2 - f) k / (1 + k). This is what a regression on sale size over
    pool depth estimates."""
    k = transmission_k(psi, f, X, X0)
    return (2.0 - f) * k / (1.0 + k)


def dead_zone_shock_error(psi: float, f: float, X: float, X0: float, tau: float) -> float:
    """P3: an arbitrageur that stops at a gap of tau leaves the resolved move
    short of P2's by at most k tau / (1 + k), to first order."""
    k = transmission_k(psi, f, X, X0)
    return k * float(tau) / (1.0 + k)


def resolved_impact(v: float, X: float, Y: float, f: float, psi: float, X0: float, a: float = 0.8, tau: float = 0.0,
                    max_rounds: int = 5000, tol: float = 1e-13) -> dict:
    """A liquidator sells v on the pool (X, Y, fee f); the arbitrageur then
    closes a fraction a of the log gap to the exchange each round while the
    gap exceeds tau, trading either way, and each round's exchange leg moves
    the exchange log price by |psi| x (collateral sold there) / X0. These are
    the simulator's rounds (agents/arbitrageur.py, sim/simulator.py) without
    noise. Returns the exchange log drop once the rounds stop, the residual
    gap, the number of rounds and the pool reserve at the end. A gap below
    `tol` counts as closed: double precision cannot resolve a smaller one."""
    pool = ConstantProductPool(float(X), float(Y), float(f))
    cex = math.log(pool.price)
    cex0 = cex
    if v > 0:
        pool.sell(float(v))
    psi = abs(float(psi))
    rounds = 0
    gap = math.log(pool.price) - cex
    while rounds < max_rounds and abs(gap) > tau and abs(gap) > tol:
        target = pool.price * math.exp(-a * gap)
        if gap > 0:                         # pool above the exchange: sell on the pool, buy on the exchange
            u = pool.sale_to_reach_price(target)
            pool.sell(u)
            cex += psi * u / X0
        else:                               # pool below: buy on the pool, sell on the exchange
            q = pool.purchase_to_reach_price(target)
            cex -= psi * pool.buy_with(q) / X0
        rounds += 1
        gap = math.log(pool.price) - cex
    return {"move": float(cex0 - cex), "residual_gap": float(gap), "rounds": rounds, "reserve": float(pool.x),
            "resolved": bool(abs(gap) <= max(tau, tol))}


class _NoBorrower:
    def act(self, z, x, rng):
        n = z.shape[0]
        return np.zeros(n, int), np.full(n, 0.5)


def model_layer_parameters(model, log_gas: float = 4.0) -> dict:
    """The numbers P2 and P3 need from a model: the fitted psi (signed), the
    arbitrage threshold tau and the closing fraction a at `log_gas`, with the
    other inputs at zero and passed through the model's gate as the simulator
    passes them. Works for the true world's hand-set agents and for the
    learned ones."""
    pr = model.price
    psi = float(pr.fitted.get("psi", 0.0)) if hasattr(pr, "fitted") else float(getattr(pr, "psi", 0.0))
    arb = model.arbitrageur
    if hasattr(arb, "log_threshold"):
        import torch
        tau = float(torch.exp(arb.log_threshold))
        xin = np.zeros(arb.wx.shape[0]); xin[0] = log_gas
        gate = getattr(model, "gate", None)
        xg = gate.apply(xin, "arbitrageur") if gate is not None else np.zeros(0)
        with torch.no_grad():
            a = float(arb.fraction(torch.tensor(float(log_gas)),
                                   torch.tensor(xg if xg.size else np.zeros(arb.wx.shape[0]), dtype=torch.float32)))
    else:
        tau, a = float(arb.threshold), float(arb.fraction(float(log_gas)))
    return {"psi": psi, "tau": tau, "a": a}


def _with_threshold(arb, tau: float, noise: Optional[float] = None):
    """A copy of an arbitrageur with its dead zone (and, optionally, the noise
    of its closing fraction) replaced."""
    if hasattr(arb, "log_threshold"):
        import torch
        new = copy.deepcopy(arb)
        with torch.no_grad():
            new.log_threshold.fill_(math.log(max(tau, 1e-300)))
            if noise is not None:
                new.log_noise.fill_(math.log(max(noise, 1e-300)))
        return new
    return dataclasses.replace(arb, threshold=tau) if noise is None else dataclasses.replace(arb, threshold=tau, noise=noise)


def impulse_response(model, v: float, X: Optional[float] = None, price: float = 2000.0, tau: Optional[float] = None,
                     steps: int = 80, log_gas: float = 4.0, seed: int = 0, noise: Optional[float] = None) -> dict:
    """The exchange move a model's own simulator produces after a forced pool
    sale of v, with exogenous price noise off, no borrower actions and no
    debt. This reads phi off the model's dynamics, where p2_impact reads it
    off P2's formula. `tau` overrides the arbitrageur's dead zone (0 for the
    P2 check), `noise` the noise of its closing fraction; None keeps the
    model's own. X is the pool reserve at the sale (default: the fitted
    reserve X0)."""
    from ..agents.price_process import ReplayPriceProcess
    from ..data.synthetic_world import aave_v2_params
    from ..sim.simulator import Simulator, WorldState
    cfg = model.cfg
    X0 = cfg.dex_eth_reserve
    X = X0 if X is None else float(X)
    par = model_layer_parameters(model, log_gas)
    arb = model.arbitrageur if (tau is None and noise is None) else _with_threshold(model.arbitrageur, par["tau"] if tau is None else tau, noise)
    coll = np.zeros((1, 2)); coll[0, 0] = 1.0
    state = WorldState(coll, np.zeros((1, 2)), np.array([price, 1.0]), price, ConstantProductPool(X, X * price), aave_v2_params(), 1e9)
    sim = Simulator(cfg, _NoBorrower(), model.liquidator, arb, ReplayPriceProcess(np.zeros(steps), par["psi"]), getattr(model, "gate", None))
    g0 = state.dex.log_impact_of_sale(v)
    state.dex.sell(float(v))
    Xs = np.zeros((steps, 6)); Xs[:, 0] = log_gas
    sim.run(state, Xs, np.random.default_rng(seed), record=False)
    return {"move": float(-math.log(state.cex_price / price)), "pool_move": float(g0),
            "residual_gap": float(math.log(state.dex.price / state.cex_price)), "reserve": float(state.dex.x), **par,
            "tau_used": par["tau"] if tau is None else float(tau)}


def reserve_path(liq_collateral: np.ndarray, arb_trade: np.ndarray, X_init: float) -> np.ndarray:
    """The pool's collateral reserve at the start of each step, rebuilt from
    the logged flows: liquidators add what they sell, and the arbitrageur
    removes what it buys (arb_trade is collateral bought on the pool, negative
    for a sale). Returns [T + 1]; entry t is the reserve before step t."""
    d = np.asarray(liq_collateral, float) - np.asarray(arb_trade, float)
    return float(X_init) + np.concatenate([[0.0], np.cumsum(d)])


def _nw_blocks(blocks: List[Tuple[np.ndarray, np.ndarray]], lags: int) -> dict:
    """Least squares over stacked blocks (one per history) with a Newey-West
    (Bartlett) covariance of width `lags` computed inside each block, so no
    lag product crosses from one history into the next."""
    Xs = np.concatenate([b[0] for b in blocks]); ys = np.concatenate([b[1] for b in blocks])
    n, k = Xs.shape
    if n <= k + 1:
        return {"beta": np.full(k, np.nan), "se": np.full(k, np.nan), "n": int(n)}
    XtX_inv = np.linalg.pinv(Xs.T @ Xs)
    beta = XtX_inv @ Xs.T @ ys
    S = np.zeros((k, k))
    for Xb, yb in blocks:
        g = Xb * (yb - Xb @ beta)[:, None]
        S += g.T @ g
        for lag in range(1, min(lags, len(g) - 1) + 1):
            G = g[lag:].T @ g[:-lag]
            S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    return {"beta": beta, "se": np.sqrt(np.maximum(np.diag(cov), 0.0)), "n": int(n), "cov": cov}


def p2_slope_regression(histories: Sequence[dict], horizon: int = 6, control_gap: bool = False, f: float = 0.003,
                        level: float = 0.95) -> dict:
    """The check M3 names for P2. Each history is a dict of per-step arrays:
    `sold` (collateral force-sold on the pool in the step), `ret` (exchange
    log return of the step), `reserve` (pool reserve before the step) and,
    for the control, `gap` (log pool price over exchange price after the
    step's sales and before arbitrage).

    The exchange log return over the `horizon` steps after a step is regressed
    on that step's sale over the pool reserve. P2 predicts a slope of
    -(2 - f) k / (1 + k): `slope` reports the estimate with the sign flipped,
    so it is compared with dimensionless_slope(...).

    A liquidation follows a price fall, and the arbitrageur also closes the gap
    that fall opened, which pushes the exchange back up. With `control_gap`
    the regression adds the part of the gap the sale did not cause,
    gap + phi_dex(sale), whose coefficient P2 puts at k / (1 + k). Windows
    overlap, so standard errors are Newey-West with width `horizon`, computed
    within each history."""
    blocks, n_sales = [], 0
    for hst in histories:
        sold, ret, res = (np.asarray(hst[key], float) for key in ("sold", "ret", "reserve"))
        T = len(ret)
        if T <= horizon + 2:
            continue
        c = np.concatenate([[0.0], np.cumsum(ret)])
        fwd = c[horizon + 1: T + 1] - c[1: T - horizon + 1]              # sum of ret over (t, t + horizon]
        s = (sold / res[:T])[: T - horizon]
        cols = [np.ones_like(s), s]
        if control_gap:
            gap = np.asarray(hst["gap"], float)
            other = gap + np.array([pool_impact(v, X, f) if v > 0 else 0.0 for v, X in zip(sold, res[:T])])
            cols.append(other[: T - horizon])
        blocks.append((np.stack(cols, 1), fwd))
        n_sales += int((s > 0).sum())
    nan = float("nan")
    if not blocks or n_sales < 3:
        return {"slope": nan, "se": nan, "ci": (nan, nan), "n_sales": n_sales, "n": 0, "horizon": horizon, "control_gap": control_gap, "level": level}
    r = _nw_blocks(blocks, horizon)
    z = _z(level)
    out = {"slope": float(-r["beta"][1]), "se": float(r["se"][1]), "ci": (float(-r["beta"][1] - z * r["se"][1]), float(-r["beta"][1] + z * r["se"][1])),
           "n_sales": n_sales, "n": r["n"], "horizon": horizon, "control_gap": control_gap, "level": level}
    if control_gap:
        out.update({"gap_coef": float(r["beta"][2]), "gap_se": float(r["se"][2]),
                    "gap_ci": (float(r["beta"][2] - z * r["se"][2]), float(r["beta"][2] + z * r["se"][2]))})
    return out


def p2_dead_zone_regression(histories: Sequence[dict], tau: float, f: float = 0.003, horizon: int = 1,
                            level: float = 0.95) -> dict:
    """P2 with the dead zone in the regression. The arbitrageur acts only when
    the pool-to-exchange gap after the step's sales exceeds tau, so a sale
    reaches the exchange only through that gap and only when the gap is
    outside the dead zone. Each history is a dict as for p2_slope_regression,
    with `gap` required.

    The gap splits into the sale's part s = -phi_dex(sale) and the rest
    o = gap - s. The exchange log return over the next `horizon` steps is
    regressed on s and o, each split by the indicator A = |gap| > tau:

        ret = c + b_sA s A + b_oA o A + b_sI s (1 - A) + b_oI o (1 - A).

    One arbitrage round closing a fraction a of the gap moves the exchange by
    a k gap in the next step (P2's proof), so P2 predicts b_sA = b_oA = a k
    at horizon 1, which is k / (1 + k) when a (1 + k) = 1, and b_sI = b_oI = 0.
    The sale has no channel of its own: b_sA = b_oA is the test that the sale
    acts only through the gap. Standard errors are Newey-West inside each
    history, as in p2_slope_regression. Returns the four coefficients with
    standard errors and intervals, the active share of sale steps, and the
    Wald statistic for b_sA = b_oA."""
    blocks, n_sales, n_active_sales = [], 0, 0
    for hst in histories:
        sold, ret, res, gap = (np.asarray(hst[key], float) for key in ("sold", "ret", "reserve", "gap"))
        T = len(ret)
        if T <= horizon + 2:
            continue
        c = np.concatenate([[0.0], np.cumsum(ret)])
        fwd = c[horizon + 1: T + 1] - c[1: T - horizon + 1]
        s = -np.array([pool_impact(v, X, f) if v > 0 else 0.0 for v, X in zip(sold, res[:T])])
        o = gap - s
        A = (np.abs(gap) > tau).astype(float)
        m = T - horizon
        cols = [np.ones(m), (s * A)[:m], (o * A)[:m], (s * (1 - A))[:m], (o * (1 - A))[:m]]
        blocks.append((np.stack(cols, 1), fwd))
        n_sales += int((sold[:m] > 0).sum())
        n_active_sales += int(((sold[:m] > 0) & (A[:m] > 0)).sum())
    nan = float("nan")
    names = ["sale_active", "rest_active", "sale_inactive", "rest_inactive"]
    if not blocks or n_active_sales < 3:
        return {**{nm: nan for nm in names}, "n_sales": n_sales, "n_active_sales": n_active_sales, "n": 0}
    Xs = np.concatenate([b[0] for b in blocks])
    if np.linalg.matrix_rank(Xs) < Xs.shape[1]:
        # a column with no variation (e.g. no inactive steps): drop it from the fit
        keep = [0] + [j for j in range(1, Xs.shape[1]) if np.any(Xs[:, j] != 0)]
        blocks = [(b[0][:, keep], b[1]) for b in blocks]
    else:
        keep = list(range(Xs.shape[1]))
    r = _nw_blocks(blocks, horizon)
    z = _z(level)
    out = {"n_sales": n_sales, "n_active_sales": n_active_sales, "active_share_of_sales": n_active_sales / max(n_sales, 1),
           "n": r["n"], "horizon": horizon, "tau": float(tau), "level": level}
    pos = {j: i for i, j in enumerate(keep)}
    for j, nm in enumerate(names, start=1):
        if j in pos:
            b, se = float(r["beta"][pos[j]]), float(r["se"][pos[j]])
        else:
            b, se = nan, nan
        out[nm] = b
        out[nm + "_se"] = se
        out[nm + "_ci"] = (b - z * se, b + z * se)
    if 1 in pos and 2 in pos and "cov" in r:
        # Wald test of b_sA = b_oA from the same Newey-West covariance
        d = np.zeros(len(keep)); d[pos[1]] = 1.0; d[pos[2]] = -1.0
        diff, var = float(d @ r["beta"]), float(d @ r["cov"] @ d)
        out["equal_diff"] = diff
        out["equal_wald_z"] = diff / math.sqrt(var) if var > 0 else nan
    return out


def fit_dead_zone(gap: np.ndarray, trade: np.ndarray) -> dict:
    """tau from the arbitrage series: the arbitrageur trades when |gap| > tau.
    Every threshold between the largest |gap| without a trade and the smallest
    |gap| with one classifies the series perfectly, so that bracket is all the
    data say about tau; the estimate is its midpoint. When the two groups
    overlap (noise, several arbitrageurs), the estimate is the midpoint of the
    widest stretch of thresholds with the fewest misclassified steps, and the
    misclassified share is reported. The bracket is an identification
    interval, not a confidence interval: it narrows like 1 / n."""
    g = np.abs(np.asarray(gap, float))
    traded = np.asarray(trade, float) != 0
    ok = np.isfinite(g)
    g, traded = g[ok], traded[ok]
    n, n_tr = len(g), int(traded.sum())
    nan = float("nan")
    if n == 0 or n_tr == 0 or n_tr == n:
        # no step on one side: tau is only bounded on the other
        lo = float(g[~traded].max()) if n and n_tr == 0 else 0.0
        hi = float(g[traded].min()) if n and n_tr == n else float("inf")
        return {"tau": nan, "bracket": (lo, hi), "separated": False, "misclassified_share": nan, "n": n, "n_trades": n_tr}
    order = np.argsort(g, kind="stable")
    gs, ts = g[order], traded[order]
    # a threshold between gs[i - 1] and gs[i] calls the first i steps "no trade":
    # errors = trades among the first i + non-trades among the rest
    tr_below = np.concatenate([[0], np.cumsum(ts)])
    no_above = (n - n_tr) - np.concatenate([[0], np.cumsum(~ts)])
    err = tr_below + no_above                                           # length n + 1, index i = number of steps below
    edges_lo = np.concatenate([[0.0], gs])
    edges_hi = np.concatenate([gs, [np.inf]])
    width = np.where(np.isfinite(edges_hi), edges_hi - edges_lo, 0.0)
    best = err == err.min()
    i = int(np.argmax(np.where(best, width, -1.0)))
    lo, hi = float(edges_lo[i]), float(edges_hi[i])
    return {"tau": 0.5 * (lo + hi) if np.isfinite(hi) else lo, "bracket": (lo, hi), "separated": bool(err.min() == 0),
            "misclassified_share": float(err.min() / n), "n": n, "n_trades": n_tr}


def _gauss_V(m: np.ndarray, D, h: float) -> np.ndarray:
    z = (np.atleast_1d(np.asarray(D, float))[:, None] - m[:, 0][None, :]) / (h * math.sqrt(2.0))
    return (m[:, 1][None, :] * 0.5 * (1.0 + erf(z))).sum(1)


def _sup_gap_to_gauss(m: np.ndarray, mid: np.ndarray, h: float, lo: float) -> float:
    """sup over D >= lo of |V_m(D) - V^h_mid(D)|: at the atoms of m from both
    sides, at lo, and at +infinity (the two totals)."""
    a = _merge_atoms(m)
    M_mid = float(mid[:, 1].sum())
    if len(a) == 0:
        return M_mid                      # an empty book against the smoothed one: the gap grows to the whole mass
    x, w = a[:, 0], a[:, 1]
    cum = np.cumsum(w)
    keep = x > lo
    Vh = _gauss_V(mid, x[keep], h)
    cand = [abs(float(w[x <= lo].sum()) - float(_gauss_V(mid, [lo], h)[0])), abs(float(w.sum()) - M_mid)]
    if keep.any():
        cand += [float(np.abs(cum[keep] - Vh).max()), float(np.abs((cum - w)[keep] - Vh).max())]
    return float(max(cand))


def p3_cascade_case(m_true: np.ndarray, m_model: np.ndarray, shock: float, pool_true: dict, pool_model: Optional[dict] = None,
                    h: float = 0.01, cache: Optional[dict] = None) -> dict:
    """P3 at one (state, shock). The world's cascade resolves through an
    arbitrageur with a dead zone; the model predicts it with P2's phi, which
    has none.

      D_world   least fixed point of shock + phi~(V_true(D)), phi~ the
                resolved impact of `pool_true` (keys X, Y, f, psi, X0, a, tau)
      D_model   least fixed point of shock + phi_model(V_model(D)), phi_model
                P2's map with `pool_model`'s psi, X, X0 and f (default: the
                same numbers as the world, which isolates the dead zone)

    The bound is M1's Corollary 1 with the Gaussian-smoothed true book in the
    middle and P3's constant added once, on the world's side:

        |D_world - D_model| <= (L (eta_1 + eta_2) + eps_dz + eps_slope) / (1 - lambda_h),

    L the slope of the world's P2 map, eps_dz the sup distance between phi~ and
    that map, eps_slope the sup distance between the two P2 maps. eps_dz is
    measured on the sales the book can produce; P3's first-order value
    k tau / (1 + k) is returned next to it, with the bound built from each.
    eps_dz has two parts, returned separately: `eps_linearization`, the
    distance from P2's map to the resolved impact with no dead zone (P2 is
    first order in the gap), and `eps_dead_zone_pure`, the distance the dead
    zone adds, which is the term P3 is about. The bound needs phi~
    nondecreasing (P3 assumes it): `phi_tilde_monotone` says whether it was on
    the sales tried. `cache` is an empty dict to pass again on later calls
    with the same `pool_true`: the resolved impact is then computed once per
    sale size instead of once per call."""
    pm = dict(pool_true) if pool_model is None else dict(pool_model)
    X, Y, f, psi, X0 = (pool_true[key] for key in ("X", "Y", "f", "psi", "X0"))
    a, tau = pool_true.get("a", 0.8), pool_true.get("tau", 0.0)
    phi, L = p2_impact(psi, f, X, X0)
    phi_m, L_m = p2_impact(pm["psi"], pm["f"], pm["X"], pm["X0"])
    cache = {} if cache is None else cache
    cache, cache0 = cache.setdefault("dead_zone", {}), cache.setdefault("resolved", {})
    unresolved = [0]

    def phi_t(v: float) -> float:           # resolved impact with the dead zone
        if v <= 0:
            return 0.0
        key = round(v, 9)
        if key not in cache:
            r = resolved_impact(v, X, Y, f, psi, X0, a, tau)
            unresolved[0] += not r["resolved"]
            cache[key] = r["move"]
        return cache[key]

    def phi_0(v: float) -> float:           # resolved impact without it
        if v <= 0:
            return 0.0
        key = round(v, 9)
        if key not in cache0:
            r = resolved_impact(v, X, Y, f, psi, X0, a, 0.0)
            unresolved[0] += not r["resolved"]
            cache0[key] = r["move"]
        return cache0[key]

    m_true = np.asarray(m_true, float).reshape(-1, 2)
    m_model = np.asarray(m_model, float).reshape(-1, 2)
    at, am = _merge_atoms(m_true), _merge_atoms(m_model)
    # sales the two books can produce: every partial sum of atoms, in drop order
    sums_t = np.cumsum(at[:, 1]) if len(at) else np.zeros(0)
    sums_m = np.cumsum(am[:, 1]) if len(am) else np.zeros(0)
    vals_t = np.array([phi_t(v) for v in sums_t])
    mono = bool(np.all(np.diff(vals_t) >= -1e-12)) if len(vals_t) > 1 else True
    vals_0 = np.array([phi_0(v) for v in sums_t])
    mono0 = bool(np.all(np.diff(vals_0) >= -1e-12)) if len(vals_0) > 1 else True
    eps_dz = float(max((abs(phi(v) - pt) for v, pt in zip(sums_t, vals_t)), default=0.0))
    # the two parts of that distance: P2 is first order in the gap, and the arbitrageur stops at tau
    eps_lin = float(max((abs(phi(v) - p0) for v, p0 in zip(sums_t, vals_0)), default=0.0))
    eps_pure = float(np.max(np.abs(vals_0 - vals_t))) if len(vals_t) else 0.0
    k_post = np.array([transmission_k(psi, f, X + v, X0) for v in sums_t])
    pure_ratio = float(np.max(np.abs(vals_0 - vals_t) / (k_post * tau / (1.0 + k_post)))) if (len(vals_t) and tau > 0) else 0.0
    eps_slope = float(max((abs(phi(v) - phi_m(v)) for v in sums_m), default=0.0))
    eps_first = dead_zone_shock_error(psi, f, X, X0, tau)
    # the world's cascade: rounds of the monotone envelope of phi~ (a non-monotone phi~ would
    # make the round iteration stall below the least fixed point, so the flag above matters)
    D_world = least_fixed_point(m_true, shock, phi_t) if len(m_true) else float(shock)
    D_p2 = least_fixed_point(m_true, shock, phi) if len(m_true) else float(shock)
    D_res0 = least_fixed_point(m_true, shock, phi_0) if len(m_true) else float(shock)
    D_model = least_fixed_point(m_model, shock, phi_m) if len(m_model) else float(shock)
    # Corollary 1 with the smoothed true book in the middle
    eta1 = _sup_gap_to_gauss(m_true, m_true, h, shock)
    eta2 = _sup_gap_to_gauss(m_model, m_true, h, shock)
    Dh, conv_h = _gauss_lfp(m_true, shock, phi, h)

    def bound_with(eps_world: float) -> Tuple[float, float]:
        # world side: |T~_true - T_h| <= L eta1 + eps_world; model side: |T_model - T_h| <= L eta2 + eps_slope
        c_w, c_m = L * eta1 + eps_world, L * eta2 + eps_slope
        lam, r = None, None
        for _ in range(200):
            r_try = max(c_w, c_m) / (1.0 - (lam or 0.0))
            lam_new = L * density_sup_upper(m_true, shock, Dh + r_try, h, "gaussian") if len(m_true) else 0.0
            if lam is not None and lam_new <= lam + 1e-12:
                r = max(c_w, c_m) / (1.0 - lam)
                break
            lam = lam_new
            if lam >= 1.0:
                break
        if lam is None or lam >= 1.0 or r is None or not conv_h:
            return float("inf"), float(lam) if lam is not None else float("inf")
        return float((c_w + c_m) / (1.0 - lam)), float(lam)

    b_num, lam = bound_with(eps_dz)
    b_first, lam_first = bound_with(eps_first)
    return {"shock": float(shock), "D_world": float(D_world), "D_model": float(D_model), "D_p2_true_book": float(D_p2),
            "error": abs(D_world - D_model), "error_dead_zone_only": abs(D_world - D_p2), "signed_dead_zone": float(D_world - D_p2),
            "eta1": eta1, "eta2": eta2, "L": float(L), "L_model": float(L_m), "k": transmission_k(psi, f, X, X0),
            "error_dead_zone_pure": abs(D_world - D_res0), "D_resolved_no_dead_zone": float(D_res0),
            "eps_dead_zone": eps_dz, "eps_first_order": eps_first, "eps_slope": eps_slope, "lambda_hat": lam,
            "eps_linearization": eps_lin, "eps_dead_zone_pure": eps_pure, "dead_zone_pure_over_first_order": pure_ratio,
            "phi_0_monotone": mono0, "middle_converged": bool(conv_h), "arbitrage_unresolved": int(unresolved[0]),
            "bound": b_num, "bound_first_order": b_first, "subcritical": bool(np.isfinite(b_num)),
            "phi_tilde_monotone": mono, "max_sale_share": float(sums_t[-1] / X) if len(sums_t) else 0.0, "tau": float(tau)}


# ---- P4 -----------------------------------------------------------------------------------
def capacity_c_star(X, Y, f, bonus, p_oracle):
    """P4: the sale at which the pool's marginal price reaches p / (1 + b),
    c* = (sqrt(X Y (1 - f) (1 + b) / p) - X) / (1 - f), floored at 0."""
    X, Y, f, bonus, p = (np.asarray(q, float) for q in (X, Y, f, bonus, p_oracle))
    out = np.maximum((np.sqrt(X * Y * (1.0 - f) * (1.0 + bonus) / p) - X) / (1.0 - f), 0.0)
    return float(out) if out.ndim == 0 else out


def marginal_sell_price(X, Y, f, v):
    """Marginal proceeds of the pool after selling v: X Y (1 - f) / (X + (1 - f) v)^2."""
    X, Y, f, v = (np.asarray(q, float) for q in (X, Y, f, v))
    out = X * Y * (1.0 - f) / (X + (1.0 - f) * v) ** 2
    return float(out) if out.ndim == 0 else out


def capacity_check(sale, X, Y, f, bonus, p_oracle, cap=None, rtol: float = 1e-9) -> dict:
    """P4 on a table of liquidations: each sale against c* from the pool state
    the liquidation saw (reserves X and Y before the sale, fee f), the bonus b
    and the oracle price p. `cap` is the sale the close factor and the
    position's collateral allowed, if known.

    Returns the count and share of sales above c*, the largest sale over c*,
    the smallest ratio of the pool's marginal price after the sale to
    p / (1 + b) (P4 predicts at least 1), the share of sales that stop at c*
    (pool depth binds) and, with `cap`, the share that stop at the cap."""
    sale, X, Y, f, bonus, p = (np.atleast_1d(np.asarray(q, float)) for q in (sale, X, Y, f, bonus, p_oracle))
    n = len(sale)
    if n == 0:
        nan = float("nan")
        return {"n": 0, "violations": 0, "violation_share": nan, "max_sale_over_c_star": nan, "min_marginal_ratio": nan,
                "depth_binding_share": nan, "cap_binding_share": nan, "median_c_star_over_cap": nan}
    X, Y, f, bonus, p = (np.broadcast_to(q, sale.shape) for q in (X, Y, f, bonus, p))
    cs = capacity_c_star(X, Y, f, bonus, p)
    tol = rtol * np.maximum(cs, sale) + 1e-12
    viol = sale > cs + tol
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cs > 0, sale / np.where(cs > 0, cs, 1.0), np.where(sale > 0, np.inf, 0.0))
    marg = marginal_sell_price(X, Y, f, sale) * (1.0 + bonus) / p
    at_depth = np.abs(sale - cs) <= 1e-6 * np.maximum(cs, 1e-12)
    out = {"n": int(n), "violations": int(viol.sum()), "violation_share": float(viol.mean()), "max_sale_over_c_star": float(ratio.max()),
           "min_marginal_ratio": float(marg.min()), "depth_binding_share": float(at_depth.mean()),
           "cap_binding_share": float("nan"), "median_c_star_over_cap": float("nan")}
    if cap is not None:
        cap = np.broadcast_to(np.atleast_1d(np.asarray(cap, float)), sale.shape)
        out["cap_binding_share"] = float((np.abs(sale - cap) <= 1e-6 * np.maximum(cap, 1e-12)).mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            out["median_c_star_over_cap"] = float(np.median(np.where(cap > 0, cs / np.where(cap > 0, cap, 1.0), np.inf)))
    return out


class RecordingPool(ConstantProductPool):
    """A pool that notes the reserves each flagged sale saw. It trades exactly
    as ConstantProductPool does."""

    def __init__(self, x: float, y: float, fee: float = 0.003):
        super().__init__(x, y, fee)
        self.pending: Optional[dict] = None
        self.rows: List[dict] = []

    def sell(self, v: float) -> float:
        if self.pending is not None:
            row, self.pending = self.pending, None
            row.update({"sale": float(v), "X_at_sale": float(self.x), "Y_at_sale": float(self.y)})
            self.rows.append(row)
        return super().sell(v)


class RecordingLiquidator:
    """Wraps a liquidator policy and records, for each liquidation it decides
    on, what P4 needs: the pool reserves, the oracle price, the bonus and the
    cap from the close factor and the position's collateral. It draws no
    random numbers of its own, so the simulation is unchanged. The sale itself
    is read from the pool when the simulator executes it (RecordingPool); if
    the state's pool is a plain one, the sale implied by the debt covered is
    recorded instead."""

    def __init__(self, inner):
        self.inner = inner
        self.rows: List[dict] = []
        self.eligible_calls = 0
        self._last: Optional[dict] = None
        self._state = None

    def profit_inputs(self, i, state, gas_usd_per_unit):
        net, d = self.inner.profit_inputs(i, state, gas_usd_per_unit)
        p = state.params
        bonus, p_o, p_d = float(p.bonus[0]), float(state.price[0]), float(state.price[1])
        cap = min(p.close_factor * float(state.debt[i, 1]) * p_d * (1.0 + bonus) / p_o, float(state.collateral[i, 0]))
        self.eligible_calls += 1
        self._state = state
        self._last = {"t": int(state.t), "position": int(i), "X": float(state.dex.x), "Y": float(state.dex.y), "f": float(state.dex.fee),
                      "bonus": bonus, "p_oracle": p_o, "cap": float(cap), "implied_sale": float(d * (1.0 + bonus) * p_d / p_o), "net": float(net)}
        return net, d

    def decide(self, net, gas_unit, x, rng):
        go = self.inner.decide(net, gas_unit, x, rng)
        if go and self._last is not None:
            row = self._last
            dex = self._state.dex
            if isinstance(dex, RecordingPool):
                dex.pending = row
            else:
                row["sale"] = row["implied_sale"]
            self.rows.append(row)
        self._last = None
        return go

    @property
    def fitted(self):
        return self.inner.fitted

    def table(self) -> dict:
        """Columns of the recorded liquidations as arrays."""
        keys = ["t", "position", "sale", "X", "Y", "f", "bonus", "p_oracle", "cap", "implied_sale", "net"]
        rows = [r for r in self.rows if "sale" in r]
        return {key: np.array([r[key] for r in rows], float) for key in keys}


def instrument(sim, state) -> RecordingLiquidator:
    """Put a recorder on a simulator's liquidator and swap the state's pool
    for a recording one with the same reserves. Returns the recorder."""
    rec = RecordingLiquidator(sim.liquidator)
    sim.liquidator = rec
    state.dex = RecordingPool(state.dex.x, state.dex.y, state.dex.fee)
    return rec
